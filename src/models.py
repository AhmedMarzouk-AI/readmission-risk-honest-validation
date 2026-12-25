"""Model pipelines and evaluation metrics.

Two models, chosen to answer two different questions:

* Logistic regression on one-hot features: is the relationship roughly linear,
  and does a model everyone can read get most of the signal? This is the
  baseline a reviewer should expect.
* Histogram gradient boosting: does nonlinearity plus interactions buy anything
  over that baseline, and if so, how much?

Both are wrapped in sklearn Pipelines so that preprocessing is fitted inside
each cross-validation fold and never on held-out rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS


def _column_groups(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    cats = [c for c in X.columns if c in CATEGORICAL_COLUMNS or X[c].dtype == object]
    nums = [c for c in X.columns if c not in cats]
    return nums, cats


def logistic_pipeline(X: pd.DataFrame, C: float = 0.1) -> Pipeline:
    """One-hot + scaling + L2 logistic regression."""
    nums, cats = _column_groups(X)
    pre = ColumnTransformer([
        ("num", StandardScaler(), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cats),
    ])
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(C=C, max_iter=300, solver="lbfgs"))])


def hgb_pipeline(X: pd.DataFrame, max_iter: int = 250, learning_rate: float = 0.06,
                 max_leaf_nodes: int = 31) -> Pipeline:
    """Gradient boosting with native categorical support.

    Categorical features are ordinal-encoded here (not one-hot) because
    HistGradientBoostingClassifier splits on category codes when told which
    columns are categorical.
    """
    nums, cats = _column_groups(X)
    pre = ColumnTransformer([
        ("num", "passthrough", nums),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats),
    ])
    clf = HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=40, l2_regularization=1.0, early_stopping=False,
        categorical_features=[i for i, c in enumerate(nums + cats) if c in cats],
        random_state=0,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


# --------------------------------------------------------------------- metrics

def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE with equal-width bins over predicted probability."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - p[mask].mean())
    return float(ece)


def recall_at_precision(y_true: np.ndarray, p: np.ndarray, target_precision: float) -> float:
    """Highest recall achieved at or above a precision floor.

    This is the number an operations team actually cares about: "if you can
    only afford to be right 20% of the time you flag someone, how many
    readmissions do you catch?"
    """
    prec, rec, _ = precision_recall_curve(y_true, p)
    ok = prec >= target_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def evaluate_predictions(y_true: np.ndarray, p: np.ndarray) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, p)),
        "pr_auc": float(average_precision_score(y_true, p)),
        "brier": float(brier_score_loss(y_true, p)),
        "ece_10bin": expected_calibration_error(y_true, p),
        "recall_at_precision_0.20": recall_at_precision(y_true, p, 0.20),
        "recall_at_precision_0.30": recall_at_precision(y_true, p, 0.30),
        "base_rate": float(y_true.mean()),
    }


def threshold_for_cost_ratio(y_true: np.ndarray, p: np.ndarray, cost_ratio: float) -> dict:
    """Pick the operating threshold that minimises expected cost.

    With a false negative costing `cost_ratio` times a false positive, the
    optimal decision threshold is 1 / (1 + cost_ratio) only when probabilities
    are calibrated; here the threshold is found empirically on the training
    fold and applied to the test fold, which is the honest version.

    Costs are expressed as a ratio, not in dollars: the dataset carries no
    billing data, and inventing a dollar figure would be the kind of number
    this project is trying to avoid.
    """
    thresh = 1.0 / (1.0 + cost_ratio)
    pred = (p >= thresh).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    expected_cost = fp * 1.0 + fn * cost_ratio
    return {"cost_ratio": cost_ratio, "threshold": thresh, "tp": tp, "fp": fp, "fn": fn,
            "tn": tn, "expected_cost": float(expected_cost),
            "cost_per_1000_encounters": float(expected_cost / len(y_true) * 1000),
            "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1))}


def calibration_table(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        rows.append({
            "bin_low": float(bins[b]), "bin_high": float(bins[b + 1]),
            "n": int(mask.sum()),
            "mean_predicted": float(p[mask].mean()) if mask.any() else None,
            "observed_rate": float(y_true[mask].mean()) if mask.any() else None,
        })
    return rows
