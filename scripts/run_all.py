"""Run both validation protocols and both models, then write results/metrics.json.

Protocols:
  grouped  - 5 folds grouped by patient_nbr (no patient appears in train and test)
  random   - 5 random stratified folds (the same patient may appear in both)

Running both is the point: the difference between the two numbers is the size of
the leakage that a random split would have hidden.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import clean, load_raw, split_features  # noqa: E402
from src.models import (calibration_table, evaluate_predictions, hgb_pipeline,  # noqa: E402
                        logistic_pipeline, threshold_for_cost_ratio)


def run_protocol(X, y, groups, protocol: str, n_splits: int = 5) -> dict:
    if protocol == "grouped":
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X, y, groups))
    elif protocol == "random":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        splits = list(splitter.split(X, y))
    else:
        raise ValueError(protocol)

    out = {"protocol": protocol, "n_splits": n_splits, "models": {}}
    for name, factory in (("logistic", logistic_pipeline), ("hgb", hgb_pipeline)):
        fold_metrics, oof = [], np.zeros(len(y))
        for k, (tr, te) in enumerate(splits):
            t0 = time.time()
            model = factory(X.iloc[tr])
            model.fit(X.iloc[tr], y[tr])
            p = model.predict_proba(X.iloc[te])[:, 1]
            oof[te] = p
            m = evaluate_predictions(y[te], p)
            m["fold"] = k
            m["fit_seconds"] = round(time.time() - t0, 1)
            fold_metrics.append(m)
            print(f"  {protocol:8s} {name:8s} fold {k}: PR-AUC {m['pr_auc']:.4f} "
                  f"ROC-AUC {m['roc_auc']:.4f} ({m['fit_seconds']}s)", flush=True)
        keys = ["roc_auc", "pr_auc", "brier", "ece_10bin",
                "recall_at_precision_0.20", "recall_at_precision_0.30"]
        agg = {k: {"mean": float(np.mean([f[k] for f in fold_metrics])),
                   "std": float(np.std([f[k] for f in fold_metrics], ddof=1))} for k in keys}
        out["models"][name] = {
            "folds": fold_metrics,
            "aggregate": agg,
            "pooled_oof": evaluate_predictions(y, oof),
            "cost_thresholds": [threshold_for_cost_ratio(y, oof, r) for r in (5, 10, 20)],
            "calibration": calibration_table(y, oof),
        }
        np.save(ROOT / "results" / f"oof_{protocol}_{name}.npy", oof)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/diabetic_data.csv")
    ap.add_argument("--out", default="results/metrics.json")
    ap.add_argument("--importance", action="store_true", help="also run permutation importance")
    args = ap.parse_args()

    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    started = time.time()
    raw = load_raw(ROOT / args.data)
    df, audit = clean(raw)
    X, y, groups = split_features(df)
    print(f"X {X.shape}, positives {y.mean():.4f}")

    results = {"dataset_audit": audit,
               "n_rows": int(len(df)), "n_features": int(X.shape[1]),
               "positive_rate": float(y.mean())}

    for protocol in ("random", "grouped"):
        results[protocol] = run_protocol(X, y, groups, protocol)
        with open(ROOT / args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)

    # Permutation importance on one grouped fold, using the pooled model
    # refitted on the first four folds and scored on the fifth.
    if args.importance:
        splits = list(GroupKFold(n_splits=5).split(X, y, groups))
        tr, te = splits[0]
        model = hgb_pipeline(X.iloc[tr])
        model.fit(X.iloc[tr], y[tr])
        r = permutation_importance(model, X.iloc[te], y[te], n_repeats=5,
                                   random_state=0, scoring="average_precision", n_jobs=1)
        order = np.argsort(r.importances_mean)[::-1]
        results["permutation_importance_pr_auc"] = [
            {"feature": X.columns[i], "mean_drop": float(r.importances_mean[i]),
             "std": float(r.importances_std[i])} for i in order[:20]]
        with open(ROOT / args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print("top features:", [(d["feature"], round(d["mean_drop"], 4))
                                for d in results["permutation_importance_pr_auc"][:8]])

    results["elapsed_seconds"] = round(time.time() - started, 1)
    with open(ROOT / args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print("\nsummary")
    for protocol in ("random", "grouped"):
        for name in ("logistic", "hgb"):
            agg = results[protocol]["models"][name]["aggregate"]
            print(f"{protocol:8s} {name:8s} PR-AUC {agg['pr_auc']['mean']:.4f} "
                  f"+/- {agg['pr_auc']['std']:.4f}  ROC-AUC {agg['roc_auc']['mean']:.4f}")
    print(f"wrote {ROOT / args.out}")


if __name__ == "__main__":
    main()
