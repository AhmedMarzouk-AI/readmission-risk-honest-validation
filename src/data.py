"""Loading, cleaning and feature engineering for the UCI diabetes readmission data.

The dataset is 101,766 hospital encounters from 130 US hospitals, 1999-2008,
one row per encounter. The task is to predict readmission within 30 days.

Almost all of the value of this project is in what this module refuses to do.
Three things in this dataset will silently inflate a model score, and each one
is handled explicitly:

1. Deaths and hospice discharges. `discharge_disposition_id` in {11, 13, 14,
   19, 20, 21} means the patient died or went to hospice. Those encounters
   cannot be readmitted, so they are guaranteed negatives. Leaving them in
   teaches the model "discharge to hospice -> will not return", which is true
   by construction and useless in deployment. They are removed.
2. Repeat patients. 16,341 of the 69,990 patients appear more than once. A
   random row split puts the same patient in train and test, so the model can
   memorise the patient. The honest split groups by patient. The measured cost
   of ignoring this is in the README: it is smaller than the folklore says.
3. Administrative columns. encounter_id is a row counter; patient_nbr is the
   grouping key. Neither is a feature.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# discharge_disposition_id values that mean the encounter ended in death or
# hospice. Source: IDS_mapping.csv shipped with the dataset.
DEATH_OR_HOSPICE_IDS = [11, 13, 14, 19, 20, 21]

# Columns dropped for missingness or because they are identifiers.
DROP_COLUMNS = ["encounter_id", "weight", "payer_code", "medical_specialty"]

# 21 drug columns; the constant ones carry no signal and are dropped in cleaning.
DRUG_COLUMNS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
]

NUMERIC_COLUMNS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]

CATEGORICAL_COLUMNS = [
    "race", "gender", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "max_glu_serum", "A1Cresult", "insulin",
    "diabetesMed", "change", "age_bucket", "diag_1_chapter", "diag_2_chapter",
    "diag_3_chapter",
]


def icd9_chapter(code) -> str:
    """Map an ICD-9 diagnosis code to its chapter, or 'missing'/'other'.

    Chapter boundaries follow the ICD-9-CM tabular list. Grouping codes this way
    keeps ~700 distinct diagnosis strings from turning into 700 one-hot columns
    that each fire a handful of times.
    """
    if pd.isna(code):
        return "missing"
    code = str(code).strip()
    if code.startswith(("V", "E")):
        return "external"
    try:
        value = float(code)
    except ValueError:
        return "other"
    if 250 <= value < 251:
        return "diabetes"
    for lo, hi, name in [
        (390, 459, "circulatory"), (460, 519, "respiratory"), (520, 579, "digestive"),
        (580, 629, "genitourinary"), (630, 679, "pregnancy"), (680, 709, "skin"),
        (710, 739, "musculoskeletal"), (740, 759, "congenital"), (760, 779, "perinatal"),
        (780, 799, "symptoms"), (800, 999, "injury"),
    ]:
        if lo <= value <= hi:
            return name
    return "other"


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the CSV with '?' treated as missing."""
    df = pd.read_csv(path, na_values="?", low_memory=False)
    return df


def clean(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Apply the leakage guards and build model-ready features.

    Returns the cleaned frame and a dict of counts for the README.
    """
    audit: dict = {"raw_rows": int(len(df))}

    df = df.copy()
    df["age_bucket"] = df["age"]  # keep the ordinal bucket label, e.g. '[70-80)'
    df = df.drop(columns=["age"])

    # 1. Remove encounters where readmission is impossible by construction.
    dead = df["discharge_disposition_id"].isin(DEATH_OR_HOSPICE_IDS)
    audit["removed_death_or_hospice"] = int(dead.sum())
    df = df.loc[~dead].copy()

    # Target: readmitted within 30 days.
    df["target"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])

    # 3. Identifiers are not features.
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    # Constant drug columns carry no information; drop them, keep the rest.
    constant = [c for c in DRUG_COLUMNS if c in df.columns and df[c].nunique(dropna=False) <= 1]
    audit["dropped_constant_drug_columns"] = constant
    df = df.drop(columns=constant)

    # ICD-9 codes -> chapters.
    for col in ("diag_1", "diag_2", "diag_3"):
        df[f"{col}_chapter"] = df[col].map(icd9_chapter)
    df = df.drop(columns=["diag_1", "diag_2", "diag_3"])

    audit["rows_after_cleaning"] = int(len(df))
    audit["patients"] = int(df["patient_nbr"].nunique())
    audit["repeat_patients"] = int((df.groupby("patient_nbr").size() > 1).sum())
    audit["positive_rate"] = float(df["target"].mean())
    audit["n_features"] = int(len(feature_columns(df)))
    if verbose:
        print(f"rows {audit['raw_rows']} -> {audit['rows_after_cleaning']} "
              f"(removed {audit['removed_death_or_hospice']} death/hospice encounters)")
        print(f"positive rate {audit['positive_rate']:.4f}, "
              f"{audit['patients']} patients, {audit['repeat_patients']} repeat patients")
    return df, audit


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Everything except the target and the grouping key."""
    return [c for c in df.columns if c not in ("target", "patient_nbr")]


def split_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (X, y, groups). X keeps categorical columns as strings."""
    cols = feature_columns(df)
    X = df[cols].copy()
    y = df["target"].to_numpy(dtype=np.int64)
    groups = df["patient_nbr"].to_numpy()
    return X, y, groups


def drug_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Count of rows per drug column value, for the data section of the README."""
    rows = []
    for col in DRUG_COLUMNS:
        if col in df.columns:
            vc = df[col].value_counts(dropna=False)
            rows.append({"drug": col, "n_levels": int(df[col].nunique(dropna=False)),
                         "top_level": str(vc.index[0]), "top_share": float(vc.iloc[0] / len(df))})
    return pd.DataFrame(rows)
