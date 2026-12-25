"""Tests for the three leakage guards.

Each test corresponds to a sentence in the README. If one of them fails, the
headline numbers are not comparable to the ones in the table.
"""

import numpy as np
import pandas as pd

from src.data import (DEATH_OR_HOSPICE_IDS, clean, icd9_chapter, load_raw,
                      split_features)


def tiny_frame():
    """Two encounters: one death discharge that must be dropped, one real one."""
    rows = [
        {"encounter_id": 1, "patient_nbr": 100, "race": "Caucasian", "gender": "Female",
         "age": "[70-80)", "weight": "?", "admission_type_id": 1,
         "discharge_disposition_id": 11, "admission_source_id": 1, "time_in_hospital": 3,
         "payer_code": "?", "medical_specialty": "?", "num_lab_procedures": 40,
         "num_procedures": 1, "num_medications": 10, "number_outpatient": 0,
         "number_emergency": 0, "number_inpatient": 0, "diag_1": "250.83", "diag_2": "?",
         "diag_3": "?", "number_diagnoses": 5, "max_glu_serum": "None", "A1Cresult": "None",
         "metformin": "No", "repaglinide": "No", "nateglinide": "No", "chlorpropamide": "No",
         "glimepiride": "No", "acetohexamide": "No", "glipizide": "No", "glyburide": "No",
         "tolbutamide": "No", "pioglitazone": "No", "rosiglitazone": "No", "acarbose": "No",
         "miglitol": "No", "troglitazone": "No", "tolazamide": "No", "examide": "No",
         "citoglipton": "No", "insulin": "No", "glyburide-metformin": "No",
         "glipizide-metformin": "No", "glimepiride-pioglitazone": "No",
         "metformin-rosiglitazone": "No", "metformin-pioglitazone": "No",
         "change": "No", "diabetesMed": "No", "readmitted": "NO"},
    ]
    other = dict(rows[0])
    other.update({"encounter_id": 2, "patient_nbr": 101, "discharge_disposition_id": 1,
                  "readmitted": "<30", "diag_1": "428", "diag_2": "250.01"})
    return pd.DataFrame(rows + [other])


def test_death_and_hospice_rows_are_removed():
    df, audit = clean(tiny_frame(), verbose=False)
    assert audit["removed_death_or_hospice"] == 1
    assert df["discharge_disposition_id"].astype(int).isin(DEATH_OR_HOSPICE_IDS).sum() == 0


def test_target_is_readmitted_within_30_days():
    df, _ = clean(tiny_frame(), verbose=False)
    assert set(df["target"].unique()) == {1}
    assert "readmitted" not in df.columns


def test_identifiers_are_not_features():
    df, _ = clean(tiny_frame(), verbose=False)
    X, y, groups = split_features(df)
    assert "encounter_id" not in X.columns
    assert "patient_nbr" not in X.columns
    assert len(y) == len(groups) == len(X)


def test_icd9_chapters():
    assert icd9_chapter("250.83") == "diabetes"
    assert icd9_chapter("428") == "circulatory"
    assert icd9_chapter("486") == "respiratory"
    assert icd9_chapter("V58") == "external"
    assert icd9_chapter(np.nan) == "missing"
