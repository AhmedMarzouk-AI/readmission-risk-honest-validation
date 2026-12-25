# Readmission risk: a tabular model with validation you can defend

Predicting which hospital encounters end in a readmission within 30 days, on the
UCI "Diabetes 130-US hospitals" dataset, with the validation protocol treated as
the actual subject of the project rather than an afterthought.

**Headline:** gradient boosting reaches **PR-AUC 0.228 +/- 0.011** on
patient-grouped 5-fold cross-validation, against a **0.114 base rate**. A
logistic regression on the same features gets 0.214. Both numbers are lift over
a rare-event baseline, and both are far from a usable triage tool, which is the
first thing this README says out loud.

| Model | Split | PR-AUC | ROC-AUC | Brier | ECE (10 bin) |
|---|---|---|---|---|---|
| Base rate (predict 0.114 for everyone) | - | 0.114 | 0.500 | 0.100 | 0.000 |
| Logistic regression | patient-grouped 5-fold | 0.214 +/- 0.007 | 0.661 +/- 0.007 | 0.0970 | 0.0074 |
| Gradient boosting (HGB) | patient-grouped 5-fold | **0.228 +/- 0.011** | 0.670 +/- 0.009 | 0.0961 | 0.0060 |
| Gradient boosting (HGB) | random 5-fold | 0.231 +/- 0.007 | 0.671 +/- 0.006 | 0.0960 | 0.0057 |

Every number above is written by `scripts/run_all.py` into `results/metrics.json`
on the machine described under *Reproducing*.

## The problem

A hospital wants to know, at discharge, which patients are likely to come back
within 30 days, so that follow-up capacity goes to the patients who need it.
The label is `readmitted == "<30"`. Positive rate is 11.4%, so this is a rare
event problem: accuracy is useless (predicting "nobody is readmitted" scores
88.6%), and PR-AUC is the metric that matters.

## The data

UCI Machine Learning Repository, dataset 296, "Diabetes 130-US hospitals for
years 1999-2008": <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008>

101,766 encounters, 50 columns, 130 US hospitals, one row per encounter.
`scripts/download_data.py` fetches it; the CSV is not vendored into this repo.

Three things in this dataset silently inflate a model's score. All three are
handled in `src/data.py`, and the counts below come from the run:

1. **Death and hospice discharges.** `discharge_disposition_id` in
   {11, 13, 14, 19, 20, 21} means the patient died or went to hospice. Those
   encounters cannot be readmitted, so they are guaranteed negatives. **2,423
   rows removed**, leaving 99,343.
2. **Repeat patients.** 16,341 of 69,990 patients appear more than once. A
   random row split puts the same patient in train and test, so a model can
   memorise the patient instead of learning the pattern. The main protocol
   groups by patient.
3. **Administrative columns.** `encounter_id` is a row counter and
   `patient_nbr` is the grouping key. Neither is a feature. `weight`,
   `payer_code` and `medical_specialty` are dropped for missingness (97%, 40%,
   49% respectively), and the two constant drug columns (`examide`,
   `citoglipton`) carry no information.

ICD-9 diagnosis codes are grouped into chapters (circulatory, respiratory,
diabetes, ...) rather than one-hot encoded as 700 distinct strings, most of
which appear a handful of times. That keeps the feature count at 42.

## What I did

* **Two protocols, run on purpose.** `GroupKFold` by patient, and a plain
  stratified random split. The difference between them is the leakage that a
  random split would have hidden.
* **Two models.** Logistic regression on one-hot features (the baseline a
  reviewer should expect) and histogram gradient boosting with native
  categorical splits. Both are sklearn `Pipeline`s, so preprocessing is fitted
  inside each fold and never on held-out rows.
* **Calibration, not just ranking.** Brier score and a 10-bin reliability table,
  because a risk score that says 0.30 when the true rate is 0.15 is worse than
  useless in a clinical workflow.
* **A cost-based operating point.** The dataset has no billing data, so costs
  are expressed as a ratio (a missed readmission costs N times a false alarm),
  never as invented dollars. At a ratio of 10 the model operates at 16%
  precision and 72% recall; at a ratio of 5, 23% precision and 34% recall.

## The finding I did not expect

The leakage everyone warns about, patient leakage, is worth **0.003 PR-AUC** on
this dataset (0.231 random vs 0.228 grouped for the same model), and 0.0005 for
logistic regression.

That is the honest result and it is more useful than a dramatic one. The reason
is that these features are almost all encounter-level measurements, so seeing
the same patient twice does not hand the model much it could not get from a
different patient with a similar history. Grouping by patient is still the right
protocol, because it costs nothing and it is the only way to know; but a
write-up that claims "grouping fixed my leakage problem and my score dropped 10
points" would be inventing a result that is not here. The real weakness of this
model is not leakage, it is that the label is rare and the signal is thin.

## Where it fails

* **Precision is low at any useful operating point.** At 20% precision the model
  catches 47% of readmissions (5-fold mean); at 30% precision, 19%. In plain
  terms, four out of five patients it flags do not come back. That is a
  screening tool at best.
* **It is mostly a utilisation counter.** Permutation importance on held-out
  data (drop in PR-AUC when a feature is shuffled): `number_inpatient` 0.068,
  `discharge_disposition_id` 0.050, then diagnosis chapters at 0.010 and below.
  The model has learned "this patient has been in hospital a lot", which is true
  and clinically unhelpful on its own.
* **The second feature is a discharge decision, not a patient property.**
  `discharge_disposition_id` is recorded when the patient leaves, so a model
  using it cannot score anyone before discharge planning.
* **No temporal validation is possible.** Dates are de-identified, so I cannot
  test whether a model trained on 1999-2005 still works in 2008. Anyone
  deploying this needs that test and this dataset cannot provide it.
* **Old and single-country.** 1999-2008, 130 US hospitals, and the 30-day
  readmission definition is a US policy construct. Nothing here transfers to a
  different health system without revalidation.
* **No claim of clinical validity.** This is a public-data exercise in
  methodology, not a medical device.

## Decisions, and how I would defend them

* **Why PR-AUC and not ROC-AUC.** With 11% positives, ROC-AUC stays flattering
  while precision collapses. PR-AUC has the base rate as its floor, so 0.228
  against 0.114 is a real 2x lift and impossible to mistake for good.
* **Why group by patient.** Multiple encounters per patient are not independent
  observations. I measured the size of the effect instead of assuming it; it is
  small here, and reporting that honestly is worth more than a dramatic claim.
* **Why logistic regression is in the table.** If a linear model with 42
  features gets within 0.014 PR-AUC of boosting, the nonlinearity is not where
  the value is, and the simpler model is easier to explain to a clinician.
* **Why remove death/hospice rows rather than keep them.** They are negatives by
  construction. Keeping them teaches the model an administrative rule and
  inflates every metric.
* **Why a cost ratio and not dollars.** Inventing a dollar cost per readmission
  would put a fabricated number in a table, which is exactly what this project
  is written to avoid. The ratio makes the assumption explicit and adjustable.
* **Why calibration is reported.** The intended use is ranking patients for a
  fixed follow-up budget, which needs ranking; but any threshold decision needs
  probabilities that mean something. ECE of 0.006 over 10 bins says they do.

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py          # fetches the UCI zip into data/
python scripts/run_all.py --importance   # ~6 minutes on one CPU core
```

Runtime on the machine used here (1 vCPU, 2 GB RAM, no GPU): 20 model fits plus a
permutation-importance pass in **5.5 minutes**; the slowest single fit is 8.9 s
(gradient boosting, 250 iterations). Memory peak is under 1 GB.

Results land in `results/metrics.json` (all aggregates, per-fold numbers,
calibration table, cost thresholds, permutation importance) and
`results/oof_*.npy` (out-of-fold predictions, if you want to recompute any metric
yourself).

## Layout

```
src/data.py      loading, the three leakage guards, ICD-9 chapter mapping
src/models.py    the two pipelines and every metric used above
scripts/run_all.py   both protocols, both models, writes results/metrics.json
tests/           unit tests for the cleaning rules that matter
```

## Data licence

The dataset is public and redistributed by UCI under its own terms; check the
UCI page before reusing it. No patient-level data is vendored in this
repository.
