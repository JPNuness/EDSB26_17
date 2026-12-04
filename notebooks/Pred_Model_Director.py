# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (existing environment)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Prediction model — Director
#
# Estimate the expected number of **recorded readmissions in less than 30 days**
# among a defined population of discharged encounters. The estimate is the sum
# of calibrated probabilities; there is no classification threshold for this role.
#
# This notebook fits **one fixed HGB configuration and one sigmoid calibrator**
# selected in `lab_modelling.ipynb`. It contains no model search, threshold search
# or comparison experiments. Run this notebook before `Pred_Model_Clinician.ipynb`.
# Raw data and the existing `reports/generated/selected_features.csv` are required;
# neither laboratory notebook needs to be rerun.

# %%
ALLOW_FINAL_TEST = False
print("Final test evaluation enabled:", ALLOW_FINAL_TEST)

# %% [markdown]
# ## 1. Existing project inputs
#
# Reuse the team's cleaning, feature engineering, selected inputs and patient
# partitions. All learned preprocessing and model fitting use training data.
# Validation remains development data because it informed the laboratory choices.
# The historically inspected test split is no longer an untouched confirmation set.

# %%
import hashlib
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from IPython.display import display
from scipy.special import logit
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

CURRENT_DIR = Path.cwd().resolve()
PROJECT_ROOT = next(
    (
        candidate
        for parent in (CURRENT_DIR, *CURRENT_DIR.parents)
        for candidate in (parent, parent / "Modelling-EDSB")
        if (candidate / "src/config.py").is_file()
    ),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Start Jupyter in the project or notebooks folder.")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.dataset import add_features, assign_split, clean_data, read_raw_data
from src.features import build_preprocessor

FEATURES_FILE = config.GENERATED / "selected_features.csv"
FEATURES = pd.read_csv(FEATURES_FILE)["feature"].tolist()
SEED = config.SEED
OUTPUT_DIR = config.GENERATED / "prediction_models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
thread_limits = threadpool_limits(limits=2)

assert len(FEATURES) == len(set(FEATURES))
assert set(FEATURES) <= set(config.FINAL_FEATURES)
assert not set(FEATURES) & {
    "encounter_id",
    "patient_nbr",
    "readmitted",
    config.TARGET,
    "split",
}
input_paths = [
    config.RAW_CSV,
    config.IDS_CSV,
    FEATURES_FILE,
    PROJECT_ROOT / "src/config.py",
    PROJECT_ROOT / "src/dataset.py",
    PROJECT_ROOT / "src/features.py",
]
input_fingerprint = hashlib.sha256(
    b"".join(p.read_bytes() for p in input_paths)
).hexdigest()

# %%
df = add_features(clean_data(read_raw_data()))
df["split"] = assign_split(df)
assert df.encounter_id.is_unique
assert df.groupby("patient_nbr")["split"].nunique().max() == 1
train = df.loc[df.split == "train"].reset_index(drop=True)
validation = df.loc[df.split == "validation"].reset_index(drop=True)
X_train, y_train = train[FEATURES], train[config.TARGET]
assert not X_train.isna().any().any()
display(
    pd.DataFrame(
        {
            "Partition": ["Training", "Validation"],
            "Encounters": [len(train), len(validation)],
            "Patients": [train.patient_nbr.nunique(), validation.patient_nbr.nunique()],
        }
    )
)

# %% [markdown]
# ## 2. Fixed model and training-only calibration
#
# The laboratory chose HGB with 300 iterations, learning rate 0.03, 15 leaves,
# minimum leaf size 20, L2 regularization 10 and no class weighting. Internal
# early stopping is disabled to avoid a random encounter-level holdout.
#
# Sigmoid calibration needs predictions for patients excluded from model fitting.
# The following three grouped fits produce those training predictions. They are
# **calibration fitting steps, not model comparisons**: the settings never change,
# and no fold scores or alternative configurations are selected here. The final
# estimator is then fitted on all original training encounters.
#
# This reproduces the laboratory's exact method: logistic regression on the logit
# of patient-disjoint out-of-fold probabilities, with clipping at 1e-6.

# %%
selected_transformers = [
    (name, transformer, [c for c in columns if c in FEATURES])
    for name, transformer, columns in build_preprocessor().transformers
    if any(c in FEATURES for c in columns)
]
preprocessor = ColumnTransformer(
    selected_transformers, verbose_feature_names_out=False
).set_output(transform="pandas")
model_parameters = dict(
    learning_rate=0.03,
    max_iter=300,
    max_leaf_nodes=15,
    min_samples_leaf=20,
    l2_regularization=10.0,
    class_weight=None,
    early_stopping=False,
    random_state=SEED,
)
model = HistGradientBoostingClassifier(**model_parameters)
display(pd.Series(model_parameters, name="Fixed HGB settings").to_frame())

# %%
folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
oof_probabilities = np.full(len(train), np.nan)
for fold, (fit_idx, heldout_idx) in enumerate(
    folds.split(X_train, y_train, train.patient_nbr), start=1
):
    assert set(train.patient_nbr.iloc[fit_idx]).isdisjoint(
        train.patient_nbr.iloc[heldout_idx]
    )
    fold_preprocessor = clone(preprocessor).fit(
        X_train.iloc[fit_idx], y_train.iloc[fit_idx]
    )
    fit_matrix = np.asarray(
        fold_preprocessor.transform(X_train.iloc[fit_idx]), dtype=float
    )
    heldout_matrix = np.asarray(
        fold_preprocessor.transform(X_train.iloc[heldout_idx]), dtype=float
    )
    fold_model = clone(model).fit(fit_matrix, y_train.iloc[fit_idx])
    oof_probabilities[heldout_idx] = fold_model.predict_proba(heldout_matrix)[:, 1]
    print(f"Calibration training fold {fold}/3 completed.")
assert np.isfinite(oof_probabilities).all()
calibrator = LogisticRegression(C=1e6, max_iter=2000, random_state=SEED).fit(
    logit(np.clip(oof_probabilities, 1e-6, 1 - 1e-6)).reshape(-1, 1), y_train
)
preprocessor.fit(X_train, y_train)
model.fit(np.asarray(preprocessor.transform(X_train), dtype=float), y_train)
print("Fixed HGB and sigmoid calibrator fitted using training data only.")

# %% [markdown]
# ## 3. Apply the fixed model
#
# `predict_risk` accepts a dataframe with the team's cleaned, engineered predictors.
# Identifiers and outcomes are not required by the model. Preserve this preprocessing,
# feature order and sigmoid transformation when applying the saved artifact later.
# Dashboard integration is a separate task.


# %%
def predict_risk(encounters):
    matrix = np.asarray(preprocessor.transform(encounters[FEATURES]), dtype=float)
    raw = model.predict_proba(matrix)[:, 1]
    probabilities = calibrator.predict_proba(
        logit(np.clip(raw, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    )[:, 1]
    assert (
        np.isfinite(probabilities).all()
        and ((0 <= probabilities) & (probabilities <= 1)).all()
    )
    return probabilities


def director_metrics(outcomes, probabilities):
    actual, expected = int(outcomes.sum()), float(probabilities.sum())
    return pd.Series(
        {
            "Encounters": len(outcomes),
            "Actual readmissions": actual,
            "Expected readmissions": expected,
            "Signed count bias": expected - actual,
            "Absolute count error": abs(expected - actual),
            "Relative count error": (
                abs(expected - actual) / actual if actual else np.nan
            ),
            "Average Precision": average_precision_score(outcomes, probabilities),
            "ROC-AUC": roc_auc_score(outcomes, probabilities),
            "Brier Score": brier_score_loss(outcomes, probabilities),
            "Log Loss": log_loss(outcomes, probabilities, labels=[0, 1]),
        }
    )


validation_probabilities = predict_risk(validation)
validation_metrics = director_metrics(
    validation[config.TARGET], validation_probabilities
)
display(validation_metrics.to_frame("Validation development"))

# %% [markdown]
# These are descriptive results for the already chosen approach. The laboratory
# selected HGB sigmoid within a tolerance of one readmission per 1,000 of the best
# cohort count error, using Brier as a tie-break. Raw RF had slightly lower numerical
# cohort error. This notebook does not reopen that decision or establish superiority.
# Expected counts are population estimates, not calendar arrivals or occupancy.

# %% [markdown]
# ## 4. Save the single-model artifact and Director policy
#
# `readmission_model.joblib` contains only the fitted preprocessing, one HGB model,
# its calibrator and provenance. The clinician notebook reuses this same artifact.
# These files contain no test predictions. The model still reflects historical
# associations; clinical usefulness and discharge-time availability need external validation.

# %%
versions = {
    "python": platform.python_version(),
    "sklearn": sklearn.__version__,
    "pandas": pd.__version__,
    "numpy": np.__version__,
}
metadata = {
    "model_name": "HGB_sigmoid",
    "model_parameters": model_parameters,
    "features": FEATURES,
    "seed": SEED,
    "versions": versions,
    "input_fingerprint": input_fingerprint,
    "test_evaluated": False,
    "calibration": "sigmoid on logit of threefold patient-OOF training probabilities",
    "training_partition": "original training only; no validation refit",
    "selection_status": "fixed from laboratory validation development",
}
bundle = {
    "preprocessor": preprocessor,
    "model": model,
    "calibrator": calibrator,
    **metadata,
}
joblib.dump(bundle, OUTPUT_DIR / "readmission_model.joblib")
(OUTPUT_DIR / "model_metadata.json").write_text(
    json.dumps(metadata, indent=2), encoding="utf-8"
)
director_policy = {
    "model_name": "HGB_sigmoid",
    "method": "probability_sum",
    "classification_threshold": None,
    "ALLOW_FINAL_TEST": ALLOW_FINAL_TEST,
}
(OUTPUT_DIR / "director_policy.json").write_text(
    json.dumps(director_policy, indent=2), encoding="utf-8"
)
validation_results = validation[["encounter_id", "patient_nbr"]].copy()
validation_results["y"] = validation[config.TARGET]
validation_results["readmission_probability"] = validation_probabilities
validation_results.to_csv(OUTPUT_DIR / "validation_predictions.csv", index=False)
validation_metrics.to_csv(
    OUTPUT_DIR / "director_validation_metrics.csv", header=["value"]
)
print("Saved one calibrated model and the probability-sum policy to", OUTPUT_DIR)

# %% [markdown]
# ## 5. Optional final test evaluation — disabled
#
# Only enable the first-cell flag manually after both stakeholder policies are
# frozen. This branch neither fits anything nor selects a new threshold or model.
# With the flag False, Run All makes no test predictions, summaries or metrics.

# %%
if ALLOW_FINAL_TEST is True:
    test = df.loc[df.split == "test"].reset_index(drop=True)
    test_probabilities = predict_risk(test)
    test_metrics = director_metrics(test[config.TARGET], test_probabilities)
    display(test_metrics.to_frame("Final test"))
    test_metrics.to_csv(OUTPUT_DIR / "director_test_metrics.csv", header=["value"])
    metadata["test_evaluated"] = True
    (OUTPUT_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
else:
    print("Final test SKIPPED: no test predictions or evaluation.")
