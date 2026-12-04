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
# # Prediction model — Clinician
#
# Apply the **same calibrated HGB** prepared by `Pred_Model_Director.ipynb` and flag
# the highest-risk **10% of a defined discharged-encounter cohort** for follow-up.
# This is the fixed illustrative policy from `lab_clinician.ipynb`, not a confirmed
# hospital requirement. It requires a population to rank; it is not a universal
# probability threshold of 0.15 and cannot assign a capacity-based flag in isolation.
#
# Run `Pred_Model_Director.ipynb` first to create the saved model. This notebook
# runs independently in a fresh kernel, loads one model, and performs no fitting,
# model comparisons or threshold experiments. It prepares the prediction contract
# for later dashboard work without implementing that integration.

# %%
ALLOW_FINAL_TEST = False
print("Final test evaluation enabled:", ALLOW_FINAL_TEST)

# %% [markdown]
# ## 1. Load and verify the single saved model
#
# Reuse the same selected features and original partitions. Check the input
# fingerprint and scikit-learn version before loading the local fitted artifact.
# No validation outcomes are used to change the saved model or the 10% policy.

# %%
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from IPython.display import display
from scipy.special import logit
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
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

OUTPUT_DIR = config.GENERATED / "prediction_models"
MODEL_FILE = OUTPUT_DIR / "readmission_model.joblib"
if not MODEL_FILE.is_file() or not (OUTPUT_DIR / "model_metadata.json").is_file():
    raise FileNotFoundError(
        "Run notebooks/Pred_Model_Director.ipynb first to fit and save the fixed model."
    )
metadata = json.loads((OUTPUT_DIR / "model_metadata.json").read_text(encoding="utf-8"))
FEATURES_FILE = config.GENERATED / "selected_features.csv"
FEATURES = pd.read_csv(FEATURES_FILE)["feature"].tolist()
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
if input_fingerprint != metadata["input_fingerprint"]:
    raise ValueError(
        "Project inputs changed: regenerate the fixed Director model before applying it."
    )
if sklearn.__version__ != metadata["versions"]["sklearn"]:
    raise RuntimeError(
        "Use the same scikit-learn version as the saved model, or regenerate it."
    )
assert FEATURES == metadata["features"]
assert metadata["model_name"] == "HGB_sigmoid"
bundle = joblib.load(MODEL_FILE)
assert bundle["input_fingerprint"] == input_fingerprint
preprocessor, model, calibrator = (
    bundle["preprocessor"],
    bundle["model"],
    bundle["calibrator"],
)
thread_limits = threadpool_limits(limits=2)
FOLLOW_UP_CAPACITY = 0.10
print(
    "Using saved", metadata["model_name"], "with follow-up capacity", FOLLOW_UP_CAPACITY
)

# %%
df = add_features(clean_data(read_raw_data()))
df["split"] = assign_split(df)
assert df.encounter_id.is_unique
assert df.groupby("patient_nbr")["split"].nunique().max() == 1
validation = df.loc[df.split == "validation"].reset_index(drop=True)
print("Validation encounters:", len(validation))

# %% [markdown]
# ## 2. Predict risk and apply the fixed capacity policy
#
# `predict_risk` expects cleaned and engineered discharge-time predictors. No
# identifier or outcome enters the model. `apply_follow_up_policy` ranks a whole
# cohort, flags `ceil(0.10 * N)` encounters and resolves equal probabilities by
# ascending encounter ID. The returned rows stay in their original order.
# The Director's expected volume remains the sum of all probabilities; the number
# flagged is the planned workload, not an estimate of actual readmissions.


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


def apply_follow_up_policy(encounters, probabilities):
    assert len(encounters) > 0 and encounters.encounter_id.is_unique
    results = encounters[["encounter_id", "patient_nbr"]].reset_index(drop=True).copy()
    results["readmission_probability"] = probabilities
    ranking = results.sort_values(
        ["readmission_probability", "encounter_id"], ascending=[False, True]
    )
    results["risk_rank"] = pd.Series(
        np.arange(1, len(results) + 1), index=ranking.index
    )
    results["follow_up"] = results.risk_rank <= int(
        np.ceil(FOLLOW_UP_CAPACITY * len(results))
    )
    return results


validation_probabilities = predict_risk(validation)
validation_results = apply_follow_up_policy(validation, validation_probabilities)
validation_results["y"] = validation[config.TARGET]
display(validation_results.sort_values("risk_rank").head(10))

# %% [markdown]
# ## 3. Describe this fixed policy on validation
#
# This is one evaluation of the already selected operating policy. The laboratory
# used validation to choose it, so these results are development descriptions.
# Higher precision comes with lower recall and fewer follow-ups. At equal capacity,
# the lab found little ranking improvement over the original RF. A separate
# clinician estimator was not justified. No causal or clinical benefit is established.


# %%
def clinician_metrics(outcomes, results):
    flags = results.follow_up.to_numpy()
    probabilities = results.readmission_probability.to_numpy()
    tn, fp, fn, tp = confusion_matrix(outcomes, flags, labels=[0, 1]).ravel()
    actual, expected = int(outcomes.sum()), float(probabilities.sum())
    return pd.Series(
        {
            "Encounters": len(outcomes),
            "Flagged for follow-up": int(flags.sum()),
            "Follow-up fraction": flags.mean(),
            "Precision": precision_score(outcomes, flags, zero_division=0),
            "Recall": recall_score(outcomes, flags, zero_division=0),
            "F1": f1_score(outcomes, flags, zero_division=0),
            "F0.5": fbeta_score(outcomes, flags, beta=0.5, zero_division=0),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "Average Precision": average_precision_score(outcomes, probabilities),
            "ROC-AUC": roc_auc_score(outcomes, probabilities),
            "Brier Score": brier_score_loss(outcomes, probabilities),
            "Log Loss": log_loss(outcomes, probabilities, labels=[0, 1]),
            "Director expected readmissions": expected,
            "Actual readmissions": actual,
            "Director absolute count error": abs(expected - actual),
        }
    )


validation_metrics = clinician_metrics(validation[config.TARGET], validation_results)
display(validation_metrics.to_frame("Validation development"))

# %% [markdown]
# ## 4. Save the policy and validation predictions
#
# Later integration should load the shared model and apply this ranking policy
# to a clearly defined cohort. There is one saved estimator for both stakeholders.
# Capacity is an experimental assumption requiring stakeholder agreement; changing
# it changes the operating policy and should be assessed back in the laboratory.

# %%
clinician_policy = {
    "model_name": "HGB_sigmoid",
    "shared_model_file": MODEL_FILE.name,
    "method": "top_fraction_by_risk",
    "follow_up_capacity": FOLLOW_UP_CAPACITY,
    "rounding": "ceil",
    "tie_break": "encounter_id ascending",
    "classification_threshold": None,
    "input_fingerprint": input_fingerprint,
    "ALLOW_FINAL_TEST": ALLOW_FINAL_TEST,
}
(OUTPUT_DIR / "clinician_policy.json").write_text(
    json.dumps(clinician_policy, indent=2), encoding="utf-8"
)
validation_results.to_csv(
    OUTPUT_DIR / "clinician_validation_predictions.csv", index=False
)
validation_metrics.to_csv(
    OUTPUT_DIR / "clinician_validation_metrics.csv", header=["value"]
)
print("Saved the fixed follow-up policy. No additional estimator was fitted.")

# %% [markdown]
# ## 5. Optional final test evaluation — disabled
#
# Only enable the first-cell flag manually after the model and both policies are
# frozen. This applies the existing 10% policy unchanged and performs no fitting.
# It must not be used to choose a new capacity or threshold. Historical test
# exposure limits the independence of this evaluation.

# %%
if ALLOW_FINAL_TEST is True:
    test = df.loc[df.split == "test"].reset_index(drop=True)
    test_probabilities = predict_risk(test)
    test_results = apply_follow_up_policy(test, test_probabilities)
    test_metrics = clinician_metrics(test[config.TARGET], test_results)
    display(test_metrics.to_frame("Final test"))
    test_metrics.to_csv(OUTPUT_DIR / "clinician_test_metrics.csv", header=["value"])
else:
    print("Final test SKIPPED: no test predictions or evaluation.")
