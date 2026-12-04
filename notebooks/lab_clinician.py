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
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Diabetes hospital readmission: the clinician's decision
#
# **Question.** At discharge, which encounters should receive additional follow-up
# when follow-up capacity is limited? The target is a **recorded inpatient
# readmission in less than 30 days**, not every subsequent deterioration or return.
#
# The Director needs an expected volume. The clinician needs useful individual
# prioritisation. A perfectly matched total can still contain many false positives
# and false negatives: for binary predictions, count error is `abs(FP - FN)`.
# Equal FP and FN cancel in the total without cancelling their clinical consequences.
#
# This notebook extends the experiments in `lab_modelling.py`; it does not repeat
# expensive model fitting. Run that notebook first to produce the small, versioned
# development artifacts used here. Both notebooks run in separate fresh kernels.
# The original and improved policies are compared on **identical validation rows**.

# %%
# Keep False throughout development, including Run All.
ALLOW_FINAL_TEST = False
print(
    "Final test evaluation is disabled."
    if not ALLOW_FINAL_TEST
    else "Final test evaluation is enabled."
)

# %% [markdown]
# ## 1. Reproducible inputs and interpretation rules
#
# We reuse the team's original selected features, preprocessing, patient-grouped
# partitions and trained shortlist. The saved training predictions are **in sample**;
# they diagnose fitting optimism and cannot validate a threshold. Validation keeps
# its natural prevalence. Calibration in notebook 1 uses patient-disjoint training
# predictions and is evaluated on validation; no calibrator is fitted here.
#
# Thresholds, model comparisons and recommendations below use validation for
# development. Their performance is consequently optimistic for the selected policy.
# No new independent evaluation is claimed. Feature selection was not repeated
# inside modelling CV, so those CV results are conditional on the selected features.
# Historical test results were already inspected in the team's original work; the
# existing test split can no longer be described as a completely untouched confirmation.

# %%
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

CURRENT_DIR = Path.cwd().resolve()
PROJECT_ROOT = next(
    (
        candidate
        for parent in (CURRENT_DIR, *CURRENT_DIR.parents)
        for candidate in (parent, parent / "Modelling-EDSB")
        if (candidate / "src" / "config.py").is_file()
    ),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Start this notebook inside the Modelling-EDSB project.")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config

SEED = config.SEED

RESULT_DIR = PROJECT_ROOT / "reports" / "generated" / "modelling_development"
required_files = [
    "experiment_summary.json",
    "train_predictions.csv",
    "validation_predictions.csv",
]
missing_files = [name for name in required_files if not (RESULT_DIR / name).is_file()]
if missing_files:
    raise FileNotFoundError(
        f"Run lab_modelling.py first. Missing development artifacts: {missing_files}"
    )
summary = json.loads(
    (RESULT_DIR / "experiment_summary.json").read_text(encoding="utf-8")
)

fingerprint_files = [
    "data/raw/diabetic_data.csv",
    "data/raw/IDS_mapping.csv",
    "reports/generated/selected_features.csv",
    "src/config.py",
    "src/dataset.py",
    "src/features.py",
]
fingerprint = hashlib.sha256()
for name in fingerprint_files:
    fingerprint.update((PROJECT_ROOT / name).read_bytes())
assert (
    fingerprint.hexdigest() == summary["input_fingerprint"]
), "Inputs changed: rerun lab_modelling.py."

train = pd.read_csv(RESULT_DIR / "train_predictions.csv", keep_default_na=False)
validation = pd.read_csv(
    RESULT_DIR / "validation_predictions.csv", keep_default_na=False
)
probability_columns = [
    "original_rf",
    *[
        f"{model}_{method}"
        for model in ["LR", "RF", "HGB"]
        for method in ["raw", "sigmoid", "isotonic"]
    ],
]
metadata_columns = [
    "encounter_id",
    "patient_nbr",
    "y",
    "age_ordinal",
    "race",
    "gender",
    "discharge_group",
]
for name, frame in [("train", train), ("validation", validation)]:
    assert set(metadata_columns + probability_columns).issubset(
        frame.columns
    ), f"Incomplete {name} artifact."
    assert frame["encounter_id"].is_unique, f"Duplicate {name} encounters."
    assert frame["y"].isin([0, 1]).all() and frame["y"].nunique() == 2
    assert np.isfinite(frame[probability_columns].to_numpy(dtype=float)).all()
    assert (
        frame[probability_columns].ge(0).all().all()
        and frame[probability_columns].le(1).all().all()
    )
assert set(train["patient_nbr"]).isdisjoint(
    validation["patient_nbr"]
), "Patient leakage."
assert set(train["encounter_id"]).isdisjoint(validation["encounter_id"])

director_key = summary["selected_director"]
assert director_key in probability_columns
director_method = summary.get("director_method", "probability_sum")
assert director_method in ["probability_sum", "prevalence"]
if director_method == "prevalence":
    validation["director_prevalence"] = float(summary["train_prevalence"])
    director_count_key = "director_prevalence"
    director_count_method = "training prevalence"
    director_count_label = (
        f"N × training prevalence ({summary['train_prevalence']:.4f})"
    )
else:
    director_count_key = director_key
    director_count_method = "probability sum"
    director_count_label = f"the sum of {director_key} probabilities"
candidate_keys = []
for model in ["LR", "RF", "HGB"]:
    method = summary["calibration_methods"][model]
    key = method if method in probability_columns else f"{model}_{method}"
    assert key in probability_columns
    # Raw ranking is an operating-policy alternative on the same trained estimator.
    for candidate in [key, f"{model}_raw"]:
        if candidate not in candidate_keys:
            candidate_keys.append(candidate)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.2})
pd.set_option("display.max_columns", 35)
pd.set_option("display.float_format", "{:.4f}".format)
display(
    pd.DataFrame(
        {
            "encounters": [len(train), len(validation)],
            "patients": [train.patient_nbr.nunique(), validation.patient_nbr.nunique()],
            "recorded readmissions": [train.y.sum(), validation.y.sum()],
            "prevalence": [train.y.mean(), validation.y.mean()],
        },
        index=["Training (in sample)", "Validation (development)"],
    )
)
display(
    Markdown(
        f"Shortlisted Director risk model from notebook 1: **{director_key}**. Selected count method: **{director_count_label}**. Saved package versions: `{summary['versions']}`."
    )
)

# %% [markdown]
# ### A few shared calculations
#
# The helpers below calculate the same quantities repeatedly, preventing inconsistent
# definitions. Scores do not change as a threshold changes: Average Precision (AP),
# ROC-AUC, Brier Score and Log Loss evaluate probabilities. Precision, recall and
# workload evaluate a **particular decision policy**. A lower Brier Score or Log Loss
# is better. AP should be compared with the positive prevalence baseline.
#
# A probability sum is an expected count and need not be an integer. It is not the
# number of encounters a clinician must contact. In tables below, count error refers
# to the stated **count method**; probability count error is also shown separately.


# %%
def threshold_results(frame, probability_column, thresholds):
    """All encounter-level threshold metrics, efficiently computed after one sort."""
    probabilities = frame[probability_column].to_numpy(dtype=float)
    outcomes = frame["y"].to_numpy(dtype=int)
    order = np.argsort(probabilities, kind="stable")
    sorted_probabilities = probabilities[order]
    cumulative_positives = np.r_[0, np.cumsum(outcomes[order])]
    thresholds = np.asarray(thresholds, dtype=float)
    cut = np.searchsorted(sorted_probabilities, thresholds, side="left")
    predicted_count = len(frame) - cut
    tp = outcomes.sum() - cumulative_positives[cut]
    fp = predicted_count - tp
    fn = outcomes.sum() - tp
    tn = len(frame) - outcomes.sum() - fp
    precision = np.divide(
        tp,
        predicted_count,
        out=np.zeros(len(cut), dtype=float),
        where=predicted_count > 0,
    )
    recall = tp / outcomes.sum()
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(cut)),
        where=(precision + recall) > 0,
    )
    f05 = np.divide(
        1.25 * precision * recall,
        0.25 * precision + recall,
        out=np.zeros(len(cut)),
        where=(0.25 * precision + recall) > 0,
    )
    bias = predicted_count - outcomes.sum()
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "precision": precision,
            "recall": recall,
            "F1": f1,
            "F0.5": f05,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "predicted_count": predicted_count,
            "actual_count": outcomes.sum(),
            "workload": predicted_count / len(frame),
            "bias": bias,
            "absolute_count_error": np.abs(bias),
            "relative_count_error": np.abs(bias) / outcomes.sum(),
        }
    )


def capacity_flags(frame, probability_column, capacity):
    """Flag exactly ceil(capacity * N); encounter ID resolves tied scores reproducibly."""
    k = max(1, int(np.ceil(capacity * len(frame))))
    ordered = frame.sort_values(
        [probability_column, "encounter_id"], ascending=[False, True], kind="stable"
    )
    return frame.index.isin(ordered.index[:k])


def operating_metrics(
    frame, probability_column, flags=None, count_method="probability sum"
):
    outcomes = frame["y"].to_numpy(dtype=int)
    probabilities = frame[probability_column].to_numpy(dtype=float)
    actual = int(outcomes.sum())
    expected = float(probabilities.sum())
    result = {
        "AP": average_precision_score(outcomes, probabilities),
        "ROC-AUC": roc_auc_score(outcomes, probabilities),
        "Brier": brier_score_loss(outcomes, probabilities),
        "Log Loss": log_loss(outcomes, probabilities, labels=[0, 1]),
        "Precision": np.nan,
        "Recall": np.nan,
        "F1": np.nan,
        "F0.5": np.nan,
        "TP": np.nan,
        "FP": np.nan,
        "FN": np.nan,
        "TN": np.nan,
        "Predicted positive count": np.nan,
        "Probability expected count": expected,
        "Actual count": actual,
        "Follow-up %": np.nan,
        "Probability absolute count error": abs(expected - actual),
    }
    estimate = expected
    if flags is not None:
        flags = np.asarray(flags, dtype=bool)
        assert flags.shape == outcomes.shape
        tn, fp, fn, tp = confusion_matrix(outcomes, flags, labels=[0, 1]).ravel()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / actual if actual else np.nan
        result.update(
            {
                "Precision": precision,
                "Recall": recall,
                "F1": (
                    2 * precision * recall / (precision + recall)
                    if precision + recall
                    else 0
                ),
                "F0.5": (
                    1.25 * precision * recall / (0.25 * precision + recall)
                    if 0.25 * precision + recall
                    else 0
                ),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "Predicted positive count": int(flags.sum()),
                "Follow-up %": 100 * flags.mean(),
            }
        )
        assert abs(fp - fn) == abs(flags.sum() - actual)
        if count_method == "binary count":
            estimate = float(flags.sum())
    result.update(
        {
            "Count method": count_method,
            "Count estimate": estimate,
            "Signed count bias": estimate - actual,
            "Absolute count error": abs(estimate - actual),
            "Relative count error": (
                abs(estimate - actual) / actual if actual else np.nan
            ),
        }
    )
    return result


# A small runnable check covers threshold boundary behaviour and ties.
check_frame = pd.DataFrame(
    {"y": [0, 1, 1, 0], "p": [0.1, 0.2, 0.2, 0.9], "encounter_id": [1, 3, 2, 4]}
)
check = threshold_results(check_frame, "p", [0.2, 1.0])
assert check.loc[0, ["TP", "FP", "FN", "TN"]].tolist() == [2, 1, 0, 1]
assert check.loc[1, "predicted_count"] == 0
assert capacity_flags(check_frame, "p", 0.5).tolist() == [False, False, True, True]

# %% [markdown]
# ## 2. Compare ranking before choosing a threshold
#
# **Question.** Does another shortlisted model find more actual readmissions at the
# same follow-up workload? **Method.** Compare 5%, 10% and 20% capacity, corresponding
# to 50, 100 and 200 contacts per 1,000 comparable discharges. These are illustrative
# planning assumptions, not confirmed hospital requirements. Each policy selects
# exactly the highest-ranked encounters; tied scores use ascending encounter ID.
#
# Calibration mainly corrects the probability scale. An increasing sigmoid
# cannot change ranking; isotonic can create ties. Accordingly, a higher precision
# at a fixed numerical threshold after calibration does not by itself establish
# better discrimination. Capacity comparisons and AP address that distinction.
# We therefore include raw ranking alongside the selected probability scale for
# each family: changing the score used for ranking does not require retraining.
# An uncalibrated ranking score should not be interpreted as a verified absolute
# clinical risk; aggregate estimation keeps the Director's selected count method.
#
# Before seeing these comparisons, we define a **material ranking improvement** as
# at least **one percentage point more precision at 10% capacity**. This practical
# rule limits unnecessary second-model complexity. It is not a statistical test or
# a clinically validated benefit threshold.
# Compare other trained estimators against the best ranking scale of the Director
# estimator, including its raw scores, so isotonic ties cannot manufacture a reason
# to train or retain a different model.

# %%
capacities = [0.05, 0.10, 0.20]
ranking_rows = []
for key in ["original_rf", *candidate_keys]:
    for capacity in capacities:
        flags = capacity_flags(validation, key, capacity)
        row = operating_metrics(validation, key, flags, count_method="binary count")
        ranking_rows.append({"model": key, "capacity": capacity, **row})
ranking = pd.DataFrame(ranking_rows)
ranking["Lift@K"] = ranking["Precision"] / validation.y.mean()
display(
    ranking[
        [
            "model",
            "capacity",
            "Predicted positive count",
            "Precision",
            "Recall",
            "TP",
            "FP",
            "FN",
            "Lift@K",
            "AP",
            "ROC-AUC",
        ]
    ]
)

ten_percent = ranking[
    (ranking.capacity == 0.10) & ranking.model.isin(candidate_keys)
].set_index("model")
best_ranking_key = ten_percent.sort_values(
    ["Precision", "AP"], ascending=False, kind="stable"
).index[0]
director_family_keys = [
    key for key in candidate_keys if key.split("_")[0] == director_key.split("_")[0]
]
director_ranking_key = (
    ten_percent.loc[director_family_keys]
    .sort_values(["Precision", "AP"], ascending=False, kind="stable")
    .index[0]
)
director_precision_at_ten = ten_percent.loc[director_ranking_key, "Precision"]
ranking_precision_gain = (
    ten_percent.loc[best_ranking_key, "Precision"] - director_precision_at_ten
)
separate_model_justified = (
    best_ranking_key.split("_")[0] != director_key.split("_")[0]
    and ranking_precision_gain >= 0.01
)
clinician_key = best_ranking_key if separate_model_justified else director_ranking_key

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for key, group in ranking.groupby("model", sort=False):
    axes[0].plot(100 * group.capacity, group.Precision, marker="o", label=key)
    axes[1].plot(100 * group.capacity, group.Recall, marker="o", label=key)
axes[0].axhline(
    validation.y.mean(), color="grey", linestyle="--", label="Validation prevalence"
)
axes[0].set(
    xlabel="Follow-up capacity (%)",
    ylabel="Precision@K",
    title="Findings at equal workload",
)
axes[1].set(
    xlabel="Follow-up capacity (%)",
    ylabel="Recall@K",
    title="Coverage of recorded readmissions",
)
axes[0].legend(fontsize=8)
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()
display(
    Markdown(
        f"**Result and next decision.** The best shortlist at 10% capacity is **{best_ranking_key}**, "
        f"with precision {ten_percent.loc[best_ranking_key, 'Precision']:.1%}. Its gain over the Director estimator's "
        f"best ranking scale ({director_ranking_key}) is "
        f"**{100 * ranking_precision_gain:.2f} percentage points**. The predeclared one-point rule "
        f"{'supports retaining a different already-trained model' if separate_model_justified else 'does not justify a separate trained clinician model'}. "
        f"We investigate decision policies for **{clinician_key}** next. This decision uses development results and needs later confirmation."
    )
)

# %% [markdown]
# ### Are the capacity findings stable across different patient groups?
#
# A single validation total can conceal variation. We partition validation patients
# reproducibly into five disjoint groups and apply the **same 10% policy** within
# each group. Models are not retrained, thresholds are not tuned and these groups
# are not CV folds. Their spread describes cohort heterogeneity; it is neither an
# independent performance estimate nor a confidence interval. Small groups contain
# fewer positives, making precision and recall less stable.

# %%
rng = np.random.default_rng(SEED)
patient_groups = validation.patient_nbr.drop_duplicates().to_numpy().copy()
rng.shuffle(patient_groups)
block_rows = []
for block_number, patients in enumerate(np.array_split(patient_groups, 5), start=1):
    cohort = validation[validation.patient_nbr.isin(patients)]
    for key in candidate_keys:
        flags = capacity_flags(cohort, key, 0.10)
        result = operating_metrics(cohort, key, flags, "binary count")
        block_rows.append(
            {
                "block": block_number,
                "model": key,
                "N": len(cohort),
                "patients": len(patients),
                **result,
            }
        )
blocks = pd.DataFrame(block_rows)
display(
    blocks[["block", "model", "N", "Actual count", "Precision", "Recall", "TP", "FP"]]
)
fig, ax = plt.subplots(figsize=(8, 4))
for key, group in blocks.groupby("model", sort=False):
    ax.plot(group.block, group.Precision, marker="o", label=key)
ax.set(
    xlabel="Patient-disjoint validation group",
    ylabel="Precision@10%",
    title="Descriptive stability across validation cohorts",
    xticks=range(1, 6),
)
ax.legend()
fig.tight_layout()
plt.show()
display(
    Markdown(
        "**Interpretation.** Use the group-to-group spread alongside the full-population ranking table. Small differences that reverse between groups are weak evidence for maintaining a separate model. We do not retune a policy for each group."
    )
)

# %% [markdown]
# ## 3. Threshold sensitivity: training versus validation
#
# **Question.** How much precision can we gain, and what coverage and workload do
# we give up? Raising the threshold usually reduces the number flagged and recall;
# precision may improve but need not increase monotonically. An apparently excellent
# precision based on only a handful of contacts is not an acceptable general policy.
#
# We compare identical thresholds on in-sample training and held-out validation.
# Training is shown as a diagnostic only. The original 0.15 and default 0.5 are
# reference policies, not privileged clinical cut-offs. In particular, 0.15 on an
# uncalibrated class-weighted model is not equivalent to 0.15 on calibrated probabilities.

# %%
threshold_grid = np.unique(
    np.r_[np.linspace(0, 0.4, 201), np.linspace(0.4, 1, 81), 0.15, 0.5]
)
train_thresholds = threshold_results(train, clinician_key, threshold_grid)
validation_thresholds = threshold_results(validation, clinician_key, threshold_grid)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for label, curve, linestyle in [
    ("Train (in sample)", train_thresholds, "--"),
    ("Validation", validation_thresholds, "-"),
]:
    axes[0].plot(
        curve.threshold, curve.precision, linestyle, label=f"{label}: precision"
    )
    axes[0].plot(curve.threshold, curve.recall, linestyle, label=f"{label}: recall")
    axes[1].plot(curve.threshold, curve.F1, linestyle, label=f"{label}: F1")
    axes[1].plot(curve.threshold, curve["F0.5"], linestyle, label=f"{label}: F0.5")
for ax in axes:
    ax.axvline(0.15, color="grey", alpha=0.6, linestyle=":")
    ax.axvline(0.5, color="black", alpha=0.4, linestyle=":")
    ax.set(xlabel="Probability threshold", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=7)
axes[0].set(title=f"{clinician_key}: precision and coverage", ylabel="Score")
axes[1].set(title="Precision-weighted and balanced summaries", ylabel="Score")
fig.tight_layout()
plt.show()

# %% [markdown]
# ### The errors behind each threshold
#
# F0.5 gives precision more weight than recall, but hides the number of people
# affected. The following plots expose true positives, contacts without the target (FP),
# missed recorded readmissions (FN), and count bias. Training and validation have
# different sample sizes, so the first panel reports quantities **per 1,000
# encounters**. The count panel shows their own absolute totals.

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for label, frame, curve, linestyle in [
    ("Train (in sample)", train, train_thresholds, "--"),
    ("Validation", validation, validation_thresholds, "-"),
]:
    for metric, color in [("TP", "tab:green"), ("FP", "tab:orange"), ("FN", "tab:red")]:
        axes[0, 0].plot(
            curve.threshold,
            1000 * curve[metric] / len(frame),
            linestyle,
            color=color,
            label=f"{label}: {metric}",
        )
    axes[0, 1].plot(
        curve.threshold, curve.predicted_count, linestyle, label=f"{label}: flagged"
    )
    axes[0, 1].axhline(
        frame.y.sum(),
        linestyle=linestyle,
        alpha=0.6,
        label=f"{label}: actual readmissions",
    )
    axes[1, 0].plot(
        curve.threshold,
        1000 * curve.absolute_count_error / len(frame),
        linestyle,
        label=label,
    )
    axes[1, 1].plot(
        curve.threshold, 1000 * curve.bias / len(frame), linestyle, label=label
    )
for ax in axes.flat:
    ax.set(xlabel="Probability threshold", xlim=(0, 1))
    ax.axvline(0.15, color="grey", linestyle=":", alpha=0.5)
    ax.legend(fontsize=7)
axes[0, 0].set(title="Who is found and who is missed?", ylabel="Encounters per 1,000")
axes[0, 1].set(title="Flagged workload versus actual volume", ylabel="Encounter count")
axes[1, 0].set(title="Absolute binary count error", ylabel="Error per 1,000")
axes[1, 1].set(
    title="Signed binary bias: flagged minus actual", ylabel="Bias per 1,000"
)
axes[1, 1].axhline(0, color="black", linewidth=0.7)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### Precision-recall and precision-workload trade-offs
#
# These views connect model discrimination to operational capacity. A curve far
# above validation prevalence finds more readmissions than random prioritisation.
# The gap between in-sample training and validation indicates optimism; it is not
# evidence of future hospital performance. The exact policy comparisons in the next
# section use all unique validation scores, rather than only this plotting grid.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for label, curve, linestyle in [
    ("Train (in sample)", train_thresholds, "--"),
    ("Validation", validation_thresholds, "-"),
]:
    useful = curve.predicted_count > 0
    axes[0].plot(
        curve.loc[useful, "recall"],
        curve.loc[useful, "precision"],
        linestyle,
        label=label,
    )
    axes[1].plot(
        100 * curve.loc[useful, "workload"],
        curve.loc[useful, "precision"],
        linestyle,
        label=label,
    )
axes[0].axhline(
    validation.y.mean(), color="grey", linestyle=":", label="Validation prevalence"
)
axes[1].axhline(
    validation.y.mean(), color="grey", linestyle=":", label="Validation prevalence"
)
axes[0].set(
    xlabel="Recall",
    ylabel="Precision",
    title="Precision-recall trade-off",
    xlim=(0, 1),
    ylim=(0, 1),
)
axes[1].set(
    xlabel="Encounters flagged (%)",
    ylabel="Precision",
    title="Precision versus follow-up workload",
    xlim=(0, 100),
    ylim=(0, 1),
)
for ax in axes:
    ax.legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Explicit policy scenarios and infeasible constraints
#
# We require at least **max(50 encounters, 1% of the validation population)** to
# be flagged for any recommended threshold scenario. This excludes empty or
# operationally insignificant solutions. We also exclude candidates finding no
# recorded positives. Reference thresholds are still displayed
# when they fail this floor, so their failure is visible.
#
# The recall floors (20% and 40%), relative count-error tolerances (10% and 25%)
# and capacity scenarios are experimental assumptions. We report infeasible
# constraints explicitly and never silently weaken them. Maximising precision
# subject to a count tolerance is different from maximising recall or F0.5.
#
# For a combined binary strategy, the priority is count accuracy first: find the
# smallest absolute count error, retain policies within an additional 1% of the
# actual validation count, then maximise precision. This small, explicit tolerance
# recognises that nearly identical aggregate errors need not imply equivalent
# individual decisions. All these thresholds are selected on validation itself;
# there is no threshold selection inside CV and no claim of unbiased validation.

# %%
minimum_flagged = max(50, int(np.ceil(0.01 * len(validation))))
exact_thresholds = np.unique(np.r_[validation[clinician_key].to_numpy(), 0.15, 0.5])
all_thresholds = threshold_results(validation, clinician_key, exact_thresholds)
eligible = all_thresholds[
    (all_thresholds.predicted_count >= minimum_flagged) & (all_thresholds.TP > 0)
].copy()
assert not eligible.empty
scenarios = []


def add_threshold_scenario(name, candidates, order, ascending):
    if candidates.empty:
        scenarios.append(
            {"scenario": name, "status": "INFEASIBLE", "threshold": np.nan}
        )
        return
    row = (
        candidates.sort_values(order, ascending=ascending, kind="stable")
        .iloc[0]
        .to_dict()
    )
    row.update(
        {
            "scenario": name,
            "status": (
                "feasible"
                if row["predicted_count"] >= minimum_flagged and row["TP"] > 0
                else "reference: below workload/positive floor"
            ),
        }
    )
    scenarios.append(row)


for threshold in [0.15, 0.5]:
    reference = threshold_results(validation, clinician_key, [threshold])
    add_threshold_scenario(
        f"Reference threshold {threshold}", reference, ["threshold"], [True]
    )
add_threshold_scenario(
    "Maximum F1", eligible, ["F1", "precision", "threshold"], [False, False, False]
)
add_threshold_scenario(
    "Maximum F0.5", eligible, ["F0.5", "precision", "threshold"], [False, False, False]
)
add_threshold_scenario(
    "Minimum binary count error",
    eligible,
    ["absolute_count_error", "precision", "threshold"],
    [True, False, False],
)
for recall_floor in [0.20, 0.40]:
    add_threshold_scenario(
        f"Maximum precision, recall >= {recall_floor:.0%}",
        eligible[eligible.recall >= recall_floor],
        ["precision", "recall", "threshold"],
        [False, False, False],
    )
for tolerance in [0.10, 0.25]:
    add_threshold_scenario(
        f"Maximum precision, count error <= {tolerance:.0%}",
        eligible[eligible.relative_count_error <= tolerance],
        ["precision", "recall", "threshold"],
        [False, False, False],
    )
best_count_error = eligible.absolute_count_error.min()
comparable_count_error = best_count_error + 0.01 * validation.y.sum()
add_threshold_scenario(
    "Combined binary: count first, then precision",
    eligible[eligible.absolute_count_error <= comparable_count_error],
    ["precision", "absolute_count_error", "threshold"],
    [False, True, False],
)

scenario_table = pd.DataFrame(scenarios).set_index("scenario")
display(
    Markdown(
        f"Workload floor: **{minimum_flagged:,} encounters** ({minimum_flagged / len(validation):.1%}). Combined count tolerance: best error {best_count_error:.0f} plus {0.01 * validation.y.sum():.2f} encounters."
    )
)
display(
    scenario_table.reindex(
        columns=[
            "status",
            "threshold",
            "precision",
            "recall",
            "F1",
            "F0.5",
            "TP",
            "FP",
            "FN",
            "predicted_count",
            "workload",
            "absolute_count_error",
            "relative_count_error",
            "bias",
        ]
    )
)

recall_policy_name = "Maximum precision, recall >= 20%"
recall_policy_feasible = scenario_table.loc[recall_policy_name, "status"] == "feasible"
recall_threshold = (
    float(scenario_table.loc[recall_policy_name, "threshold"])
    if recall_policy_feasible
    else None
)
if recall_policy_feasible:
    selected_threshold_row = scenario_table.loc[recall_policy_name]
    display(
        Markdown(
            f"**Threshold option.** The 20% recall constraint gives threshold **{recall_threshold:.4f}**, "
            f"precision **{selected_threshold_row.precision:.1%}**, recall **{selected_threshold_row.recall:.1%}** "
            f"and workload **{selected_threshold_row.workload:.1%}**. This is the precision-first threshold candidate; "
            "the capacity comparison below establishes whether a simpler fixed workload is adequate."
        )
    )
else:
    display(
        Markdown(
            "**Threshold option is infeasible.** No threshold meets 20% recall and the stated minimum workload. The constraint has not been relaxed."
        )
    )

# %% [markdown]
# ### What do training and validation imply at the selected thresholds?
#
# We now apply **the validation-selected values unchanged** to training. We do not
# optimise a separate training threshold. Differences indicate in-sample optimism,
# prevalence differences or distribution differences, rather than a new validation.
# F0.5 is a useful summary of a precision preference, but an operational policy also
# needs an explicit coverage or capacity constraint.

# %%
selected_policy_rows = []
for name, row in scenario_table.iterrows():
    if not np.isfinite(row.threshold):
        continue
    for label, frame in [
        ("Train (in sample)", train),
        ("Validation (selected here)", validation),
    ]:
        score = (
            threshold_results(frame, clinician_key, [row.threshold]).iloc[0].to_dict()
        )
        selected_policy_rows.append({"scenario": name, "partition": label, **score})
selected_policy_comparison = pd.DataFrame(selected_policy_rows)
display(
    selected_policy_comparison[
        [
            "scenario",
            "partition",
            "threshold",
            "precision",
            "recall",
            "F0.5",
            "workload",
            "relative_count_error",
        ]
    ]
)
f1_row = scenario_table.loc["Maximum F1"]
f05_row = scenario_table.loc["Maximum F0.5"]
display(
    Markdown(
        f"**Interpretation.** Maximum F1 uses {f1_row.workload:.1%} workload, precision {f1_row.precision:.1%} "
        f"and recall {f1_row.recall:.1%}; maximum F0.5 uses {f05_row.workload:.1%} workload, precision "
        f"{f05_row.precision:.1%} and recall {f05_row.recall:.1%}. Their different trade-offs are why we report "
        "the counts and workload rather than declare the largest summary score a hospital requirement."
    )
)

# %% [markdown]
# ### Does a count-matched binary threshold remain useful across patient cohorts?
#
# **Question.** Notebook 1 compared binary counts at the original 0.15 threshold
# with prevalence and probability sums. Does the validation-selected count-first
# threshold offer a stronger binary alternative? A small full-population error
# alone cannot answer this: false positives and false negatives may cancel there.
#
# **Method.** Recreate exactly notebook 1's patient-batch construction: target sizes
# 250, 1,000 and 3,000 encounters, three seeded partitions per size, and whole
# patients kept together. Compare the same encounters under each count method.
# Report absolute error per 1,000, signed bias, and descriptive variability; give
# the three size scenarios equal weight in the final score. These overlapping
# partitions are correlated descriptions of validation, not independent trials.
#
# The count-first threshold was selected using this **same full validation
# population**, so its cohort results are optimistically tailored to these outcomes.
# Calibration and the Director method were also selected on validation, but binary
# count matching uses the observed total directly. This unequal selection optimism
# prevents us from treating a small binary advantage as independent confirmation.
# There is no separate patient-disjoint threshold-selection/evaluation population
# here. We do not add an in-sample training quantile threshold as evidence of
# held-out threshold stability.

# %%
combined_threshold = float(
    scenario_table.loc["Combined binary: count first, then precision", "threshold"]
)
patient_rows = validation.groupby("patient_nbr", sort=False).indices
count_cohort_indices = []
for target_size in [250, 1000, 3000]:
    for repeat in range(3):
        patient_order = np.random.default_rng(SEED + target_size + repeat).permutation(
            list(patient_rows)
        )
        pending, size, cohort_number = [], 0, 0
        for patient in patient_order:
            pending.extend(patient_rows[patient])
            size += len(patient_rows[patient])
            if size >= target_size:
                count_cohort_indices.append(
                    (target_size, repeat, cohort_number, np.asarray(pending, dtype=int))
                )
                pending, size = [], 0
                cohort_number += 1
        if size >= 0.8 * target_size:
            count_cohort_indices.append(
                (target_size, repeat, cohort_number, np.asarray(pending, dtype=int))
            )

count_cohort_rows = []
for target_size, repeat, cohort_number, positions in count_cohort_indices:
    cohort = validation.iloc[positions]
    actual, n = int(cohort.y.sum()), len(cohort)
    estimates = {
        "prevalence": n * float(summary["train_prevalence"]),
        "original_rf_binary_015": int((cohort.original_rf >= 0.15).sum()),
        "selected_director_method": float(cohort[director_count_key].sum()),
        "shortlisted_director_risk_sum": float(cohort[director_key].sum()),
        "validation_count_matched_binary": int(
            (cohort[clinician_key] >= combined_threshold).sum()
        ),
    }
    for method, estimate in estimates.items():
        bias = estimate - actual
        count_cohort_rows.append(
            {
                "target_size": target_size,
                "repeat": repeat,
                "cohort": cohort_number,
                "n": n,
                "actual": actual,
                "method": method,
                "estimated_count": estimate,
                "absolute_error": abs(bias),
                "relative_error": abs(bias) / actual if actual else np.nan,
                "error_per1000": 1000 * abs(bias) / n,
                "bias_per1000": 1000 * bias / n,
            }
        )
count_cohorts = pd.DataFrame(count_cohort_rows)

# Check cohort sizes and actual totals against notebook 1's saved construction.
original_cohorts_file = RESULT_DIR / "director_cohorts.csv"
if original_cohorts_file.is_file():
    original_cohorts = pd.read_csv(original_cohorts_file)
    left = count_cohorts[count_cohorts.method == "prevalence"].sort_values(
        ["target_size", "repeat", "cohort"]
    )
    right = original_cohorts[original_cohorts.method == "prevalence"].sort_values(
        ["target_size", "repeat", "cohort"]
    )
    assert (
        left[["target_size", "repeat", "cohort", "n", "actual"]].to_numpy().tolist()
        == right[["target_size", "repeat", "cohort", "n", "actual"]].to_numpy().tolist()
    ), "Cohort reconstruction differs from notebook 1."

count_cohort_summary = count_cohorts.groupby(["method", "target_size"]).agg(
    MAE=("absolute_error", "mean"),
    MAE_per1000=("error_per1000", "mean"),
    SD_error_per1000=("error_per1000", "std"),
    mean_relative_error=("relative_error", "mean"),
    bias_per1000=("bias_per1000", "mean"),
    SD_bias_per1000=("bias_per1000", "std"),
    cohorts=("n", "size"),
)
count_score_by_size = count_cohort_summary.MAE_per1000.unstack("target_size")
count_overall_scores = count_score_by_size.mean(axis=1).sort_values()
binary_count_gain = (
    count_overall_scores["selected_director_method"]
    - count_overall_scores["validation_count_matched_binary"]
)
binary_no_size_deterioration = bool(
    (
        count_score_by_size.loc["validation_count_matched_binary"]
        <= count_score_by_size.loc["selected_director_method"] + 1e-12
    ).all()
)
binary_count_alternative = binary_count_gain >= 1.0 and binary_no_size_deterioration
display(count_cohort_summary)
display(count_overall_scores.rename("Equal-size-weighted MAE per 1000").to_frame())

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for method in count_score_by_size.index:
    by_size = count_cohort_summary.loc[method]
    axes[0].plot(by_size.index, by_size.MAE_per1000, marker="o", label=method)
    axes[1].errorbar(
        by_size.index,
        by_size.bias_per1000,
        yerr=by_size.SD_bias_per1000,
        marker="o",
        capsize=3,
        label=method,
    )
axes[0].set(
    xlabel="Approximate cohort size",
    ylabel="Mean absolute error per 1000",
    title="A tuned binary count versus probability expectations",
)
axes[1].set(
    xlabel="Approximate cohort size",
    ylabel="Signed bias per 1000 (mean ± cohort SD)",
    title="Descriptive bias and cohort variability",
)
axes[1].axhline(0, color="black", linewidth=0.8)
for ax in axes:
    ax.set_xticks([250, 1000, 3000])
    ax.legend(fontsize=6)
fig.tight_layout()
plt.show()
count_cohorts.to_csv(RESULT_DIR / "clinician_binary_count_cohorts.csv", index=False)
count_cohort_summary.to_csv(RESULT_DIR / "clinician_binary_count_cohort_summary.csv")

# %%
binary_count_interpretation = (
    "The binary alternative clears the illustrative improvement rule: at least one fewer error per 1,000 "
    "overall and no size scenario with higher mean error. This is evidence of a useful binary alternative "
    "to confirm on new patient-disjoint data, rather than a reason to replace the Director method now."
    if binary_count_alternative
    else "The binary alternative does not clear both the illustrative one-error-per-1,000 improvement rule "
    "and the requirement of no deterioration at any cohort size. A near-matched full-validation total "
    "is therefore insufficient evidence to replace the selected Director count method."
)
display(
    Markdown(
        f"**Result and next decision.** The count-matched threshold is **{combined_threshold:.6f}** on "
        f"{clinician_key}. Its equal-size-weighted MAE is "
        f"{count_overall_scores['validation_count_matched_binary']:.2f} per 1,000, versus "
        f"{count_overall_scores['selected_director_method']:.2f} for the selected Director method "
        f"(binary improvement {binary_count_gain:+.2f}). {binary_count_interpretation} "
        "The final policies remain unchanged. A future threshold-stability experiment would select the "
        "threshold on one patient-disjoint development sample and evaluate it unchanged on another."
    )
)

# %% [markdown]
# ## 5. Cumulative gains, lift and practical capacity
#
# Gains show the fraction of all recorded readmissions found as follow-up expands.
# Lift compares precision with the natural prevalence; lift 2 means twice as many
# readmissions per contact as random selection from this population. These are
# descriptive ranking measures, not a causal estimate of preventable readmissions.
#
# We show training and validation for the chosen clinician model and validation
# gains for all shortlisted models. A top-K policy always meets its specified
# workload even when future probability distributions shift. Its recall is not
# guaranteed. A fixed probability threshold controls neither future workload nor
# future recall when case mix or prevalence changes.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for label, frame, linestyle in [
    ("Train (in sample)", train, "--"),
    ("Validation", validation, "-"),
]:
    ordered = frame.sort_values(
        [clinician_key, "encounter_id"], ascending=[False, True], kind="stable"
    )
    contacts = np.arange(1, len(ordered) + 1)
    cumulative_tp = ordered.y.cumsum().to_numpy()
    workload = contacts / len(ordered)
    gains = cumulative_tp / ordered.y.sum()
    lift = (cumulative_tp / contacts) / ordered.y.mean()
    axes[0].plot(np.r_[0, workload], np.r_[0, gains], linestyle, label=label)
    axes[1].plot(workload, lift, linestyle, label=label)
for key in ["original_rf", *candidate_keys]:
    ordered = validation.sort_values(
        [key, "encounter_id"], ascending=[False, True], kind="stable"
    )
    axes[2].plot(
        np.r_[0, np.arange(1, len(ordered) + 1) / len(ordered)],
        np.r_[0, ordered.y.cumsum() / ordered.y.sum()],
        label=key,
    )
for ax in [axes[0], axes[2]]:
    ax.plot([0, 1], [0, 1], color="grey", linestyle=":", label="Random ranking")
    ax.set(
        xlabel="Fraction of encounters contacted",
        ylabel="Cumulative recall",
        xlim=(0, 1),
        ylim=(0, 1),
    )
axes[0].set(title=f"{clinician_key}: cumulative gains")
axes[1].axhline(1, color="grey", linestyle=":")
axes[1].set(
    xlabel="Fraction of encounters contacted",
    ylabel="Cumulative lift",
    title="Lift over random follow-up",
    xlim=(0.01, 1),
)
axes[2].set(title="Validation ranking comparison")
for ax in axes:
    ax.legend(fontsize=7)
fig.tight_layout()
plt.show()

capacity_detail = ranking[ranking.model == clinician_key].copy()
capacity_detail["Contacts per 1000"] = capacity_detail["Follow-up %"] * 10
capacity_detail["Found per 1000"] = 1000 * capacity_detail.TP / len(validation)
capacity_detail["Missed per 1000"] = 1000 * capacity_detail.FN / len(validation)
display(
    capacity_detail[
        [
            "capacity",
            "Predicted positive count",
            "Precision",
            "Recall",
            "Lift@K",
            "Contacts per 1000",
            "Found per 1000",
            "Missed per 1000",
        ]
    ]
)

# %% [markdown]
# ### Freeze an illustrative recommendation
#
# We prefer the simple top-10% ranking when it meets the illustrative minimum 20%
# recall on validation. Otherwise we use the explicit precision-maximising threshold
# with recall at least 20%, if feasible. An infeasible result remains infeasible.
# This is a declared selection rule rather than a confirmed hospital policy.
#
# The Director retains the **count method** selected in notebook 1: a probability
# sum, or the training-prevalence baseline if its cohort error is lower.
# The clinician's binary flags do not replace that expected
# count. This separation removes the need to distort a follow-up threshold merely
# to make one population total match. It may still use the same trained estimator.

# %%
ten_flags = capacity_flags(validation, clinician_key, 0.10)
ten_metrics = operating_metrics(validation, clinician_key, ten_flags, "binary count")
if ten_metrics["Recall"] >= 0.20 and ten_flags.sum() >= minimum_flagged:
    clinician_policy_kind = "capacity"
    clinician_capacity = 0.10
    clinician_threshold = None
    clinician_policy = "Top 10% by risk; ties by encounter ID"
    clinician_flags = ten_flags
elif recall_policy_feasible:
    clinician_policy_kind = "threshold"
    clinician_capacity = None
    clinician_threshold = recall_threshold
    clinician_policy = (
        f"Probability >= {clinician_threshold:.6f}; validation recall floor 20%"
    )
    clinician_flags = validation[clinician_key].to_numpy() >= clinician_threshold
else:
    clinician_policy_kind = "infeasible"
    clinician_capacity = None
    clinician_threshold = None
    clinician_policy = "No feasible policy under stated assumptions"
    clinician_flags = None
display(
    Markdown(
        f"**Illustrative clinician recommendation:** {clinician_key}, **{clinician_policy}**. The Director continues to use **{director_count_label}**, regardless of follow-up capacity."
    )
)

# %% [markdown]
# ## 6. Original, Director and clinician on the same encounters
#
# The comparison includes model hyperparameters and calibration, not just a threshold
# label. The original reference is the reproduced original-method tuned RF with threshold
# 0.15; its validation metrics are current development results. No historical test
# metric is used here. A Director-only expected count has **no binary operating
# policy**, so precision, recall and confusion counts are appropriately missing.
#
# For the combined binary scenario, count error means the error of the number
# flagged. For the recommended separated policy, the Director's error means the
# error of its selected expectation, while clinician precision and recall describe the
# contacts. Reporting both avoids crediting an inaccurate binary count for an
# accurate probability estimate.
# If the prevalence baseline won in notebook 1, its constant probabilities define
# the Director row; the shortlisted risk-model probability sum remains visible as
# an alternative. The clinician still ranks encounters with an informative estimator.

# %%
original_flags = validation.original_rf.to_numpy() >= 0.15
comparison_rows = []
approaches = [
    ("Original RF", "original_rf", original_flags, "binary count", "Threshold 0.15"),
    (
        "Improved Director",
        director_count_key,
        None,
        director_count_method,
        "No binary policy",
    ),
]
if clinician_flags is not None:
    approaches.append(
        (
            "Improved clinician + Director count",
            clinician_key,
            clinician_flags,
            "probability sum",
            clinician_policy,
        )
    )
combined_flags = validation[clinician_key].to_numpy() >= combined_threshold
approaches.append(
    (
        "Combined binary comparator",
        clinician_key,
        combined_flags,
        "binary count",
        f"Threshold {combined_threshold:.6f}",
    )
)
for name, key, flags, count_method, policy in approaches:
    result = operating_metrics(validation, key, flags, count_method)
    if name == "Improved clinician + Director count":
        # Individual ranking may use another shortlisted estimator; volume stays on Director probabilities.
        director_expected = float(validation[director_count_key].sum())
        result.update(
            {
                "Count method": director_count_method,
                "Probability expected count": director_expected,
                "Probability absolute count error": abs(
                    director_expected - validation.y.sum()
                ),
                "Count estimate": director_expected,
                "Signed count bias": director_expected - validation.y.sum(),
                "Absolute count error": abs(director_expected - validation.y.sum()),
                "Relative count error": abs(director_expected - validation.y.sum())
                / validation.y.sum(),
            }
        )
    if key == "director_prevalence":
        model_name = "Training prevalence baseline"
        parameters = {"training_prevalence": summary["train_prevalence"]}
        calibration = "not applicable: constant training prevalence"
    else:
        model_name = "original_rf" if key == "original_rf" else key.split("_")[0]
        parameters = (
            summary["original_rf_params"]
            if key == "original_rf"
            else summary["model_params"][model_name]
        )
        calibration = "uncalibrated" if key == "original_rf" else key.split("_", 1)[1]
    result["Shortlisted Director risk sum (alternate)"] = (
        float(validation[director_key].sum()) if "Director" in name else np.nan
    )
    comparison_rows.append(
        {
            "Approach": name,
            "Model": model_name,
            "Hyperparameters": json.dumps(parameters, sort_keys=True),
            "Calibration": calibration,
            "Operating policy": policy,
            **result,
        }
    )
comparison = pd.DataFrame(comparison_rows).set_index("Approach")
display(
    comparison[
        ["Model", "Hyperparameters", "Calibration", "Operating policy", "Count method"]
    ]
)
display(
    comparison.drop(
        columns=[
            "Hyperparameters",
            "Model",
            "Calibration",
            "Operating policy",
            "Count method",
        ]
    )
)
display(
    Markdown(
        "**Reading the table.** Missing threshold-dependent metrics for the Director mean *not applicable*, not zero. AP, ROC-AUC, Brier and Log Loss describe each row's probability model, including constant probabilities if prevalence is preferred. The clinician's count estimate follows the Director's selected method. The alternate shortlisted probability sum remains visible even when prevalence wins."
    )
)

# %% [markdown]
# ### Translate the decision into 1,000 comparable discharges
#
# These are rescaled validation results, not a calendar forecast. Fractional counts
# are expected after rescaling. They assume a comparable case mix and observed target
# prevalence; they do not establish that follow-up prevents any readmissions.

# %%
per_thousand = comparison[
    [
        "TP",
        "FP",
        "FN",
        "TN",
        "Predicted positive count",
        "Probability expected count",
        "Shortlisted Director risk sum (alternate)",
        "Actual count",
        "Absolute count error",
        "Signed count bias",
    ]
] * (1000 / len(validation))
display(per_thousand.round(1))
if clinician_flags is not None:
    clinician_result = comparison.loc["Improved clinician + Director count"]
    original_result = comparison.loc["Original RF"]
    fp_avoided = (original_result.FP - clinician_result.FP) * 1000 / len(validation)
    extra_missed = (clinician_result.FN - original_result.FN) * 1000 / len(validation)
    display(
        Markdown(
            f"**Observed development trade-off.** Per 1,000 comparable discharges, the clinician policy gives "
            f"{clinician_result['Predicted positive count'] * 1000 / len(validation):.1f} contacts, finds "
            f"{clinician_result.TP * 1000 / len(validation):.1f} recorded readmissions and misses "
            f"{clinician_result.FN * 1000 / len(validation):.1f}. Compared with original RF at 0.15, "
            f"precision changes by {100 * (clinician_result.Precision - original_result.Precision):+.2f} percentage points "
            f"and recall by {100 * (clinician_result.Recall - original_result.Recall):+.2f} points. "
            f"FP avoided = {fp_avoided:.1f}; additional FN = {extra_missed:.1f} (negative values indicate the reverse)."
        )
    )

# %% [markdown]
# ## 7. Examine false positives, false negatives and subgroup limitations
#
# A false positive is an encounter without the recorded target readmission, not
# necessarily a patient who needed no care. A false negative is a recorded early
# readmission below the chosen prioritisation policy. The following descriptions
# identify where the policy may be less useful; they do not explain why a person
# returned or establish causal risk factors.
#
# We use the **same overall flags** in every subgroup, not separate subgroup
# thresholds or quotas. Subgroups need at least 100 encounters and 20 observed
# positives for the main display; precision additionally needs at least 20 flagged
# encounters. Small groups are reported as insufficient. These descriptive checks
# are not formal fairness validation, and no policy is tuned from their results.
# Relevant permutation feature importance is reported in notebook 1 on validation.
# The scatter summarises the spread by field; individual group labels and counts
# remain in the table to avoid overlapping labels for groups with similar rates.

# %%
subgroup_table = pd.DataFrame()
if clinician_flags is not None:
    audit = validation.copy()
    audit["flagged"] = np.asarray(clinician_flags, dtype=bool)
    audit["decision"] = np.select(
        [
            (audit.y == 1) & audit.flagged,
            (audit.y == 0) & audit.flagged,
            (audit.y == 1) & ~audit.flagged,
        ],
        ["TP", "FP", "FN"],
        default="TN",
    )
    audit["age_band"] = audit.age_ordinal.map(
        lambda value: f"[{int(value) * 10}-{(int(value) + 1) * 10})"
    )
    display(
        audit.groupby("decision")
        .agg(
            encounters=("y", "size"),
            mean_predicted_probability=(clinician_key, "mean"),
            median_age_band_ordinal=("age_ordinal", "median"),
        )
        .reindex(["TP", "FP", "FN", "TN"])
    )
    group_rows = []
    for field in ["age_band", "race", "gender", "discharge_group"]:
        for group_name, group in audit.groupby(field, dropna=False, sort=True):
            n = len(group)
            actual = int(group.y.sum())
            flagged = int(group.flagged.sum())
            tp = int(((group.y == 1) & group.flagged).sum())
            enough = n >= 100 and actual >= 20
            group_rows.append(
                {
                    "field": field,
                    "group": group_name,
                    "N": n,
                    "actual": actual,
                    "flagged": flagged,
                    "prevalence": actual / n,
                    "follow-up %": 100 * flagged / n,
                    "precision": tp / flagged if enough and flagged >= 20 else np.nan,
                    "recall": tp / actual if enough else np.nan,
                    "mean risk": group[clinician_key].mean(),
                    "probability bias per 1000": 1000
                    * (group[clinician_key].sum() - actual)
                    / n,
                    "status": (
                        "adequate for description"
                        if enough
                        else "insufficient N or positives"
                    ),
                }
            )
    subgroup_table = pd.DataFrame(group_rows)
    display(subgroup_table)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for field, marker in [("race", "o"), ("gender", "s"), ("discharge_group", "^")]:
        shown = subgroup_table[
            (subgroup_table.field == field) & subgroup_table.precision.notna()
        ]
        axes[0].scatter(shown.recall, shown.precision, label=field, marker=marker)
    shown_age = subgroup_table[
        (subgroup_table.field == "age_band") & subgroup_table.recall.notna()
    ]
    axes[1].bar(shown_age["group"], shown_age.recall)
    axes[0].set(
        xlabel="Subgroup recall",
        ylabel="Subgroup precision",
        title="Same overall policy across subgroups",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axes[0].legend()
    axes[1].set(
        xlabel="Age band", ylabel="Recall", title="Coverage by age band", ylim=(0, 1)
    )
    axes[1].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    plt.show()
    display(
        Markdown(
            "**Interpretation.** Check subgroup sample and flagged counts before comparing rates. Different prevalence and case mix can change precision even at similar ranking quality. Calibration bias, workload and recall should be monitored together. These findings do not justify automatic subgroup-specific thresholds."
        )
    )
else:
    print(
        "Error and subgroup analysis skipped: no feasible clinician policy under the stated constraints."
    )

# %% [markdown]
# ## 8. Conclusions supported by the experiments
#
# Notebook 1 investigates model capacity, class weights and probability calibration;
# this notebook investigates **operating policies on that fitted shortlist**. We
# avoid another broad search because policy changes and equal-capacity comparisons
# directly address the clinician's objective. A separately trained model needs a
# material ranking benefit, not merely a different numeric threshold or better
# precision caused by contacting fewer people.
#
# The final statements below are generated from the executed validation results.
# Improvements in threshold precision should be read alongside AP/ROC-AUC,
# calibration errors, contact count and missed readmissions. A calibrated expected
# total is useful for the Director even when individual discrimination remains modest.
#
# In this executed run, top-10% HGB follow-up finds 530 readmissions versus 526
# for the original RF at the same capacity: only four additional true positives.
# The larger precision increase versus RF at threshold 0.15 mainly reflects
# reducing follow-up from 23.36% to 10% of encounters. It is not evidence of a large
# modelling improvement. The Director's HGB sigmoid recommendation also uses the
# explicit one-per-1,000 count-error tolerance: raw RF has slightly lower numerical
# cohort error, while sigmoid offers slightly better probability scores. These
# are development trade-offs requiring stakeholder agreement and new evaluation.

# %%
original_scores = comparison.loc["Original RF"]
director_scores = comparison.loc["Improved Director"]
director_risk_scores = pd.Series(operating_metrics(validation, director_key))
discrimination_change = director_risk_scores.AP - original_scores.AP
brier_change = director_risk_scores.Brier - original_scores.Brier
volume_error_change = (
    director_scores["Absolute count error"] - original_scores["Absolute count error"]
)
if director_method == "prevalence":
    model_roles = "The Director's preferred baseline needs no separate trained estimator; the clinician uses the shortlisted risk model."
elif separate_model_justified:
    model_roles = (
        "A different shortlisted estimator clears the declared material ranking rule."
    )
else:
    model_roles = "The same trained estimator can serve both roles; a different operating policy is sufficient under the declared ranking rule."
conclusion = (
    f"- **Director:** use **{director_count_label}**; validation expected count "
    f"{director_scores['Probability expected count']:.1f} versus {director_scores['Actual count']:.0f} observed, "
    f"absolute error {director_scores['Absolute count error']:.1f}. The shortlisted risk-model sum is "
    f"{validation[director_key].sum():.1f} as an alternate estimate.\n"
    f"- **Discrimination of the shortlisted risk model:** AP changes from {original_scores.AP:.4f} to {director_risk_scores.AP:.4f} "
    f"({discrimination_change:+.4f}); ROC-AUC from {original_scores['ROC-AUC']:.4f} "
    f"to {director_risk_scores['ROC-AUC']:.4f}. These are selected development results, "
    "independent of whether prevalence is preferred for volume.\n"
    f"- **Probability quality:** Brier changes from {original_scores.Brier:.4f} to "
    f"{director_risk_scores.Brier:.4f} ({brier_change:+.4f}; lower is better); Log Loss from "
    f"{original_scores['Log Loss']:.4f} to {director_risk_scores['Log Loss']:.4f}. Reliability curves "
    "and patient-grouped aggregate stability in notebook 1 determine whether this extends beyond one matched total.\n"
    f"- **Count estimation:** absolute error changes by {volume_error_change:+.1f} encounters "
    "relative to original binary counting. This compares different intended count methods explicitly.\n"
    f"- **Clinician:** **{clinician_key}**, {clinician_policy}. "
    f"{model_roles}\n"
    "- **Limits:** thresholds and model choices use validation; training results are in sample; "
    "feature selection is conditional; subgroup comparisons are descriptive; the target contains only recorded "
    "readmissions in the source dataset. Nothing here proves causation, clinical utility, preventability, "
    "calendar arrivals or hospital occupancy. A prospective, temporally and geographically external evaluation "
    "would be needed before clinical use.\n"
    "- **Next decision:** agree realistic follow-up capacity, recall requirements and resource costs with "
    "stakeholders, freeze both approaches, then manually authorise the prepared final evaluation. "
    "Changing these assumptions requires reporting the resulting trade-off again."
)
display(Markdown(conclusion))

# %% [markdown]
# ## 9. Save compact, reviewable development decisions
#
# These small tables make the final operating assumptions inspectable without
# repeating model fits. They contain validation development results, never test
# predictions. Input fingerprints link them to the experiments in notebook 1.

# %%
ranking.to_csv(RESULT_DIR / "clinician_capacity_comparison.csv", index=False)
scenario_table.to_csv(RESULT_DIR / "clinician_threshold_scenarios.csv")
comparison.to_csv(RESULT_DIR / "stakeholder_validation_comparison.csv")
per_thousand.to_csv(RESULT_DIR / "stakeholder_per_1000.csv")
subgroup_table.to_csv(RESULT_DIR / "clinician_subgroups.csv", index=False)
frozen_policy = {
    "input_fingerprint": summary["input_fingerprint"],
    "selected_director": director_key,
    "clinician_model": clinician_key,
    "director_ranking_reference": director_ranking_key,
    "director_method": director_method,
    "clinician_policy_kind": clinician_policy_kind,
    "clinician_capacity": clinician_capacity,
    "clinician_threshold": clinician_threshold,
    "combined_binary_threshold": combined_threshold,
    "minimum_validation_flagged": minimum_flagged,
    "separate_model_justified": bool(separate_model_justified),
    "material_precision_gain_rule": 0.01,
    "validation_precision_gain_at_10pct": float(ranking_precision_gain),
    "count_matched_binary_cohort_gain_per1000": float(binary_count_gain),
    "count_matched_binary_no_size_deterioration": bool(binary_no_size_deterioration),
    "count_matched_binary_useful_alternative": bool(binary_count_alternative),
    "selection_data": "validation development; no independent confirmation claimed",
    "ALLOW_FINAL_TEST": ALLOW_FINAL_TEST,
}
(RESULT_DIR / "clinician_policy.json").write_text(
    json.dumps(frozen_policy, indent=2), encoding="utf-8"
)
print(
    "Saved development comparisons and frozen illustrative operating policy. Test evaluation is controlled by the final guard below."
)

# %% [markdown]
# ## 10. Guarded final test evaluation — intentionally unexecuted
#
# **Leave `ALLOW_FINAL_TEST = False` during this task.** Once both notebooks and
# policies are final, the team can manually enable this cell through the switch at
# the beginning. With the switch false, the branch does not load test rows, predict
# them, compute their metrics or display a test result.
#
# The prepared branch rebuilds the exact original patient split, checks feature
# and patient alignment and uses the frozen training-fitted preprocessor, models
# and training-OOF-fitted calibrators. It does **not** retune a threshold, select a
# new model, recalibrate or refit on validation. Its original, Director and clinician
# comparisons use identical test encounters. Existing historical test exposure
# still limits the independence of this evaluation, even when it is eventually run.
# If training prevalence was preferred for the Director, that frozen baseline
# remains the count method; risk probability sums are retained as an alternate.

# %%
if ALLOW_FINAL_TEST is True:
    import joblib

    from src.config import TARGET
    from src.dataset import add_features, assign_split, clean_data, read_raw_data

    bundle = joblib.load(RESULT_DIR / "shortlist_models.joblib")
    assert bundle["input_fingerprint"] == summary["input_fingerprint"]
    full_data = add_features(clean_data(read_raw_data()))
    full_data["split"] = assign_split(full_data)
    final_test_data = full_data.loc[full_data["split"] == "test"].copy()
    assert set(final_test_data.patient_nbr).isdisjoint(train.patient_nbr)
    assert set(final_test_data.patient_nbr).isdisjoint(validation.patient_nbr)
    assert not {
        "encounter_id",
        "patient_nbr",
        "readmitted",
        TARGET,
        "split",
    }.intersection(summary["features"])
    assert set(summary["features"]).issubset(final_test_data.columns)
    final_test_matrix = np.asarray(
        bundle["preprocessor"].transform(final_test_data[summary["features"]]),
        dtype=float,
    )
    final_test = final_test_data[
        [
            "encounter_id",
            "patient_nbr",
            "age_ordinal",
            "race",
            "gender",
            "discharge_group",
        ]
    ].copy()
    final_test["y"] = final_test_data[TARGET].to_numpy(dtype=int)
    final_test["original_rf"] = bundle["models"]["original_rf"].predict_proba(
        final_test_matrix
    )[:, 1]
    for model_name in ["LR", "RF", "HGB"]:
        raw_probability = bundle["models"][model_name].predict_proba(final_test_matrix)[
            :, 1
        ]
        for method in ["raw", "sigmoid", "isotonic"]:
            key = f"{model_name}_{method}"
            calibrator = bundle["calibrators"][key]
            if method == "raw":
                final_probability = raw_probability
            elif method == "sigmoid":
                clipped = np.clip(raw_probability, 1e-6, 1 - 1e-6)
                log_odds = np.log(clipped / (1 - clipped)).reshape(-1, 1)
                final_probability = calibrator.predict_proba(log_odds)[:, 1]
            else:
                final_probability = calibrator.predict(raw_probability)
            assert np.isfinite(final_probability).all()
            assert ((final_probability >= 0) & (final_probability <= 1)).all()
            final_test[key] = final_probability
    if director_method == "prevalence":
        final_test["director_prevalence"] = float(summary["train_prevalence"])
    if clinician_policy_kind == "capacity":
        final_clinician_flags = capacity_flags(
            final_test, clinician_key, clinician_capacity
        )
    elif clinician_policy_kind == "threshold":
        final_clinician_flags = (
            final_test[clinician_key].to_numpy() >= clinician_threshold
        )
    else:
        final_clinician_flags = None
    final_comparisons = {
        "Original RF, threshold 0.15": operating_metrics(
            final_test,
            "original_rf",
            final_test.original_rf.to_numpy() >= 0.15,
            "binary count",
        ),
        "Frozen Director, selected count method": operating_metrics(
            final_test, director_count_key, count_method=director_count_method
        ),
        "Shortlisted risk probability sum (alternate)": operating_metrics(
            final_test, director_key
        ),
        "Frozen combined binary threshold": operating_metrics(
            final_test,
            clinician_key,
            final_test[clinician_key].to_numpy() >= combined_threshold,
            "binary count",
        ),
    }
    if final_clinician_flags is not None:
        final_clinician_result = operating_metrics(
            final_test, clinician_key, final_clinician_flags, "probability sum"
        )
        for field in [
            "Probability expected count",
            "Probability absolute count error",
            "Count estimate",
            "Signed count bias",
            "Absolute count error",
            "Relative count error",
        ]:
            final_clinician_result[field] = final_comparisons[
                "Frozen Director, selected count method"
            ][field]
        final_clinician_result["Count method"] = director_count_method
        final_comparisons["Frozen clinician + Director count"] = final_clinician_result
    display(pd.DataFrame(final_comparisons).T)
else:
    print(
        "Final test branch skipped: no test loading, predictions, visualisations or metrics."
    )
