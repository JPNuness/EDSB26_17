# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# ## Diabetes: Hospital Readmission
#
# ### Feature selection
#
# **Core Question:** At the moment of hospital discharge, estimate the risk that a diabetic patient will be readmitted as an inpatient in less
# than 30 days, to prioritize additional follow-up.
#
# The preprocessed dataset has 34 input features (148 columns after one-hot encoding). With this few features, the goal of feature selection is
# mainly to **remove redundancy and keep the model interpretable**, while not losing predictive performance.
#
# **Rules followed throughout this notebook:**
#
# - Selection uses the **training rows only**. The validation set is only used at the end, to compare feature sets. The test set is not used.
# - Cross-validation inside the training rows is **grouped by patient** (`StratifiedGroupKFold`), for the same reason the original split was:
#   encounters of the same patient must never be on both sides of a fold.
# - The learned preprocessing (`src.features.build_preprocessor`) is fitted **inside each fold**, so no fold sees statistics from its own validation rows.
# - Selection is done at the level of the **original variable**: a categorical variable is kept or dropped as a whole, not dummy by dummy.
#
# **Index**
#
# 0. Setup
# 1. Baseline
# 2. Redundancy between features
# 3. Univariate relevance
# 4. Multivariate selection (L1 logistic regression and permutation importance)
# 5. Final selection and validation
#

# %%
# %reload_ext autoreload
# %autoreload 2

# %% [markdown]
# ### 0. Setup
#
# The data is rebuilt from the raw file with the same functions used in `preprocessing.py`. This keeps `patient_nbr`, which is needed for
# grouped cross-validation and is not stored in the processed CSVs.
#

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path.cwd().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.dataset import read_raw_data, clean_data, add_features, assign_split
from src.features import build_preprocessor

pd.set_option("display.float_format", "{:.4f}".format)

df = add_features(clean_data(read_raw_data()))
df["split"] = assign_split(df)

rng = np.random.default_rng(config.SEED)
df["random_noise"] = rng.normal(size=len(df))

train = df[df["split"] == "train"].reset_index(drop=True)
validation = df[df["split"] == "validation"].reset_index(drop=True)

INPUTS = config.FINAL_FEATURES + ["random_noise"]
X_train, y_train, groups = train[INPUTS], train[config.TARGET], train["patient_nbr"]
X_val, y_val = validation[INPUTS], validation[config.TARGET]

FOLDS = list(
    StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED).split(
        X_train, y_train, groups
    )
)

print(f"Train: {len(train):,} encounters | Validation: {len(validation):,} encounters")
print(f"Target rate (train): {y_train.mean():.2%}")

# %% [markdown]
# `random_noise` is a column of random values with no relation to the target. It is used as a **benchmark** in section 4: a feature that
# is not more important than random noise does not carry useful information.
#
# The helpers below build a model pipeline that keeps only a given list of variables, and evaluate it with grouped cross-validation.
# The main metric is **PR-AUC** (average precision), because the positive class is rare (≈11%). ROC-AUC is reported as a complement.
#


# %%
def source_variable(column):
    matches = [v for v in INPUTS if column == v or column.startswith(v + "_")]
    return max(matches, key=len)


class KeepVariables(BaseEstimator, TransformerMixin):
    def __init__(self, variables):
        self.variables = variables

    def fit(self, X, y=None):
        self.columns_ = [c for c in X.columns if source_variable(c) in self.variables]
        return self

    def transform(self, X):
        return X[self.columns_]


def make_model(variables, estimator):
    preprocessing = ColumnTransformer(
        [
            ("features", build_preprocessor(), config.FINAL_FEATURES),
            ("noise", "passthrough", ["random_noise"]),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("keep", KeepVariables(variables)),
            ("model", estimator),
        ]
    )


def logistic(C=1.0, l1_ratio=0):
    solver = "liblinear" if l1_ratio == 1 else "lbfgs"
    return LogisticRegression(
        C=C, l1_ratio=l1_ratio, solver=solver, class_weight="balanced", max_iter=2000
    )


def boosting():
    return HistGradientBoostingClassifier(
        class_weight="balanced", random_state=config.SEED
    )


def cv_scores(variables, estimator):
    pr, roc = [], []
    for fit_idx, eval_idx in FOLDS:
        model = make_model(variables, estimator).fit(
            X_train.iloc[fit_idx], y_train.iloc[fit_idx]
        )
        proba = model.predict_proba(X_train.iloc[eval_idx])[:, 1]
        pr.append(average_precision_score(y_train.iloc[eval_idx], proba))
        roc.append(roc_auc_score(y_train.iloc[eval_idx], proba))
    return np.array(pr), np.array(roc)


# %% [markdown]
# ### 1. Baseline
#
# Logistic regression with all 34 features. Every feature set chosen later is compared against this reference.
#

# %%
baseline_pr, baseline_roc = cv_scores(config.FINAL_FEATURES, logistic())
print(f"PR-AUC : {baseline_pr.mean():.4f} ± {baseline_pr.std():.4f}")
print(f"ROC-AUC: {baseline_roc.mean():.4f} ± {baseline_roc.std():.4f}")
print(f"PR-AUC of a random model ≈ target rate = {y_train.mean():.4f}")

# %% [markdown]
# ### 2. Redundancy between features
#
# The data visualization notebook found no strong correlation among the 8 original numeric features (max Spearman ρ = 0.46). However, that
# check did not include the features created during preprocessing (`n_prior_visits`, `n_diabetes_medications`, `n_dosage_changes`), which
# are built from other columns and are therefore likely to be redundant with them.
#
# Here we compute the Spearman correlation between all numeric, ordinal and binary features on the training rows, and flag pairs with
# |ρ| ≥ 0.7.
#

# %%
NON_CATEGORICAL = config.SKEWED + config.NUMERIC + config.ORDINAL + config.BINARY

corr = X_train[NON_CATEGORICAL].corr(method="spearman")
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
high_pairs = upper[upper.abs() >= 0.7].sort_values(key=abs, ascending=False)

target_rho = X_train[NON_CATEGORICAL].corrwith(y_train, method="spearman").abs()

high_pairs.rename("rho").to_frame()

# %% [markdown]
# One relationship is stronger than its ρ suggests: `diabetesMed` (any diabetes medication prescribed) is a binary value, while
# `n_diabetes_medications` is a count, so ρ cannot reach 1 even if one is a function of the other. The cross table below checks it directly.
#

# %%
pd.crosstab(
    X_train["diabetesMed"],
    X_train["n_diabetes_medications"] > 0,
    colnames=["n_diabetes_medications > 0"],
)

# %% [markdown]
# `diabetesMed` is exactly `n_diabetes_medications > 0`: one of them is fully redundant.
#
# **Rule:** for each flagged pair, starting with the strongest, drop the feature with the **weaker association with the target**
# (|Spearman ρ| with `readmitted_30d`). A pair is skipped if one of its features was already dropped.
#

# %%
redundant = []
for a, b in high_pairs.index:
    if a in redundant or b in redundant:
        continue
    weaker = a if target_rho[a] < target_rho[b] else b
    redundant.append(weaker)
    print(
        f"{a} (|ρ| target = {target_rho[a]:.3f}) vs {b} (|ρ| target = {target_rho[b]:.3f}) -> drop {weaker}"
    )

# %% [markdown]
# The same check is done for the 20 **categorical features**. Spearman does not apply to unordered categories, so the association between
# each pair is measured with **Cramér's V** (0 = independent, 1 = one variable fully determines the other), using the same 0.7 threshold
# and the same rule (Cramér's V with the target as the measure of association).
#


# %%
def cramers_v(x, y):
    table = pd.crosstab(x, y)
    chi2, p, _, _ = chi2_contingency(table)
    return np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1))), p


cat_pairs = pd.Series(
    {
        (a, b): cramers_v(X_train[a], X_train[b])[0]
        for i, a in enumerate(config.CATEGORICAL)
        for b in config.CATEGORICAL[i + 1 :]
    }
).sort_values(ascending=False)

cat_pairs.head(10).rename("cramers_v").to_frame()

# %%
target_v = {f: cramers_v(X_train[f], y_train)[0] for f in config.CATEGORICAL}

for a, b in cat_pairs[cat_pairs >= 0.7].index:
    if a in redundant or b in redundant:
        continue
    weaker = a if target_v[a] < target_v[b] else b
    redundant.append(weaker)
    print(f"{a} vs {b} -> drop {weaker}")

print(f"Categorical pairs with V ≥ 0.7: {(cat_pairs >= 0.7).sum()} of {len(cat_pairs)}")

# %% [markdown]
# No pair of categorical features reaches the threshold. The strongest association is between `admission_type` and `admission_source`
# (V ≈ 0.52), which is expected: emergency admissions mostly come from the emergency room, and the `Unknown` values often coincide. It is a
# moderate association, not full redundancy, so both are kept at this stage.
#

# %%
after_redundancy = [f for f in config.FINAL_FEATURES if f not in redundant]
print(f"Dropped as redundant: {redundant}")
print(f"Features left: {len(after_redundancy)}")

# %% [markdown]
# ### 3. Univariate relevance
#
# Each remaining feature is tested on its own against the target:
#
# - **Numeric, ordinal and binary features:** Spearman correlation with the target.
# - **Categorical features:** chi-square test of independence, with **Cramér's V** as effect size. With ~60k rows almost any association
#   is statistically significant, so the effect size is what tells how strong it is.
#
# This step is used to **rank** features, and only removes features with **no detectable association** (p ≥ 0.05). A feature that is weak on its
# own can still be useful in combination with others, which is evaluated in section 4.
#
# Note: encounters of the same patient are not independent, so these p-values are somewhat optimistic. This makes the filter more lenient,
# not stricter.
#


# %%
rows = []
for feature in after_redundancy:
    if feature in config.CATEGORICAL:
        strength, p = cramers_v(X_train[feature], y_train)
        rows.append((feature, "Cramér's V", strength, p))
    else:
        rho, p = spearmanr(X_train[feature], y_train)
        rows.append((feature, "|Spearman ρ|", abs(rho), p))

univariate = (
    pd.DataFrame(rows, columns=["feature", "measure", "strength", "p_value"])
    .set_index("feature")
    .sort_values("strength", ascending=False)
)
univariate

# %%
no_association = univariate.index[univariate["p_value"] >= 0.05].tolist()
candidates = [f for f in after_redundancy if f not in no_association]

print("No detectable association (dropped):", no_association)
print(f"Candidates for section 4: {len(candidates)}")

# %% [markdown]
# ### 4. Multivariate selection
#
# Two different kinds of methods are used, so that the final choice does not depend on a single model:
#
# - **L1 logistic regression (embedded):** the L1 penalty sets the coefficients of weak features to exactly zero. A variable counts as selected
#   if at least one of its columns has a non-zero coefficient.
# - **Permutation importance (model-agnostic):** each variable is shuffled in the held-out fold and the drop in PR-AUC is measured. A large drop
#   means the model relies on that variable. It is computed for two models: logistic regression (linear) and gradient boosting
#   (non-linear, captures interactions).
#
# Both are computed in each of the 5 grouped folds, which also shows how **stable** each choice is.
#
# #### 4.1 L1 logistic regression
#
# First, the strength of the penalty (`C`) is chosen by cross-validation. Following the **one-standard-error rule**, we take the strongest
# penalty (smallest `C`, fewest features) whose PR-AUC is within one standard error of the best one.
#

# %%
C_GRID = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0]
selection_vars = candidates + ["random_noise"]

c_results = []
for C in C_GRID:
    pr, _ = cv_scores(selection_vars, logistic(C=C, l1_ratio=1))
    c_results.append((C, pr.mean(), pr.std() / np.sqrt(len(pr))))
c_results = pd.DataFrame(c_results, columns=["C", "pr_auc", "std_error"]).set_index("C")

best = c_results["pr_auc"].idxmax()
threshold = c_results.loc[best, "pr_auc"] - c_results.loc[best, "std_error"]
C_CHOSEN = c_results.index[c_results["pr_auc"] >= threshold].min()
print("Chosen C:", C_CHOSEN)
c_results

# %%
l1_counts = pd.Series(0, index=selection_vars)
for fit_idx, _ in FOLDS:
    model = make_model(selection_vars, logistic(C=C_CHOSEN, l1_ratio=1)).fit(
        X_train.iloc[fit_idx], y_train.iloc[fit_idx]
    )
    coefs = pd.Series(
        model.named_steps["model"].coef_[0], index=model.named_steps["keep"].columns_
    )
    nonzero = coefs[coefs != 0].index.map(source_variable).unique()
    l1_counts[nonzero] += 1

l1_counts.sort_values(ascending=False).rename("folds_selected").to_frame()

# %% [markdown]
# #### 4.2 Permutation importance
#


# %%
def permutation_by_fold(estimator):
    importances = []
    for fit_idx, eval_idx in FOLDS:
        model = make_model(selection_vars, estimator).fit(
            X_train.iloc[fit_idx], y_train.iloc[fit_idx]
        )
        X_eval = X_train.iloc[eval_idx]
        result = permutation_importance(
            model,
            X_eval,
            y_train.iloc[eval_idx],
            scoring="average_precision",
            n_repeats=5,
            random_state=config.SEED,
        )
        importances.append(pd.Series(result.importances_mean, index=X_eval.columns))
    return pd.concat(importances, axis=1)[lambda d: d.index.isin(selection_vars)]


perm_logistic = permutation_by_fold(logistic())
perm_boosting = permutation_by_fold(boosting())

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=False)
for ax, (name, perm) in zip(
    axes,
    [("Logistic regression", perm_logistic), ("Gradient boosting", perm_boosting)],
):
    order = perm.mean(axis=1).sort_values().index
    colors = ["#eb6834" if v == "random_noise" else "#2a78d6" for v in order]
    ax.barh(order, perm.loc[order].mean(axis=1), xerr=perm.loc[order].std(axis=1), color=colors)
    ax.axvline(perm.loc["random_noise"].mean(), color="#0b0b0b", linestyle="--", linewidth=1)
    ax.set_title(f"{name}: drop in PR-AUC when shuffled")
fig.suptitle("Permutation importance (mean ± std over 5 folds; orange = random noise)", x=0.01, ha="left", fontweight="bold")
plt.tight_layout()
plt.show()

# %% [markdown]
# A variable is considered important if its mean importance is **above the random-noise benchmark** and it is **positive in at least 4 of
# the 5 folds** (stable).
#


# %%
def beats_noise(perm):
    noise = max(perm.loc["random_noise"].mean(), 0)
    return (perm.mean(axis=1) > noise) & ((perm > 0).sum(axis=1) >= 4)


# %% [markdown]
# ### 5. Final selection and validation
#
# #### 5.1 Votes
#
# Each method gives one vote:
#
# 1. L1 logistic regression: selected in at least 4 of 5 folds
# 2. Permutation importance, logistic regression: beats noise and is stable
# 3. Permutation importance, gradient boosting: beats noise and is stable
#
# A variable is kept if it gets **at least 1 vote**. A stricter rule (at least 2 votes) is also computed for comparison, but it depends heavily
# on the L1 step, which with the one-standard-error rule keeps very few variables. Since the methods capture different things (linear vs
# non-linear effects), a variable that is consistently useful to one of them is kept. Section 5.2 checks whether both rules keep the performance.
#

# %%
votes = pd.DataFrame(
    {
        "l1_logistic": l1_counts >= 4,
        "perm_logistic": beats_noise(perm_logistic),
        "perm_boosting": beats_noise(perm_boosting),
    }
).drop(index="random_noise")
votes["votes"] = votes.sum(axis=1)
votes["kept"] = votes["votes"] >= 1

SELECTED = votes.index[votes["kept"]].tolist()
STRICT = votes.index[votes["votes"] >= 2].tolist()
print(f"Selected (≥1 vote): {len(SELECTED)} of {len(config.FINAL_FEATURES)} features")
print(f"Strict (≥2 votes) : {len(STRICT)} of {len(config.FINAL_FEATURES)} features")
votes.sort_values("votes", ascending=False)

# %% [markdown]
# #### 5.2 Does the selection keep the performance?
#
# The four feature sets are compared with both models:
#
# - in grouped cross-validation on the training rows;
# - on the **validation set**, which was not used in any selection step (models fitted on all training rows).
#
# If the selected set scores within the noise of the full set (differences smaller than the CV standard deviation), the smaller set is preferred.
#

# %%
feature_sets = {
    "all features": config.FINAL_FEATURES,
    "after redundancy": after_redundancy,
    "selected (≥1 vote)": SELECTED,
    "strict (≥2 votes)": STRICT,
}

rows = []
for model_name, estimator in [("logistic", logistic), ("boosting", boosting)]:
    for set_name, variables in feature_sets.items():
        pr, roc = cv_scores(variables, estimator())
        model = make_model(variables, estimator()).fit(X_train, y_train)
        proba = model.predict_proba(X_val)[:, 1]
        rows.append(
            {
                "model": model_name,
                "feature_set": set_name,
                "n_features": len(variables),
                "cv_pr_auc": pr.mean(),
                "cv_pr_auc_std": pr.std(),
                "val_pr_auc": average_precision_score(y_val, proba),
                "val_roc_auc": roc_auc_score(y_val, proba),
            }
        )

comparison = pd.DataFrame(rows).set_index(["model", "feature_set"])
comparison

# %% [markdown]
# #### 5.3 Choose the feature set
#
# Review the comparison above, then edit the assignment in the next cell to choose:
# `SELECTED` (default), `STRICT`, `after_redundancy`, or `config.FINAL_FEATURES`.
# Run the choice cell and then the export cell whenever you change your choice.
#

# %%
FINAL_SELECTION = SELECTED  # Change this to one of the options listed above.
print(f"Chosen feature set: {len(FINAL_SELECTION)} features")
print(FINAL_SELECTION)

# %% [markdown]
# #### 5.4 Export the chosen feature set
#
# Run this cell after choosing the feature set above. It replaces the existing
# `selected_features.csv` with the current choice.
#

# %%
config.GENERATED.mkdir(parents=True, exist_ok=True)
pd.Series(FINAL_SELECTION, name="feature").to_csv(
    config.GENERATED / "selected_features.csv", index=False
)
print("Saved to", config.GENERATED / "selected_features.csv")
print(FINAL_SELECTION)
