# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # Diabetes - Hospital Readmission
#
# ## Model Development
#
# Predict hospital readmission within 30 days
# using the 20 selected features.


# %% [markdown]
# ## 0. Setup


# %%
# Set to True only when the final model and threshold are fixed.
# Leave False during development, including when using Run All.
ALLOW_FINAL_TEST = False

if ALLOW_FINAL_TEST is True:
    print("Final test evaluation: ENABLED (ALLOW_FINAL_TEST=True).")
else:
    print(
        "Final test evaluation: DISABLED. "
        "Run All will skip section 12; set ALLOW_FINAL_TEST=True to permit it."
    )


# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display

# Find the project root whether Jupyter starts in the project,
# the notebooks folder, or the workspace folder above it.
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
    raise FileNotFoundError("Could not find the Modelling-EDSB project root.")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.dataset import read_raw_data, clean_data, add_features, assign_split
from src.features import build_preprocessor

# Load selected features
SELECTED_FEATURES_FILE = config.GENERATED / "selected_features.csv"
if not SELECTED_FEATURES_FILE.is_file():
    raise FileNotFoundError(
        f"{SELECTED_FEATURES_FILE} is missing. Run notebooks/feature_selection.py first."
    )

SELECTED_FEATURES = pd.read_csv(SELECTED_FEATURES_FILE)["feature"].tolist()

print(f"Number of selected features: {len(SELECTED_FEATURES)}")
print(SELECTED_FEATURES)
# %% [markdown]
# ## 1. Load Data
#
# Reuse the original preprocessing and data splits.


# %%

# Load and preprocess data
df = add_features(clean_data(read_raw_data()))

# Assign original train/validation/test splits
df["split"] = assign_split(df)

# Separate development datasets; prepare the test set only in section 12.
train = df[df["split"] == "train"].reset_index(drop=True)
validation = df[df["split"] == "validation"].reset_index(drop=True)

# Select the 20 features
X_train = train[SELECTED_FEATURES]
y_train = train[config.TARGET]

X_val = validation[SELECTED_FEATURES]
y_val = validation[config.TARGET]

# Patient identifiers for grouped cross-validation
groups = train["patient_nbr"]

# Check dataset dimensions
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Final test set: held out from model development.")
print("Train target rate:", round(y_train.mean(), 4))
# %% [markdown]
# ## 2. Logistic Regression
#
# Build a preprocessing pipeline using only the
# 20 selected features.


# %%
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Get the original preprocessing pipeline
preprocessor = build_preprocessor()

# Select only the transformations for the 20 features
selected_transformers = []

for name, transformer, columns in preprocessor.transformers:
    selected_columns = [c for c in columns if c in SELECTED_FEATURES]

    if selected_columns:
        selected_transformers.append(
            (name, transformer, selected_columns)
        )

# Build preprocessing pipeline
selected_preprocessor = ColumnTransformer(
    transformers=selected_transformers,
    verbose_feature_names_out=False
).set_output(transform="pandas")

# Build Logistic Regression model
logistic_model = Pipeline([
    ("preprocessing", selected_preprocessor),
    ("model", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=config.SEED
    ))
])

print("Logistic Regression pipeline created successfully.")
# %% [markdown]
# ## 2.1 Logistic Regression - Initial Evaluation
#
# Train the model and evaluate its predictive performance
# on the validation dataset.


# %%
from sklearn.metrics import average_precision_score, roc_auc_score

# Train the Logistic Regression model
logistic_model.fit(X_train, y_train)

# Predict readmission probabilities on validation data
y_val_proba = logistic_model.predict_proba(X_val)[:, 1]

# Calculate evaluation metrics
pr_auc = average_precision_score(y_val, y_val_proba)
roc_auc = roc_auc_score(y_val, y_val_proba)

print(f"Validation PR-AUC: {pr_auc:.4f}")
print(f"Validation ROC-AUC: {roc_auc:.4f}")
# %% [markdown]
# ## 3. Gradient Boosting - Initial Evaluation
#
# Train a Gradient Boosting model using the 20 selected features.
# Evaluate its performance on the validation dataset.


# %%

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.base import clone

# Create Gradient Boosting pipeline
boosting_model = Pipeline([
    ("preprocessing", clone(selected_preprocessor)),
    ("model", HistGradientBoostingClassifier(
        class_weight="balanced",
        random_state=config.SEED
    ))
])

# Train the model
boosting_model.fit(X_train, y_train)

# Predict readmission probabilities on validation data
y_val_proba_boosting = boosting_model.predict_proba(X_val)[:, 1]

# Calculate evaluation metrics
boosting_pr_auc = average_precision_score(y_val, y_val_proba_boosting)
boosting_roc_auc = roc_auc_score(y_val, y_val_proba_boosting)

print(f"Gradient Boosting Validation PR-AUC: {boosting_pr_auc:.4f}")
print(f"Gradient Boosting Validation ROC-AUC: {boosting_roc_auc:.4f}")
# %% [markdown]
# ## 4. Cross-Validation
#
# Evaluate Logistic Regression and Gradient Boosting
# using 5-fold stratified grouped cross-validation.
#
# Patient groups are kept separate between training
# and validation folds to prevent data leakage.


# %%
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.base import clone

# Define grouped cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=config.SEED
)

# Models to compare
models = {
    "Logistic Regression": logistic_model,
    "Gradient Boosting": boosting_model
}

# Store cross-validation results
cv_results = []

for model_name, model in models.items():

    pr_scores = []
    roc_scores = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train, groups),
        start=1
    ):

        # Create an independent copy of the model
        fold_model = clone(model)

        # Train only on the training portion of this fold
        fold_model.fit(
            X_train.iloc[train_idx],
            y_train.iloc[train_idx]
        )

        # Predict probabilities on the held-out fold
        probabilities = fold_model.predict_proba(
            X_train.iloc[val_idx]
        )[:, 1]

        # Calculate evaluation metrics
        pr = average_precision_score(
            y_train.iloc[val_idx],
            probabilities
        )

        roc = roc_auc_score(
            y_train.iloc[val_idx],
            probabilities
        )

        pr_scores.append(pr)
        roc_scores.append(roc)

        print(
            f"{model_name} | Fold {fold} | "
            f"PR-AUC: {pr:.4f} | ROC-AUC: {roc:.4f}"
        )

    # Store mean and standard deviation
    cv_results.append({
        "Model": model_name,
        "CV PR-AUC Mean": np.mean(pr_scores),
        "CV PR-AUC Std": np.std(pr_scores),
        "CV ROC-AUC Mean": np.mean(roc_scores),
        "CV ROC-AUC Std": np.std(roc_scores)
    })

# Create comparison table
cv_comparison = pd.DataFrame(cv_results)

print("\nCross-Validation Results:")
display(cv_comparison)
# %% [markdown]
# ## 5. Gradient Boosting - Hyperparameter Tuning
#
# Optimize Gradient Boosting hyperparameters using
# RandomizedSearchCV with grouped cross-validation.
#
# The primary optimization metric is PR-AUC.
# The validation and test sets are not used.


# %%
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

# Define hyperparameter search space
param_distributions = {
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__max_iter": [100, 200, 300],
    "model__max_leaf_nodes": [15, 31, 63],
    "model__min_samples_leaf": [20, 50, 100],
    "model__l2_regularization": [0.0, 0.1, 1.0]
}

# Grouped cross-validation
tuning_cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=config.SEED
)

# Randomized hyperparameter search
random_search = RandomizedSearchCV(
    estimator=boosting_model,
    param_distributions=param_distributions,
    n_iter=15,
    scoring="average_precision",
    cv=tuning_cv,
    random_state=config.SEED,
    n_jobs=1,
    verbose=2,
    refit=True
)

# Fit using training data only
random_search.fit(
    X_train,
    y_train,
    groups=groups
)

# Display best results
print("\nBest CV PR-AUC:")
print(round(random_search.best_score_, 4))

print("\nBest Hyperparameters:")
for parameter, value in random_search.best_params_.items():
    print(f"{parameter}: {value}")
    # %% [markdown]
# ## 5.1 Tuned Gradient Boosting - Validation
#
# Evaluate the tuned model on the original validation set.
# Compare its performance with the initial Gradient Boosting model.


# %%

# Retrieve the best model from RandomizedSearchCV
tuned_boosting_model = random_search.best_estimator_

# Predict probabilities on validation data
y_val_proba_tuned = tuned_boosting_model.predict_proba(X_val)[:, 1]

# Calculate evaluation metrics
tuned_pr_auc = average_precision_score(y_val, y_val_proba_tuned)
tuned_roc_auc = roc_auc_score(y_val, y_val_proba_tuned)

# Compare initial and tuned models
comparison_tuning = pd.DataFrame({
    "Model": [
        "Gradient Boosting - Initial",
        "Gradient Boosting - Tuned"
    ],
    "Validation PR-AUC": [
        boosting_pr_auc,
        tuned_pr_auc
    ],
    "Validation ROC-AUC": [
        boosting_roc_auc,
        tuned_roc_auc
    ]
})

print(comparison_tuning.to_string(index=False))
# %% [markdown]
# ## 6. Random Forest - Initial Evaluation
#
# Train a Random Forest classifier using the 20 selected features.
# Evaluate its performance on the validation dataset.


# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone

# Create Random Forest pipeline
rf_model = Pipeline([
    ("preprocessing", clone(selected_preprocessor)),
    ("model", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=config.SEED,
        n_jobs=-1
    ))
])

# Train the model
rf_model.fit(X_train, y_train)

# Predict probabilities on validation data
y_val_proba_rf = rf_model.predict_proba(X_val)[:, 1]

# Calculate evaluation metrics
rf_pr_auc = average_precision_score(y_val, y_val_proba_rf)
rf_roc_auc = roc_auc_score(y_val, y_val_proba_rf)

print(f"Random Forest Validation PR-AUC: {rf_pr_auc:.4f}")
print(f"Random Forest Validation ROC-AUC: {rf_roc_auc:.4f}")
# %% [markdown]
# ## 6.1 Random Forest - Cross-Validation
#
# Evaluate Random Forest using the same grouped
# 5-fold cross-validation as the previous models.


# %%
rf_pr_scores = []
rf_roc_scores = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_train, y_train, groups),
    start=1
):

    # Create an independent model for each fold
    fold_model = clone(rf_model)

    # Train on the training portion of the fold
    fold_model.fit(
        X_train.iloc[train_idx],
        y_train.iloc[train_idx]
    )

    # Predict probabilities on the held-out fold
    probabilities = fold_model.predict_proba(
        X_train.iloc[val_idx]
    )[:, 1]

    # Calculate evaluation metrics
    pr = average_precision_score(
        y_train.iloc[val_idx],
        probabilities
    )

    roc = roc_auc_score(
        y_train.iloc[val_idx],
        probabilities
    )

    rf_pr_scores.append(pr)
    rf_roc_scores.append(roc)

    print(
        f"Random Forest | Fold {fold} | "
        f"PR-AUC: {pr:.4f} | ROC-AUC: {roc:.4f}"
    )

print("\nRandom Forest CV Results:")
print(f"Mean PR-AUC: {np.mean(rf_pr_scores):.4f}")
print(f"Std PR-AUC: {np.std(rf_pr_scores):.4f}")
print(f"Mean ROC-AUC: {np.mean(rf_roc_scores):.4f}")
print(f"Std ROC-AUC: {np.std(rf_roc_scores):.4f}")
# %% [markdown]
# ## 7. Logistic Regression - Hyperparameter Tuning
#
# Optimize Logistic Regression hyperparameters using
# grouped cross-validation.
#
# Primary metric: PR-AUC.
# Validation and test sets are not used.


# %%
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

# Define hyperparameter search space
logistic_param_grid = {
    "model__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
    "model__class_weight": [None, "balanced"]
}

# Define grouped cross-validation
logistic_tuning_cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=config.SEED
)

# Configure grid search
logistic_grid_search = GridSearchCV(
    estimator=clone(logistic_model),
    param_grid=logistic_param_grid,
    scoring="average_precision",
    cv=logistic_tuning_cv,
    n_jobs=1,
    verbose=2,
    refit=True
)

# Perform hyperparameter tuning
logistic_grid_search.fit(
    X_train,
    y_train,
    groups=groups
)

# Display results
print("\nBest CV PR-AUC:")
print(round(logistic_grid_search.best_score_, 4))

print("\nBest Hyperparameters:")
for parameter, value in logistic_grid_search.best_params_.items():
    print(f"{parameter}: {value}")
    # %% [markdown]
# ## 7.1 Tuned Logistic Regression - Validation
#
# Evaluate the tuned Logistic Regression on the validation set.
# Compare it with the initial configuration.


# %%

# Retrieve the best model
tuned_logistic_model = logistic_grid_search.best_estimator_

# Predict probabilities on validation data
y_val_proba_logistic_tuned = tuned_logistic_model.predict_proba(X_val)[:, 1]

# Calculate evaluation metrics
tuned_logistic_pr_auc = average_precision_score(
    y_val, y_val_proba_logistic_tuned
)

tuned_logistic_roc_auc = roc_auc_score(
    y_val, y_val_proba_logistic_tuned
)

# Compare initial and tuned configurations
logistic_comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression - Initial",
        "Logistic Regression - Tuned"
    ],
    "Validation PR-AUC": [
        pr_auc,
        tuned_logistic_pr_auc
    ],
    "Validation ROC-AUC": [
        roc_auc,
        tuned_logistic_roc_auc
    ]
})

print(logistic_comparison.to_string(index=False))
# %% [markdown]
# ## 8. Random Forest - Hyperparameter Tuning
#
# Optimize Random Forest hyperparameters using
# stratified grouped cross-validation.
#
# Primary metric: PR-AUC.
# Validation and test sets are excluded.


# %%
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.base import clone

# Define hyperparameter search space
rf_param_distributions = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [None, 10, 20, 30],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 5, 10],
    "model__max_features": ["sqrt", 0.5, 1.0],
    "model__class_weight": [None, "balanced"]
}

# Define grouped cross-validation
rf_tuning_cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=config.SEED
)

# Configure randomized search
rf_random_search = RandomizedSearchCV(
    estimator=clone(rf_model),
    param_distributions=rf_param_distributions,
    n_iter=15,
    scoring="average_precision",
    cv=rf_tuning_cv,
    random_state=config.SEED,
    n_jobs=1,
    verbose=2,
    refit=True
)

# Perform hyperparameter tuning
rf_random_search.fit(
    X_train,
    y_train,
    groups=groups
)

# Display best results
print("\nBest CV PR-AUC:")
print(round(rf_random_search.best_score_, 4))

print("\nBest Hyperparameters:")
for parameter, value in rf_random_search.best_params_.items():
    print(f"{parameter}: {value}")
    # %% [markdown]
# ## 8.1 Tuned Random Forest - Validation
#
# Evaluate the tuned Random Forest on the validation set.
# Compare its performance with the initial configuration.


# %%

# Retrieve the best model
tuned_rf_model = rf_random_search.best_estimator_

# Predict probabilities on validation data
y_val_proba_rf_tuned = tuned_rf_model.predict_proba(X_val)[:, 1]

# Calculate evaluation metrics
tuned_rf_pr_auc = average_precision_score(
    y_val, y_val_proba_rf_tuned
)

tuned_rf_roc_auc = roc_auc_score(
    y_val, y_val_proba_rf_tuned
)

# Compare initial and tuned configurations
rf_comparison = pd.DataFrame({
    "Model": [
        "Random Forest - Initial",
        "Random Forest - Tuned"
    ],
    "Validation PR-AUC": [
        rf_pr_auc,
        tuned_rf_pr_auc
    ],
    "Validation ROC-AUC": [
        rf_roc_auc,
        tuned_rf_roc_auc
    ]
})

print(rf_comparison.to_string(index=False))
# %% [markdown]
# ## 9. Final Model Comparison
#
# Compare the selected model configurations using
# the same 5-fold grouped cross-validation.
#
# Primary metric: PR-AUC.
# Secondary metric: ROC-AUC.
#
# The test set remains untouched.


# %%
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score

# Define the same 5-fold cross-validation
final_cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=config.SEED
)

# Model configurations to compare
final_models = {
    "Logistic Regression - Tuned": logistic_grid_search.best_estimator_,
    "Random Forest - Tuned": rf_random_search.best_estimator_,
    "Gradient Boosting - Initial": boosting_model,
    "Gradient Boosting - Tuned": random_search.best_estimator_
}

# Store results
final_results = []

# Use exactly the same folds for all models
folds = list(final_cv.split(X_train, y_train, groups))

for model_name, model in final_models.items():

    pr_scores = []
    roc_scores = []

    for fold, (train_idx, val_idx) in enumerate(folds, start=1):

        # Create a fresh model for each fold
        fold_model = clone(model)

        # Fit only on the training portion of the fold
        fold_model.fit(
            X_train.iloc[train_idx],
            y_train.iloc[train_idx]
        )

        # Predict probabilities on the held-out fold
        probabilities = fold_model.predict_proba(
            X_train.iloc[val_idx]
        )[:, 1]

        # Calculate evaluation metrics
        pr = average_precision_score(
            y_train.iloc[val_idx],
            probabilities
        )

        roc = roc_auc_score(
            y_train.iloc[val_idx],
            probabilities
        )

        pr_scores.append(pr)
        roc_scores.append(roc)

        print(
            f"{model_name} | Fold {fold} | "
            f"PR-AUC: {pr:.4f} | ROC-AUC: {roc:.4f}"
        )

    # Store model-level results
    final_results.append({
        "Model": model_name,
        "CV PR-AUC Mean": np.mean(pr_scores),
        "CV PR-AUC Std": np.std(pr_scores),
        "CV ROC-AUC Mean": np.mean(roc_scores),
        "CV ROC-AUC Std": np.std(roc_scores)
    })

# Create final comparison table
final_comparison = pd.DataFrame(final_results)

# Sort by primary metric
final_comparison = final_comparison.sort_values(
    "CV PR-AUC Mean",
    ascending=False
)

print("\nFinal Model Comparison:")
print(final_comparison.to_string(index=False))
# %% [markdown]
# ## 10. Classification Threshold Analysis
#
# Evaluate the tuned Random Forest at different
# classification thresholds using validation data.
#
# Metrics:
# - Precision
# - Recall
# - F1-score
# - Number of predicted positive cases
#
# The test set remains untouched.


# %%
from sklearn.metrics import precision_score, recall_score, f1_score

# Retrieve the tuned Random Forest model
final_rf_model = rf_random_search.best_estimator_

# Predict probabilities on validation data
val_probabilities = final_rf_model.predict_proba(X_val)[:, 1]

# Define thresholds to evaluate
thresholds = np.arange(0.05, 0.55, 0.05)

# Store results
threshold_results = []

for threshold in thresholds:

    # Convert probabilities into binary predictions
    predictions = (val_probabilities >= threshold).astype(int)

    # Calculate classification metrics
    precision = precision_score(y_val, predictions, zero_division=0)
    recall = recall_score(y_val, predictions, zero_division=0)
    f1 = f1_score(y_val, predictions, zero_division=0)

    # Count predicted positive cases
    predicted_positive = predictions.sum()

    threshold_results.append({
        "Threshold": round(threshold, 2),
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "Predicted Positives": predicted_positive
    })

# Create results table
threshold_comparison = pd.DataFrame(threshold_results)

print("\nThreshold Comparison:")
print(threshold_comparison.to_string(index=False))
# %% [markdown]
# ## 11. Probability Calibration Analysis
#
# Assess whether the predicted readmission probabilities
# correspond to observed readmission frequencies.
#
# The analysis uses the validation dataset.
# No model recalibration is performed.


# %%
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

# Use the tuned Random Forest
calibration_model = rf_random_search.best_estimator_

# Predict probabilities on validation data
calibration_probabilities = calibration_model.predict_proba(X_val)[:, 1]

# Calculate Brier Score
brier_score = brier_score_loss(
    y_val,
    calibration_probabilities
)

print(f"Validation Brier Score: {brier_score:.4f}")

# Calculate calibration curve
fraction_of_positives, mean_predicted_value = calibration_curve(
    y_val,
    calibration_probabilities,
    n_bins=10,
    strategy="quantile"
)

# Plot calibration curve
plt.figure(figsize=(7, 6))

plt.plot(
    mean_predicted_value,
    fraction_of_positives,
    marker="o",
    label="Random Forest"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Perfect calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Observed Readmission Frequency")
plt.title("Random Forest - Calibration Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
# %% [markdown]
# ## 12. Final Model Evaluation - Test Set
#
# Evaluate the selected Random Forest on the untouched test set.
# This section runs only when ALLOW_FINAL_TEST is True in Setup.
#
# Model: Tuned Random Forest
# Classification threshold: 0.15
#
# Metrics:
# - PR-AUC
# - ROC-AUC
# - Precision
# - Recall
# - F1-score
# - Brier Score
# - Confusion Matrix


# %%
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    confusion_matrix
)

if ALLOW_FINAL_TEST is True:
    print("\nSection 12: final test evaluation explicitly permitted.")

    # Retrieve the selected model
    final_model = rf_random_search.best_estimator_

    # Prepare test data using the same selected features
    test = df[df["split"] == "test"].reset_index(drop=True)
    X_test = test[SELECTED_FEATURES]
    y_test = test[config.TARGET]

    # Predict probabilities on the test set
    test_probabilities = final_model.predict_proba(X_test)[:, 1]

    # Apply the previously selected threshold
    FINAL_THRESHOLD = 0.15
    test_predictions = (test_probabilities >= FINAL_THRESHOLD).astype(int)

    # Calculate threshold-independent metrics
    test_pr_auc = average_precision_score(y_test, test_probabilities)
    test_roc_auc = roc_auc_score(y_test, test_probabilities)
    test_brier = brier_score_loss(y_test, test_probabilities)

    # Calculate threshold-dependent metrics
    test_precision = precision_score(y_test, test_predictions, zero_division=0)
    test_recall = recall_score(y_test, test_predictions, zero_division=0)
    test_f1 = f1_score(y_test, test_predictions, zero_division=0)

    # Confusion matrix
    cm = confusion_matrix(y_test, test_predictions, labels=[0, 1])

    # Display final results
    print("FINAL TEST SET RESULTS")
    print("----------------------")
    print(f"Test observations: {len(y_test)}")
    print(f"Test target rate: {y_test.mean():.4f}")
    print(f"PR-AUC: {test_pr_auc:.4f}")
    print(f"ROC-AUC: {test_roc_auc:.4f}")
    print(f"Brier Score: {test_brier:.4f}")

    print(f"\nClassification threshold: {FINAL_THRESHOLD}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall: {test_recall:.4f}")
    print(f"F1-score: {test_f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)
else:
    print(
        "\nSection 12 SKIPPED: final test evaluation is disabled. "
        "No test predictions or metrics were calculated. "
        "Set ALLOW_FINAL_TEST=True in Setup and rerun to permit evaluation."
    )
# %% [markdown]
# ## 13. Conclusions
#
# ### Model Selection
#
# Three supervised learning algorithms were evaluated:
# Logistic Regression, Random Forest, and Gradient Boosting.
# Model comparison was performed using stratified 5-fold
# cross-validation grouped by patient, with PR-AUC as the
# primary evaluation metric.
#
# Hyperparameter tuning was subsequently performed using
# grouped 3-fold cross-validation.
#
# The tuned Random Forest was selected as the final model,
# achieving the highest mean PR-AUC (0.2139) and ROC-AUC
# (0.6664) in the final 5-fold comparison.
# However, its advantage over Gradient Boosting was small.
#
# ### Final Test Performance
#
# These are recorded results from a previous run, not the current run.
#
# The selected Random Forest was evaluated on the
# previously unseen test set (19,870 encounters).
#
# - PR-AUC: 0.2246
# - ROC-AUC: 0.6744
# - Precision: 0.2222
# - Recall: 0.4494
# - F1-score: 0.2974
# - Brier Score: 0.0961
#
# Classification metrics were calculated using a threshold
# of 0.15, selected from the validation analysis.
#
# At this threshold, the model correctly identified
# 1,017 of the 2,263 actual readmissions, while generating
# 3,560 false positives and missing 1,246 readmissions.
#
# ### Calibration
#
# The calibration curve indicated a reasonable agreement
# between predicted probabilities and observed readmission
# frequencies across the evaluated probability ranges.
#
# The Random Forest achieved a validation Brier Score
# of 0.0965, compared with 0.1009 for the baseline
# constant-probability model.
#
# ### Limitations
#
# Although the selected model outperformed the
# non-informative baseline, its predictive performance
# remains moderate.
#
# At the selected threshold, approximately 55% of actual
# readmissions were not identified, while most positive
# predictions corresponded to patients who were not
# readmitted.
#
# Furthermore, the threshold was selected based on
# validation performance and does not necessarily
# represent the optimal operational decision rule.
#
# ### Final Conclusion
#
# The tuned Random Forest demonstrated moderate predictive
# ability and reasonable probability calibration.
#
# The model may support hospital discharge planning by
# identifying patients with elevated readmission risk
# who could benefit from additional follow-up.
#
# However, its predictions should be considered a
# decision-support tool rather than a definitive
# determination of whether a patient will be readmitted.
