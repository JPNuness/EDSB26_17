# Director prediction integration handover

Updated 2026-11-29. This repository now has a temporary simulated binary model
for classroom demonstrations. Earlier handover notes were found in the sibling
`EDSB26_17_dashboard` checkout, not in this repository. This document records the
current contract; older follow-up/capacity designs remain deferred.

## Current boundary

`dashboard/predict_model.py` exposes two plain functions:

```python
features = model_inputs(encounter_rows)
flags = predict(features)  # pandas Series, same length/index/order as features
```

`model_inputs` copies the feature columns, excluding raw `readmitted`, processed
`readmitted_30d`, encounter/patient identifiers, `split`, `demo_*` display fields,
internal `_...` fields and columns starting `predict`, `actual_` or `outcome`.
Prior predictions are stored separately from feature rows. CSV cells remain
strings, preserving the loader's source conventions; cast processed numeric
features to numeric types inside the real-model adapter as required.

The preferred first integration input is the existing processed feature space:
`src/features.py` selects `FINAL_FEATURES`; `notebooks/preprocessing.py` fits its
preprocessor on training rows only, transforms train/validation/test and exports
named, ordered numeric/one-hot features. `test_sample.csv` adds identifiers and
`demo_*` metadata to those transformed features. Removing targets and metadata
produces the same ordered feature columns as `validation.csv` (checked by tests).
Do not transform this processed matrix a second time or refit preprocessing.

Raw 50-column CSV uploads still work with the random stub. They are not already
in the processed model feature space. The colleague must provide a fitted raw-input
pipeline/adapter or explicitly reject raw inputs without changing the session.
Mixed raw/processed batches may contain missing feature values after concatenation;
their real-model handling must also be explicitly validated or rejected.

## Clinician input boundary

The Clinician Dashboard is now implemented and the worklist tab is removed.
Registration uses the same predictor, row-alignment checks and shared session
append path as batch simulation. No change was made to the random prediction rule.

Clinician values first reconstruct a raw-format record. `clean_data`, `add_features`
and `make_features` apply the existing fixed mappings and feature calculations.
The legacy cleaning helper requires an outcome to generate its training target;
the registration adapter supplies an empty placeholder only inside that helper
and immediately discards its generated target. No target or outcome enters the
prediction frame or is stored as a known negative for the new encounter.

There is no saved fitted scaler/encoder artifact in this repository. Clinician
rows therefore use the **named, unscaled FINAL_FEATURES** boundary, marked as
`kind="prepared"`, rather than pretending to be an already-scaled one-hot matrix.
Input cells are stored as strings like CSV imports. The random predictor accepts
this frame unchanged. The real-model adapter must apply the original fitted
preprocessor/feature selection to prepared rows and skip that transformation for
the already-transformed processed CSVs. Validate or reject mixed inputs explicitly.
Do not fit/reconstruct learned transforms at app startup or during submission.

Reviewed source fields are kept as `demo_input__*` metadata and readable chart
fields as `demo_*`; both prefixes are excluded by `model_inputs`. IDs are generated,
`diabetesMed` and aggregate/ordinal/grouped features are derived, and constant
source medications are assigned their known Not prescribed values. The source
treatment-change field is retained separately from dosage-change counts.

Draft state is independent of population state. Auto-fill and Review do not predict
or append. A successful submission marks the draft submitted and disables the
button; duplicate encounter IDs are also rejected by the shared append helper.
Failures leave the old population, predictions and editable draft intact. Clear
Form starts a new draft without clearing the population. Each form represents a
new simulated patient, not a link to an existing real patient record.

## Output contract

- Return a `pandas.Series` of boolean or binary 0/1 flags, with exactly the input
  index, one result per encounter, and no missing values. Do not sort, drop or
  silently reject individual rows. Invalid output leaves the entire prior state.
- Positive means an early recorded return **strictly less than 30 days** after
  discharge. The existing processed target maps raw `<30` to 1 and `>30`/`NO`
  to 0. Exact day 30 is outside the early boundary; the raw `>30` label is not
  renamed or expanded by this UI. No later-return estimator is delivered here.
- A negative prediction means **Not flagged for early readmission**. It is not
  an observed outcome, a later-return estimate or proof of no future return.
- Unknown actual outcomes and missing predictions remain separate from negative
  flags. Actual outcomes are only displayed when the presenter enables them.

The stub uses one random draw per row and returns `draw < 0.2`. `rng` is an optional
test-only injection. The number 0.2 is a simulation rule requested for the demo,
not a clinical score cutoff or policy for a future trained model. Its outputs
have no clinical, probability, calibration or forecast interpretation.

## Replacing the stub

1. Agree whether the delivered artifact expects the named processed matrix or
   raw inputs. Supply the exact feature names/order, dtypes, preprocessing and
   feature-selection ownership, unknown/missing-value rules and invalid-row behavior.
2. Replace `predict(features)` in `dashboard/predict_model.py` with inference
   using the fitted artifact. Preserve the function's one-row/one-flag index
   contract; keep the function independent of Gradio. Do not train/refit in the app.
3. Map the confirmed positive class to the binary output. If the artifact only
   returns scores, obtain the model owner's supported decision rule; do not reuse
   the random demo's 0.2 value. Supply model/policy versions and intended uses.
4. Supply artifact provenance/checksums, Python/package versions, load instructions
   and representative input/output fixtures, including missing/unseen categories,
   shuffled rows and failure cases. Validate fresh-process loading and alignment
   in the existing environment before changing the model label in the UI.
5. Replace the explicit simulated labels only after genuine integration and
   checks. Existing session predictions must be cleared/reloaded when switching
   models; stored flags are intentionally not regenerated by ordinary UI actions.

## Reusable session workflow

`prediction_workflow.predict_unassessed` calls the predictor only for encounters
with missing predictions. `add_incoming` removes outcomes, validates encounter
identity, predicts only new rows and appends them without changing existing rows.
Both clinical registration and `generate_batch` use this shared function. These
operations return new `HistoryDataset` objects and preserve the prior object on
failure. `toggle_actual` changes visibility independently.

The current simulation source is explicitly `data/processed/test_sample.csv`.
Each generated encounter represents a distinct simulated patient. Sampling with
replacement preserves features and readable demographics, not real identity,
arrival timing or epidemiological validity. Data and predictions are session-only.

## Continued limitations

No source datasets or preprocessing were changed. Patient-grouped training splits
and training-only fitted transformations remain the modeling colleague's work.
No model was trained, evaluated or connected in this revision.

The demo's assumed previous-30-day cohort and next-30-day display windows remain
labels only. No event timestamps, calibrated expected returns or resource forecasts
are derived from binary flags or observed labels. A calendar forecast requires a
separate supported timing/cohort contract. Follow-up effectiveness is not established
by observed readmissions; questionnaires, retries, closure and weighted capacity
remain deferred. The Clinician Dashboard registers academic demo encounters; the
Operational Worklist is removed. No clinical recommendation is made.
