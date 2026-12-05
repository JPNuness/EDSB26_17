# Director and Clinician academic demonstration

Updated 2026-12-05. Gradio, pandas and Plotly remain in use. Both dashboards share
one browser session's encounter population, probabilities and outcome visibility.
The saved `HGB_sigmoid` model replaces the temporary random predictor. No model
was retrained and no test-set evaluation was performed for this integration.

## Launch and compatible runtime

Use an existing environment containing **both** the model and UI dependencies.
Loading requires the exact recorded versions: Python 3.13.9, scikit-learn 1.9.1,
pandas 2.3.3 and NumPy 2.3.5. UI versions are Gradio 5.50.0 and Plotly 6.5.0.
`requirements-gradio.txt` is a UI-only dependency list; it does not provide
scikit-learn and is insufficient by itself for model inference. No new environment
was created and no packages were installed for this revision.

From the project root in PowerShell, with your compatible virtual environment
already active:

```powershell
python .\dashboard\app.py
```

Open the printed local address, normally http://127.0.0.1:7860. Stop with Ctrl+C.
Use `--port 7862` if another application owns the default port. The app starts
empty and never silently substitutes a missing source dataset or model.

## Model, integrity and input formats

The fixed trusted bundle is
`reports/generated/prediction_models/readmission_model.joblib`. Its
`model_metadata.json`, `director_policy.json` and `clinician_policy.json` live
beside it. `dashboard/model_manifest.json` records SHA-256 integrity information;
loading also validates the recorded input fingerprint and package compatibility.
Uploads cannot select a model path or supply a serialized model. Do not edit the
manifest merely to bypass a failed check; investigate and follow the replacement
procedure in [MODEL_HANDOVER.md](../MODEL_HANDOVER.md).

The supported prediction boundaries are:

| Input | Handling |
| --- | --- |
| Clinician prepared named features | All 20 selected named features required; wider form feature rows accepted. Existing fixed preparation is followed by the saved fitted preprocessor exactly once |
| Processed one-hot demo schema | All 115 selected fitted output columns required; wider project exports accepted. Select and order by saved fitted output names, without a second transformation or guessed category mapping |
| Raw source CSV | Existing fixed cleaning and feature rules, followed by the saved fitted preprocessor exactly once |

The handover defines the exact feature lists, accepted processed columns and
validation rules. Unsupported schemas, invalid numeric values, missing required
features, invalid categories or excluded encounters reject the prediction with a
useful error. The app never drops or reorders invalid rows to produce a partial
success. Valid probabilities are finite values in `[0, 1]`, with the original
index, order and row count. Probabilities and Clinician binary labels are stored
separately. Target, identity, display metadata and previous-output fields never
enter model features.

Named categorical values must be present. Explicit fitted Unknown/Missing levels
are preserved; unseen strings use the saved infrequent bucket only where one
exists. Unseen glucose, A1C or insulin categories have no such bucket and reject
the operation. Numeric values must be finite; named counts are nonnegative whole
numbers, age ordinal is `0..9`, and binary values are `0/1`. Processed categorical
blocks must contain exactly one active `1`. The manifest lists the ordered 20
named inputs and 115 transformed features.

No model, preprocessor, calibrator, threshold or population rate is fitted or
updated in the app. A failed operation preserves the previous valid session and
charts. Source CSVs are read only; uploaded data, predictions and outcomes are
never written back to them.

## Director presentation

1. Expand **Load CSV / scenario date** and click **Load test_sample.csv**, or
   upload a supported raw/processed CSV. A valid import replaces the session
   population and resets probabilities and actual-outcome visibility.
2. Inspect the blue population bars. Importing does not automatically predict;
   historical target labels are retained privately in session state.
3. Click **Predict Readmission in Less Than 30 Days**. The saved model calculates
   probabilities for unassessed encounters. Repeating the click preserves existing
   probabilities and processes only encounters still awaiting prediction.
4. Change the demographic dropdown. Saved probabilities remain unchanged.
5. Optionally click **Actual Readmissions** to reveal known historical early
   outcomes in yellow; click again to hide them.

For the `N` encounters with probabilities, expected <30-day readmissions are
`sum(probabilities)` and the expected percentage is `100 * mean(probabilities)`.
The UI reports the loaded cohort size and prediction coverage. If some encounters
are still unassessed, estimates explicitly cover assessed encounters only. Expected
counts may be fractional. Neither the Clinician threshold nor the saved cohort
capacity policy is used in this calculation.

Blue counts the population, red sums probabilities, and yellow counts known
observed early outcomes. These measures must not be added. Actual outcomes do not
produce predictions. `TP + FP` counts predicted positives; `TP + FN` counts actual
positives. An aggregate expectation cannot be forced to match an unknown actual
count. Demographic categories come from the full population; medication groups
overlap and an encounter contributes to both laboratory groupings. `(n = ...)`
refers to blue population counts.

The separate population chart distinguishes encounters from distinct patient IDs.
If any patient ID is missing, a complete distinct-patient total is unavailable.
Unknown outcomes are never treated as negative. Outcome notes report known and
unknown counts only after reveal; all-unknown batches have no yellow series.

## Synthetic combinations with deterministic inference

1. Click **Clear Dashboard** to clear population, probabilities, outcome
   visibility, charts, upload selection and status text. Display preferences,
   batch size and the scenario date remain selected.
2. Expand **Simulate Incoming Patients** and click **Generate New Patient Batch**.
   Each editable form field is independently drawn from the full eligible raw
   source column, including repeated values. This retains each field's observed
   marginal draw frequencies while creating new combinations across source
   records. Existing form conversion and fixed feature rules recompute derived
   values. New synthetic identifiers are assigned, and source outcomes are never
   copied. The new rows are prepared together and use the saved preprocessor once.
3. Generate another batch. Encounters accumulate while existing probabilities
   remain unchanged. Actual outcomes remain unknown, including after reveal.

The Clinician dashboard also has **Generate Synthetic Batch for Director**:
choose the batch size and click **Generate Batch for Director**. It uses the same
generator and shared session state, with its own operation status. No individual
form submission is needed for either batch control.

Generated encounters can also append to an uploaded historical population. Only
new encounters are automatically predicted; historical unassessed rows stay pending
until Predict is clicked. The generator requires the configured raw CSV and
`IDS_mapping.csv`, not `test_sample.csv`. These combinations are synthetic and
unvalidated: they are not observed patients, do not preserve the source's joint
distribution and have no clinical plausibility guarantee. Randomness generates
inputs only: identical features produce identical saved-model probabilities. No
fitting occurs, and this simulation is not bootstrapping or resampling for model
evaluation and supplies no new validation evidence.

## Clinician registration

1. Open **Clinician dashboard**. The form starts blank. **Auto-fill Patient
   Information** uses the same generator as batch intake to combine independently
   drawn observed field values into an editable draft with new demo identifiers;
   it does not append or predict.
2. Review or edit the fields. **Review Encounter** validates the values without
   calling the model. Diagnosis dropdowns show the source ICD-9 code and project
   group; blanks differ from explicit Unknown or Not measured values.
3. Click **Submit Patient Encounter**. The UI displays the estimated probability
   and one educational label: **Likely to return within 30 days** at probability
   `>= 0.80`, otherwise **Unlikely to return within 30 days**.
4. Switch to Director to see the encounter in the population and its probability
   included in the expected readmission sum. Its actual outcome remains unknown.
5. Use **Clear Form** or Auto-fill for a new draft. Successful submissions disable
   the Submit button; duplicate encounter IDs are rejected on the server.

`CLINICIAN_DEMO_THRESHOLD = 0.80` is the explicit named setting in
`prediction_workflow.py`: it means probability at least **80%**. This follows the
main threshold rule in the integration request; its references to 50% were
inconsistent with that rule. The setting is an educational classification
convention, without clinical validation. The saved Clinician `top_fraction_by_risk`
policy selects 10% of a defined cohort for a capacity exercise; it is not an
individual threshold. The old Random Forest's 0.15 setting is not used.

Clear Form resets only draft inputs and feedback. Director Clear Dashboard resets
the population; start a new draft before submitting again. Imports replace the
shared population. Sessions are independent and state is not persisted across
server restarts or guaranteed across browser reloads/disconnections.

The form reuses source mappings and fixed cleaning/feature rules. Administrative
and completed-stay fields remain explicit. Numeric counts and medication statuses
must be provided; blanks are never silently zero or Not prescribed. The medication
shortcut explicitly assigns Not prescribed. Hospice/expired dispositions remain
excluded. Weight is retained for review but dropped by the existing fixed rules.
Generated IDs, derived totals, ordinal/grouped features and transformations are
not extra manual inputs. Outcome fields are never requested or copied.

## Academic scope and limitations

This is an academic retrospective demonstration, not a medical device or clinical
decision-support recommendation. Historical probabilities do not guarantee an
individual's outcome, and historical associations do not demonstrate that follow-up
prevents readmission. The test data was previously exposed in project development;
it must not be described as an untouched final evaluation. This revision performs
inference and integration checks without test-set metrics, threshold selection,
calibration, model selection or UI tuning on test outcomes.

The whole batch represents the previous 30 days only by an explicit display
assumption. The scenario date changes window labels; there are no encounter dates
or supported calendar forecasts. Probabilities do not estimate beds, staff workload,
treatment effects or future patient inflow. No later-return estimator is included.

The local processed sample and configured raw CSV/`IDS_mapping.csv` must exist for
their respective paths. Synthetic intake uses observed source values in new
combinations; it does not supply missing source data. Processed files without
`demo_*` fields have unavailable demographic breakdowns where those fields are needed.

## Code and focused verification

| File | Responsibility |
| --- | --- |
| `app.py` | Gradio controls, callbacks and transactional error handling |
| `history_data.py` | Read-only CSV import, hidden outcomes and per-session values |
| `predict_model.py` | Trusted artifact loading, schema adapters and aligned probability inference |
| `model_manifest.json` | Fixed artifact integrity and input-contract information |
| `prediction_workflow.py` | Predict pending encounters, apply the named Clinician convention and append new rows atomically |
| `clinician_dashboard.py` | Shared synthetic field generator, form validation, fixed preparation and registration |
| `director_dashboard.py` | Population/expected/actual plots, coverage and scenario labels |

Run the focused checks using the same compatible interpreter:

```powershell
python -m unittest discover -s dashboard -p "test_*.py" -v
```

These checks exercise artifact compatibility/integrity, aligned probabilities,
schema equivalence or explicit rejection, input exclusions, the threshold boundary,
Director formulas, CSV/form validation, duplicate handling, unknown simulated
outcomes and preservation of prior state on failure. They are integration checks,
not an independent final model evaluation. See the [handover](../MODEL_HANDOVER.md)
for exact contracts, artifact verification, replacement requirements and rollback.
