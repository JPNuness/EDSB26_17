# Saved-model dashboard handover

Updated 2026-12-06. Gradio uses the saved **HGB_sigmoid** bundle for both
dashboards. The random predictor has been replaced. This is an academic,
retrospective demonstration, not a medical device or clinical recommendation.

## Artifact, provenance and integrity

All paths are fixed relative to the project root:

| File | Purpose |
| --- | --- |
| `reports/generated/prediction_models/readmission_model.joblib` | Fitted preprocessor, HGB estimator, sigmoid calibrator and training metadata |
| `reports/generated/prediction_models/model_metadata.json` | Identity, features, versions, input fingerprint and exposure status |
| `reports/generated/prediction_models/director_policy.json` | `probability_sum`, no classification threshold |
| `reports/generated/prediction_models/clinician_policy.json` | Original cohort `top_fraction_by_risk`, capacity 0.10, no individual threshold |
| `dashboard/model_manifest.json` | Reviewed SHA-256 manifest and ordered input/output schemas |
| `dashboard/predict_model.py` | Fixed loader, schema adapters and probability contract |

`notebooks/Pred_Model_Director.py` documents the original model construction.
Preprocessing and HGB were fitted on the original training partition. Sigmoid
calibration is logistic regression applied to the logit of three-fold,
patient-disjoint out-of-fold training probabilities. Runtime uses these fitted
objects, clipping uncalibrated HGB probabilities to `[1e-6, 1 - 1e-6]` before the
logit. It does not execute the training notebook. The Clinician notebook uses
this same estimator.

The loader requires the recorded **Python 3.13.9, scikit-learn 1.9.1, pandas
2.3.3 and NumPy 2.3.5** versions. Model loading is cached once per process; restart
for an intentional replacement. The trusted artifact SHA-256 is:

```text
24e0c4ffed05bd7f99ce89c0db9850a54745547a61688e535900220f1d568662
```

The manifest pins the artifact, metadata and both policies before deserialization.
It also pins the individual provenance files and the original fingerprint:

```text
7452d9c996fddf72e2506cb5b81e1a9f56bc1e57a1fda9fa9be2096ac9ca1c72
```

That fingerprint is SHA-256 over concatenated bytes, in this exact order:

1. `data/raw/diabetic_data.csv`.
2. `data/raw/IDS_mapping.csv`.
3. `reports/generated/selected_features.csv`.
4. `src/config.py`.
5. `src/dataset.py`.
6. `src/features.py`.

Configured raw/mapping paths must resolve to these trusted project files. Uploads
are never provenance inputs. Missing or changed files, incompatible versions,
invalid policies, feature-order mismatches and inconsistent fitted objects block
inference with a useful error. There is no random fallback. Joblib can execute
code on deserialization: only the fixed trusted project artifact is loaded;
no CSV value or UI input can supply its path. Hashes detect changes relative to
the reviewed manifest; they are not signatures. Do not regenerate the manifest
merely to silence an unexplained mismatch.

The metadata sidecar records `test_evaluated: true`; the bundle's earlier snapshot
records `false`. The notebook saved the bundle before its optional test branch,
then updated only the sidecar. The loader permits this documented provenance
flag difference and requires the other inference metadata to agree. The historical
test split has already been inspected and is **not an untouched final evaluation**.
No test outcomes or metrics selected the threshold, model, calibration or UI here.
Do not run the prediction notebooks to start the dashboard: the current notebook
flags can enable test evaluation and the Director notebook performs fitting.

## Prediction contract and supported schemas

`model_inputs(rows)` removes targets, identifiers, split fields, `demo_*` /
`demo_input__*`, internal fields and previous prediction/outcome fields.
`predict(features, kind=...)` returns a floating-point pandas Series named
`readmission_probability`: one finite value in `[0, 1]` per encounter with the
original index, order and row count. Invalid rows reject the entire prediction;
nothing is silently dropped, reordered or replaced with a default risk.

The ordered 20 named features are also recorded in `model_manifest.json`:

```text
time_in_hospital, number_emergency, number_inpatient, n_dosage_changes,
num_lab_procedures, number_diagnoses, age_ordinal, diabetesMed,
admission_type, discharge_group, admission_source, payer_code,
medical_specialty, diag_1_group, diag_2_group, diag_3_group,
max_glu_serum, A1Cresult, metformin, insulin
```

| Input kind | Conversion and validation |
| --- | --- |
| `prepared` | Clinician's named, unscaled features from the existing fixed `clean_data`, `add_features`, `make_features` rules. Select the saved 20 names/order and apply the fitted preprocessor exactly once. |
| `raw` | All original 47 non-ID/non-outcome source fields are required by the direct adapter; CSV import accepts the standard 50-column schema, with outcome optional. Convert counts/IDs, validate categories and apply the existing fixed cleaning/feature rules, then the saved fitted preprocessor once. Excluded discharge dispositions reject the whole batch. |
| `processed` | The existing one-hot/scaled sample or the exact saved transformed matrix. Select the **115 exact fitted output names in saved order**, recorded as `output_features` in the manifest. Do not transform again or reconstruct category mappings. Extra original project columns do not reach the estimator. |

Raw source outcomes are discarded before conversion. The legacy cleaning helper
receives an empty placeholder because its API requires an outcome; its generated
target is immediately discarded. No encounter is dropped by that helper during
successful inference. Exact fitted output names/order can also be inspected with
`load_model()['preprocessor'].get_feature_names_out()`.

Numeric values must convert to finite values. Raw/prepared counts must be
nonnegative whole numbers, age ordinal 0..9, binary diabetesMed 0/1 and stay/diagnosis
counts positive. Source medication and laboratory categories are validated.
The existing `?` source missing convention is handled by fixed cleaning; prepared
categorical values must be explicit, nonmissing strings. Unseen categories are
accepted **only** if that fitted feature has an infrequent bucket; otherwise they
are rejected instead of silently producing an all-zero category block. Processed
categorical blocks must contain exactly one active fitted one-hot category and
binary diabetesMed must be 0/1.

Three paired feature-only source/sample records agreed across all 115 selected
transformed outputs within `1e-12`. This establishes a limited transformation
compatibility check, not performance or independent evaluation. Tests also compare
raw, prepared and processed probabilities. Matching column names alone cannot
prove that an arbitrary external transformed file used the correct fitted scaling;
external files must come from this same preprocessing contract.

## Director and Clinician outputs

For `N` assessed encounters, the Director reports:

- Expected recorded `<30` returns: `sum(probabilities)` (possibly fractional).
- Expected percentage: `100 * mean(probabilities)`.
- Full cohort size, assessed encounters and prediction coverage.

Partial coverage is explicitly labelled: estimates cover only assessed encounters,
with the unassessed remainder excluded. No probabilities means unavailable
estimates, not zero risk. No individual cutoff or top-10% rule enters this
calculation. Expected and observed bars can overlap and must not be added.

The Clinician displays the submitted encounter's estimated probability as a
percentage. **Generate follow-up list** separately ranks the entire shared cohort
using saved probabilities descending, then numeric encounter ID ascending. All
encounters must be scored before generation. The shared
`src.follow_up.apply_follow_up_policy` and `FOLLOW_UP_CAPACITY = 0.10` are used by
both the notebook and dashboard, selecting exactly `ceil(0.10 * N)` encounters.
The notebook retains its output columns and original row order. The list reports
cohort size, selection count, rank, encounter ID and estimated risk. This capacity
exercise cannot guarantee outcomes or establish a benefit from follow-up.

`TP + FP` counts predicted positives; `TP + FN` counts actual positives. Neither is
the Director's probability sum. Predictions cannot force equality with the unknown
actual count without using outcomes.

## State and operating safeguards

`HistoryDataset.probabilities` is separate from historical actual outcomes. The
individual classification rule and stored binary labels have been removed. Each
row retains its input kind, including after
mixed-schema appends. `predict_unassessed` predicts only missing results.
`add_incoming` checks unique nonempty IDs, strips outcomes, predicts the new rows,
then appends atomically. Invalid prediction or rendering preserves previous session
state and the editable draft. Review, demographic changes and actual-outcome
display never call the estimator. Imports replace state; no CSV is rewritten.
Successful cohort additions, replacements/reloads, scoring and resets clear the
displayed follow-up list. Generate it again for the updated fully scored cohort.
Failed operations, Clear Form and display-only changes preserve the list. New
synthetic encounter IDs use decimal UUIDs for exact numeric tie-breaking.

Auto-fill and incoming batches share a synthetic-input generator. Each editable
form field is drawn independently from the full eligible raw source column,
including repeated values, so draws reflect that field's observed marginal
frequencies rather than uniformly choosing distinct categories. This creates new
combinations across source records. Existing form
conversion and fixed feature rules recompute derived values, including medication
counts and the model's engineered features. New synthetic IDs identify demo
encounters; source outcomes are never copied. Auto-fill only creates an editable
draft and does not predict or append until Submit. A generated batch prepares the
new rows together, applies the saved preprocessor once and atomically predicts and
appends only those new encounters. New synthetic intake requires the raw source
and mappings, not the processed `test_sample.csv` used for historical import.
The Clinician's **Generate Synthetic Batch for Director** section and the
Director's **Simulate Incoming Patients** section call this same batch path;
both update the shared session population.

These combinations are synthetic and unvalidated: they are not observed patients,
do not preserve the source's joint distribution and have no clinical plausibility
guarantee. Their actual outcomes remain unknown even with Actual Readmissions
enabled. Historical labels stay hidden until explicitly revealed; unknown actuals
are never negative predictions.

Randomness generates demo inputs only: the same feature values always produce the
same saved-model probability. No fitting, calibration, threshold or population-rate
selection occurs in the app. Input simulation is not bootstrapping or resampling
for model evaluation and supplies no new validation evidence; no test-set
evaluation is performed.

State is session-only and can be lost on restart/disconnection. The source has no
event timestamps: date windows are presentation assumptions, not calendar forecasts.
The model does not estimate arrivals, occupancy, staff capacity or treatment effects,
or establish that follow-up prevents readmission. No later-return estimator exists.

## Running, verifying and rollback

Use an existing runtime containing the exact model versions above plus Gradio and
Plotly (UI verified with Gradio 5.50.0 / Plotly 6.5.0). `requirements.txt` is mostly
unversioned: installing newest packages does not establish model compatibility.
`dashboard/requirements-gradio.txt` is UI-only and lacks model packages. Preserve
the working team environment rather than creating or replacing it for this task.

From the project root, use `python` in your already active compatible virtual
environment. Confirm the interpreter with `python -c "import sys; print(sys.executable)"`:

```powershell
python .\dashboard\app.py
python -m unittest discover -s dashboard -p 'test_*.py' -v
python -m black --check dashboard
```

The app starts empty. Load the sample or a valid raw CSV and click Predict.
Auto-fill/Submit exercises the prepared path. Check coverage/probabilities before
optionally revealing historical actuals. Verify identity in a fresh process through
the checked loader, rather than calling joblib directly:

```powershell
python -c "import sys; sys.path.insert(0, 'dashboard'); import predict_model; b = predict_model.load_model(); print(b['model_name'], b['input_fingerprint']); print(b['preprocessor'].get_feature_names_out().tolist())"
Get-FileHash .\reports\generated\prediction_models\readmission_model.joblib -Algorithm SHA256
```

The focused `unittest` suite uses contract fixtures and the 1,000-row sample
inference/ranking workflow, not test-set metrics.
This checkout initially contained no test files; no testing dependency was added.
Black is available; no configured type checker was found.

The suite covers a fresh-process artifact load, three-path probability equivalence,
integrity/version failures, ceiling capacity, numeric ties, notebook output
compatibility, Director formulas, atomic failures, missing-score messages and
follow-up list invalidation. It also checks real-model Clinician submissions,
independent field generation and synthetic batch appends. On 2026-12-06 all
**34 tests passed**, along with Black's formatting check. Live Gradio verification
confirmed the unscored-cohort message, the 100-of-1,000 follow-up list, the form's
risk percentage and list invalidation after submission. SHA-256 checks confirmed
that the model, policies, evaluation artifacts, manifest and sample were unchanged.

Verification used the environment identified from the user's running app process:
`C:/Workstation/EDSA/Data BootCamp/EDSB26_17 - Copy/.venv/Scripts/python.exe`.
All model and UI packages are present in that same environment; no additional
package paths were appended. This records the verified runtime, not a requirement
to switch environments. No packages, environment files or activation were changed
for this revision.

For rollback, stop the server, restore the previous reviewed **matching** app,
manifest, artifact and sidecar set, then restart with empty sessions. Do not hot-swap
cached objects, reuse a different model's probabilities or conceal failures with a
random fallback. Source CSVs need no rollback. Generated artifacts are Git-ignored;
retain a trusted copy of the complete reviewed bundle outside Git.

## Future model owner checklist

Before replacing the artifact, supply and review together:

1. Provenance/permitted use, positive-class semantics, complete input schema,
   dtypes/order, output names, fixed cleaning, fitted preprocessing and explicit
   missing/unseen-category behavior.
2. Fitted estimator/calibration, agreed Director aggregate policy and separate
   single-encounter threshold or cohort policy, validation report and limitations.
3. Python/library versions, reviewed hashes/input fingerprint, fresh-process load
   procedure, representative paired fixtures and failure fixtures. Distinguish
   development evidence from independent evidence and disclose prior test exposure.
4. Updated adapter, tests, labels and handover, reviewed before replacing the matching
   file set, clearing sessions and restarting.

Never silently substitute models, fit any object or population rate in the app,
use outcomes as predictors, tune on the test set or claim clinical validation.
**No model was retrained and no test-set evaluation was performed for this
integration.** Training artifacts and existing metric/policy outputs were not altered.
