# Director and Clinician classroom demonstration

Updated 2026-11-29. Gradio, pandas and Plotly are retained. All encounter state
belongs to the current browser session, shared between Director and Clinician.
The Operational Worklist tab has been removed.

## Launch

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\dashboard\app.py
```

Open http://127.0.0.1:7860 (or the printed address). Stop with Ctrl+C. Use
`--port 7862` if another app owns the default port. No new packages are required
by this revision. The existing Gradio 5 and 6 launch differences are handled.

## Historical sample presentation

1. Expand **Load CSV / scenario date** and click **Load test_sample.csv**, or
   upload a supported raw/processed CSV. The dashboard starts empty; each valid
   import replaces the population and resets predictions and actual visibility.
2. Inspect the blue population bars and demographic dropdown. Nothing predicts
   automatically on import. Actual target labels are retained privately in state.
3. Click **Predict Readmission in Less Than 30 Days**. Red bars show simulated
   early flags. Repeating the click only predicts rows still missing predictions.
4. Change Admission type, Age band, Race, Diagnosis, Lab tests, Medication,
   Prior visits or Dosage changes. Existing predictions remain unchanged.
5. Optionally click **Actual Readmissions** to show known early outcomes in
   yellow; click again to hide them. This works before or after predicting.

Blue counts the entire population, red counts predicted early encounters, and
yellow counts observed early encounters. Grouped bars can overlap: the three
series are not disjoint populations and must not be added. Demographic categories
and orientation come from the full population. Medication groups overlap; each
encounter contributes to both lab-test panels. `(n = ...)` refers to blue counts.
The separate population chart distinguishes encounters from distinct patient IDs.
If IDs are missing for any encounter, a complete distinct-patient total is unavailable.

Actual outcomes are hidden from summaries, measures, legends, tooltips and plots
until explicitly enabled. When enabled, notes give known and unknown encounter
counts; unknown is never treated as negative. All-unknown batches have no yellow
series. A series with a known count of zero is different from an unavailable series.

## Simulated intake presentation

1. Click **Clear Dashboard**. This clears population, predictions, actual
   visibility, charts, upload selection and status text. Display preferences,
   batch size and the demo date remain selected; no source files are modified.
2. Expand **Simulate Incoming Patients**. Leave batch size at 20 and click
   **Generate New Patient Batch**. Profiles are randomly sampled with replacement
   from the processed `test_sample.csv`, given new `sim-...` encounter/patient IDs,
   stripped of outcomes and automatically predicted.
3. Generate another 20. The population becomes 40; the first 20 predictions stay
   unchanged. Navigate all demographics. Actual outcomes remain unknown, so even
   enabling the actual toggle produces no yellow series.

Batches also append to an uploaded historical population, preserving its labels
and predictions. Only the newly generated encounters are automatically predicted;
historical rows still awaiting prediction remain pending until Predict is clicked.
Each generated encounter represents a new simulated patient, even when profiles
repeat. This is a classroom simulation, not a patient arrival forecast.

## Clinician registration presentation

1. Clear the Director, then open **Clinician dashboard**. The form starts blank.
2. Click **Auto-fill Patient Information**. It copies all editable fields from
   one eligible raw encounter, assigns new demo identifiers, and leaves the
   Director population and predictions untouched.
3. Inspect/edit the sections, then optionally click **Review Encounter**. Review
   validates the entries without calling the model. The clinical code dropdowns
   are searchable and show the project's diagnosis group alongside the ICD-9 code.
4. Click **Submit Patient Encounter**. One prediction is saved through the same
   prediction/accumulation functions used by incoming batches. Switch to Director
   to see the encounter in blue, and red if its simulated early flag is positive.
5. Start a new draft with Auto-fill or **Clear Form** and submit another encounter.
   Existing encounters and predictions remain unchanged. Submission is disabled
   after success; repeated requests for the same encounter are also rejected on
   the server. Editing an already-submitted form does not create a new encounter.

Clear Form resets only the inputs, review/submission feedback and draft identifier.
Director Clear Dashboard still clears the population only; start a new clinician
draft before submitting again. Imports still replace the shared population.
Both dashboards operate in the same browser session; another session is independent.

The eight sections follow demographics, admission, prior-year visits, diagnoses,
labs, treatment, completed stay/discharge, and review/submission. Administrative
sections are labelled and marked in blue; detail sections are collapsed to keep
the form compact. All values remain editable after auto-fill. Numeric counts and
medication statuses must be completed explicitly; blanks are not silently zero or
Not prescribed. A medication shortcut explicitly sets all listed drugs to Not
prescribed. Unknown demographics/diagnoses and tests not measured have separate
source-compatible options. Expired/hospice dispositions remain excluded by the
existing preprocessing; submission fails clearly without changing the population.

Manual fields cover the source dataset except:

| Source information | Handling |
| --- | --- |
| Encounter/patient identifiers | Generated automatically; each new draft represents a new demo patient |
| Future readmission outcome | Never requested or copied; remains unknown |
| Any diabetes medication prescribed (`diabetesMed`) | Derived from individual medication statuses; verified equivalent in the raw data |
| `examide`, `citoglipton` | Constant Not prescribed in the source and dropped by existing preprocessing |
| Prior-visit/medication/change totals, age ordinal, diagnosis groups, encoding/scaling | Derived by code, never requested as extra manual model inputs |

The separate treatment-change question is retained: it includes changes of drug
as well as dosage, and cannot be derived exactly from the drug dosage fields.
Total recorded diagnoses and all-medication counts are also retained, since the
dataset lists only three diagnosis codes and individual diabetes drugs.
Weight is captured for source coverage but dropped from model input by the
existing preprocessing. Reviewed source values remain session metadata.

The supplied payer dictionary does not expand every abbreviation; unexpanded
categories are clearly labelled Other recorded payer with their original token.
Diagnosis choices show source codes and project groups, not invented detailed
diagnosis descriptions. The field meanings were checked against the
[UCI catalogue](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008)
and [the original study's Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3996476/#tab1).
The raw catalogue is cached read-only until server restart; it is not a session population.

## Input, state and limitations

- Raw imports support the original 50 columns; the outcome column may be absent.
  Processed imports support `readmitted_30d` and the current one-hot feature
  format, including optional IDs and `demo_*` metadata. A target-less processed
  file is identified by `age_ordinal` plus `race_*` feature columns.
- Known targets are raw `<30` / `>30` / `NO` or processed `1` / `0`. Blank,
  `?`, `Unknown`, `unknown`, `NA`, `N/A`, `nan`, `None`, `null` and `NULL` are
  unknown outcomes. Source values remain strings; existing feature missing-value
  conventions are unchanged. Duplicate headers, malformed rows and invalid
  labels are rejected. Duplicate encounter IDs are rejected when present.
- Failed operations retain the prior valid session and charts. Predictions and
  data survive dashboard interactions, but are not persisted across server
  restarts or guaranteed across browser reloads/disconnections. Sessions are independent.
- `test_sample.csv` needs to exist at `data/processed/test_sample.csv`; data files
  are ignored by Git and must be generated/provided locally. No other file is
  silently substituted. Processed files without `demo_*` fields can be loaded
  and predicted but report unavailable demographic breakdowns.
- The temporary random model flags each draw strictly below 0.2. Flags are labelled
  simulated, not clinically valid, not probabilities and not model evaluation.
- The whole loaded batch represents the previous 30 days only by demo assumption.
  Reference A labels A−29 through A and A+1 through A+30 inclusively. There are no
  event dates or validated calendar forecasts; flags do not estimate beds, staff
  workload or treatment effects. No later-return estimator is implemented.
- Follow-up, questionnaires, retries, closure and weighted capacity remain deferred
  future options. Observed readmission outcomes do not establish that follow-up
  prevents readmissions.

## Code and verification

| File | Responsibility |
| --- | --- |
| `app.py` | Gradio controls, event callbacks, session state and transactional error handling |
| `history_data.py` | Read-only CSV import, population, hidden outcomes and saved predictions |
| `predict_model.py` | Feature boundary and replaceable independent simulated predictor |
| `prediction_workflow.py` | Predict pending encounters, toggle actuals and append simulated batches |
| `clinician_dashboard.py` | Source-compatible registration controls, draft validation, fixed preprocessing and clinician submission |
| `director_dashboard.py` | Plotly grouped bars, safe summaries and unchanged scenario windows |

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s dashboard -p "test_*.py" -v
```

Tests use controlled randomness and cover both presentation workflows, CSV
regressions, unknown outcomes, prediction persistence/alignment, failed operations,
clearing, form coverage/mappings, manual edits, duplicate protection and independent
Gradio sessions. See [the model handover](../MODEL_HANDOVER.md)
for the replacement contract. No trained model is fitted, evaluated or deployed.
