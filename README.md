# EDSB26 - Group 17

## Diabetes - Hospital Readmission

## Project Layout

```
data/raw          diabetic_data.csv, IDS_mapping.csv: Raw datasets
notebooks         All notebooks
src/config.py     Path rules and column list
src/dataset.py    Dataset cleaning rules and feature engineering
reports           Our reports. Reports/generated is written by the code
```
## Setup

In the terminal, navigate to the project root folder and run the following commands to setup the project. These will:

1. Create a virtual environment
2. Activate it
3. Install all packages required by the project
4. Create the env file required to indicate the data file names.

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows, run the following in PowerShell from the project root instead:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### Configure the raw data filenames

Before running a notebook, open `.env` and make sure both values match the exact CSV filenames in `data/raw`. The copied `.env.example` contains placeholders, so leaving them unchanged will cause a `FileNotFoundError`.

For the standard project datasets, `.env` should contain:

```dotenv
RAW_DATA_FILE=diabetic_data.csv
IDS_MAPPING_FILE=IDS_mapping.csv
```

If your files have different names, use those names instead. If you edit `.env` while a notebook is open, restart its kernel before rerunning cells so the updated values are loaded.

## Director and Clinician dashboards

Use an existing compatible environment from the project root. The model requires
Python 3.13.9, scikit-learn 1.9.1, pandas 2.3.3 and NumPy 2.3.5, matching the
recorded artifact versions exactly. The UI dependencies include Gradio 5.50.0
and Plotly 6.5.0.
Model and UI dependencies must be available in the **same interpreter**.
`dashboard/requirements-gradio.txt` contains UI packages only and does not supply
scikit-learn. No environment was created or packages installed for this revision.
From the project root with your compatible virtual environment already active:

```powershell
python .\dashboard\app.py
```

Open the printed local address (normally http://127.0.0.1:7860); stop with Ctrl+C.
The dashboard starts empty. Load `test_sample.csv`, then click **Predict Readmission
in Less Than 30 Days**. The saved `HGB_sigmoid` bundle at
`reports/generated/prediction_models/readmission_model.joblib` supplies one
calibrated probability per encounter. Its fixed trusted path, metadata, recorded
input fingerprint, package versions and SHA-256 hashes in
`dashboard/model_manifest.json` are checked before use. Invalid model or input
contracts fail clearly and retain the prior valid session.

Population is blue; red shows **expected <30-day readmissions**, calculated as
the sum of probabilities. The expected percentage is `100 × mean(probabilities)`.
The UI reports cohort size and prediction coverage; partial estimates explicitly
cover assessed encounters only. Expected counts may be fractional. **Actual
Readmissions** separately reveals known historical outcomes in yellow; unknown
outcomes remain unknown. Changing demographics preserves saved probabilities.
**Clear Dashboard** resets the session.

Supported prediction inputs are the Clinician form's prepared named features,
the processed one-hot demo schema, and raw source CSVs using existing fixed
cleaning and feature rules. Named features use the bundle's fitted preprocessor
once; processed features use verified fitted output names and order without
another transformation. Unsupported schemas or invalid rows reject the operation.
See the handover for the exact accepted columns and validation rules.

For simulated intake, clear the dashboard, expand **Simulate Incoming Patients**
and generate two batches of 20: the population grows to 40 with automatic
probabilities and unknown outcomes. You can also use **Generate Synthetic Batch
for Director** in the Clinician dashboard, choose a size and click **Generate Batch
for Director**; both controls update the same population. The generator independently
draws each editable form field from the full eligible raw source column, including
repeated values, retaining its observed marginal frequencies while making new
combinations across source records. Existing form conversion and feature rules
recompute derived values. Each synthetic encounter gets new identifiers, and only
the new encounters are predicted and appended. These unvalidated combinations are
not observed patients or a representative population, and have no clinical
plausibility guarantee. Raw data and mappings are required; the processed sample
is not required for this generator. Randomness generates inputs; the saved model
remains deterministic for identical features. This simulation is not model
evaluation. Data and predictions stay in session memory and never overwrite source
CSVs.

For the clinician demonstration:

1. Clear the Director Dashboard, then open **Clinician dashboard**.
2. Click **Auto-fill Patient Information** to generate a new combination of observed
   field values in an editable form with new demo identifiers, using the same
   generator as batch intake. Auto-fill does not submit or predict; the actual
   outcome remains unknown.
3. Expand the administrative/clinical sections, optionally edit fields, and
   click **Review Encounter**, then **Submit Patient Encounter**.
4. Submission saves and displays the encounter's estimated <30-day readmission
   probability as a percentage.
5. Use **Clear Form** or Auto-fill to start a second encounter and submit again.
   Both encounters accumulate. Clear Form never clears the Director population.
6. To demonstrate cohort follow-up, load and score `test_sample.csv` in Director,
   then click **Generate follow-up list** in Clinician. Exactly 100 of the 1,000
   encounters are selected. The shared policy selects `ceil(0.10 * N)`, ordered by
   descending probability with numeric encounter ID ascending for ties. Every
   encounter must have a saved score. Adding encounters, replacing/reloading the
   cohort or clearing the dashboard clears the list; regenerate it after updates.

The submitted encounter also contributes its probability to the Director estimate.
Its actual outcome remains unknown, including after historical outcomes are
revealed. Drafts, duplicate-ID checks and atomic session updates are preserved.
The form reuses the original category mappings and fixed feature rules; the saved
preprocessor, estimator and sigmoid calibrator are used without fitting.

This is an academic retrospective demonstration, not a medical device or clinical
decision-support recommendation. Encounter probabilities are not calendar forecasts
or guarantees of individual outcomes. The test data was previously exposed in
project development and is not an untouched final evaluation. This integration
retrained no model and performed no test-set evaluation.

Run the acceptance checks with:

```powershell
python -m unittest discover -s dashboard -p "test_*.py" -v
```

See [dashboard instructions](dashboard/README.md) and
[model replacement contract](MODEL_HANDOVER.md). Processed CSVs are ignored by
Git: each colleague must generate/provide `data/processed/test_sample.csv`
using the existing preprocessing and demo-sample steps. Clinician registration
also needs the configured raw CSV and `data/raw/IDS_mapping.csv`. No sample data
is silently substituted if it is missing.

## Notebooks

| Notebook | Command |
|---|---|
| 1. Data visualization notebook (plots saved to `reports/generated/figures`) | `jupytext --to ipynb notebooks/data_visualization.py` |
| 2. Data preprocessing notebook | `jupytext --to ipynb notebooks/preprocessing.py` |

To save the notebooks as a `.py` file before commiting, run the same commands, but reversed.

**Example**: `jupytext --to py notebooks/data_visualization.ipynb`

### Interpreting the visualizations

- The outcome describes readmissions recorded in the source data. A patient with only one encounter in the file may still have a recorded `<30` outcome; the file does not establish their complete hospital history.
- The total number of a patient's encounters in the file can include future encounters, so it is excluded from model inputs. Grouping by patient separately prevents the same patient appearing in both training and evaluation sets.
- Differences in readmission rates by medication count or dosage changes are associations. The charts do not establish that medication changes cause readmissions; patient instability is a hypothesis for further investigation.

## References
- List of ICD-9 codes (diagnosis groups): https://en.wikipedia.org/wiki/List_of_ICD-9_codes
