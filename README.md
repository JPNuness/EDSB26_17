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

From the project root, use the existing environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\dashboard\app.py
```

Open the printed local address (normally http://127.0.0.1:7860); stop with Ctrl+C.
The dashboard starts empty. Load `test_sample.csv`, then click **Predict Readmission
in Less Than 30 Days**. Population is blue, simulated predictions red, and
**Actual Readmissions** optionally reveals known early outcomes in yellow.
Changing demographics preserves predictions. **Clear Dashboard** resets the session.

For simulated intake, clear the dashboard, expand **Simulate Incoming Patients**
and generate two batches of 20: the population grows to 40 with automatic
predictions and unknown outcomes. Data and predictions stay in session memory.
The temporary model draws a random number per encounter and flags draws strictly
below 0.2; it has no clinical or calendar-forecast validity. The Operational
Worklist tab has been removed.

For the clinician demonstration:

1. Clear the Director Dashboard, then open **Clinician dashboard**.
2. Click **Auto-fill Patient Information** to copy one eligible historical
   encounter into an editable form. Auto-fill does not submit or predict.
3. Expand the administrative/clinical sections, optionally edit fields, and
   click **Review Encounter**, then **Submit Patient Encounter**.
4. Return to the Director: the new encounter is blue and its simulated early
   flag appears in red if positive. Its actual outcome is unknown; it adds no yellow.
5. Use **Clear Form** or Auto-fill to start a second encounter and submit again.
   Both encounters accumulate. Clear Form never clears the Director population.

The form reuses the original category mappings and the project's fixed cleaning
and feature rules. No fitted scaler/encoder artifact is available, so these new
clinical inputs remain unscaled named features for the existing random model.
No preprocessing or model is fitted during registration. Real-model integration
must supply the fitted transformation for this input boundary.

Run the acceptance checks with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s dashboard -p "test_*.py" -v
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
