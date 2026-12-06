# Run the diabetes readmission project

This guide uses Windows PowerShell. It covers the project from raw data to the
Director and Clinician dashboard. If the saved model and demo sample are already
available, go straight to **5. Start and open the dashboard** after checking the
requirements below.

## 1. Prepare Python

Use **Python 3.13.9** and the project's existing compatible virtual environment.
Open PowerShell in the project folder, replacing the example path with your own:

```powershell
Set-Location 'C:\path\to\EDSB26_17'
.\.venv\Scripts\Activate.ps1
python --version
```

If your working environment is in another folder, activate it there instead.
If you do not have an environment yet, create one with Python 3.13.9:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt 'scikit-learn==1.9.1' 'pandas==2.3.3' 'numpy==2.3.5' 'gradio==5.50.0' 'plotly==6.5.0'
```

These versions match the saved dashboard model:

| Package | Version |
| --- | --- |
| scikit-learn | 1.9.1 |
| pandas | 2.3.3 |
| NumPy | 2.3.5 |
| Gradio | 5.50.0 |
| Plotly | 6.5.0 |

`requirements.txt` supplies the remaining project dependencies. Use the same
Python environment for the scripts and the dashboard.

## 2. Put the input files in place

The project must contain the existing `src`, `notebooks` and `dashboard` folders,
plus these two source files:

```text
data/raw/diabetic_data.csv
data/raw/IDS_mapping.csv
```

If `.env` does not exist, copy the example from the project root:

```powershell
Copy-Item .env.example .env
```

Open `.env` and replace its placeholder filenames with:

```dotenv
RAW_DATA_FILE=diabetic_data.csv
IDS_MAPPING_FILE=IDS_mapping.csv
```

If you change `.env` while a notebook is open, restart its kernel before running
it again. The scripts create their generated output folders as needed.

## 3. Script order and what each script contains

Run the seven scripts in `notebooks` in this order, then start `dashboard/app.py`.
Wait for each script to finish successfully before starting the next one.

| Order | Script | Required inputs | What it does and where to find the results |
| --- | --- | --- | --- |
| 1 | `notebooks/data_visualization.py` | Both raw CSVs | Explores readmissions, missing values, demographics, diagnoses, medication and prior visits. Saves figures in `reports/generated/figures/`. |
| 2 | `notebooks/preprocessing.py` | Both raw CSVs | Cleans the data, creates features, separates patients into training/validation/test groups and fits preprocessing on training data. Saves `data/clean/clean.csv` and `data/processed/train.csv`, `validation.csv` and `test.csv`. |
| 3 | `notebooks/feature_selection.py` | Both raw CSVs | Rebuilds the prepared data and compares feature relevance, redundancy and model performance. Exports the chosen inputs to `reports/generated/selected_features.csv`. |
| 4 | `notebooks/modelling.py` | Both raw CSVs and `selected_features.csv` | Compares logistic regression, gradient boosting and random forest; includes tuning, validation, threshold and calibration analysis. Results appear in its tables and plots. This script does not save the dashboard model. |
| 5 | `notebooks/Pred_Model_Director.py` | Both raw CSVs and `selected_features.csv` | Fits the finalized gradient boosting model and calibrates its probabilities. Saves the shared model, metadata, Director policy, predictions and evaluation metrics in `reports/generated/prediction_models/`. Expected readmissions are the sum of probabilities. |
| 6 | `notebooks/Pred_Model_Clinician.py` | Both raw CSVs, `selected_features.csv`, and the Director model and metadata | Loads the same model and ranks encounters by risk. Selects the top 10%, rounding up and breaking ties by numeric encounter ID. Saves the Clinician policy, validation predictions and evaluation metrics in `reports/generated/prediction_models/`. |
| 7 | `notebooks/Demo_sample.py` | `data/processed/test.csv` and `data/clean/clean.csv` | Creates the reproducible 1,000-encounter dashboard sample with identifiers and display information. Saves `data/processed/test_sample.csv` and shows its demographic and target distributions. |
| 8 | `dashboard/app.py` | Saved model files, matching manifest, selected features, raw CSVs and demo sample | Starts the shared Director and Clinician dashboard. Uses the saved model for predictions. |

The `lab_modelling.py` and `lab_clinician.py` scripts are experiments and are not
part of this sequence.

### Final-test evaluation

`modelling.py` currently has `ALLOW_FINAL_TEST = False`, so its final-test section
is skipped. Both `Pred_Model_Director.py` and `Pred_Model_Clinician.py` currently
have `ALLOW_FINAL_TEST = True`, so their final-test evaluations run. Their test
metrics are saved as `director_test_metrics.csv` and `clinician_test_metrics.csv`.

### Existing model files

The full sequence fits models and replaces generated outputs. Run it in a copy
of the project if you want to preserve the finalized files.

For dashboard startup alone, the following files must already exist:

```text
reports/generated/selected_features.csv
reports/generated/prediction_models/readmission_model.joblib
reports/generated/prediction_models/model_metadata.json
reports/generated/prediction_models/director_policy.json
reports/generated/prediction_models/clinician_policy.json
dashboard/model_manifest.json
data/processed/test_sample.csv
```

The dashboard checks that the saved model, selected features and source files
match `model_manifest.json`. If regenerated files do not match, see
[MODEL_HANDOVER.md](MODEL_HANDOVER.md) before replacing the finalized model set.
Generated data and model files are ignored by Git, so a fresh source checkout
may need these files supplied separately.

## 4. Run the scripts

Start in the project root with the Python environment active. Run these commands
one at a time:

```powershell
Set-Location .\notebooks
python .\data_visualization.py
python .\preprocessing.py
python .\feature_selection.py
python .\modelling.py
python .\Pred_Model_Director.py
python .\Pred_Model_Clinician.py
python .\Demo_sample.py
Set-Location ..
```

The working directory must be `notebooks` for these scripts. Some plot windows
may need closing before a script finishes. Feature selection and modelling are
the longest steps; allow an hour or more for the full sequence, depending on
your computer.

For easier reading of the explanations, tables and plots, you can instead open
the `.py` files in VS Code and run their `# %%` cells in the Python Interactive
window. Use the same environment, keep the working directory at `notebooks`, and
start a fresh kernel for each file.

## 5. Start and open the dashboard

From the **project root**, with the environment still active, run:

```powershell
python .\dashboard\app.py
```

Keep the terminal open, then open **http://127.0.0.1:7860** in your browser.
Use the address printed in the terminal if it differs. To choose another port:

```powershell
python .\dashboard\app.py --port 7862
```

Then open **http://127.0.0.1:7862**. Stop the dashboard with **Ctrl+C** in its
terminal.

Once the page opens:

1. In **Director dashboard**, expand **Load CSV / scenario date** and click
   **Load test_sample.csv**.
2. Click **Predict Readmission in Less Than 30 Days** to score the cohort and
   display expected readmissions.
3. In **Clinician dashboard**, click **Generate follow-up list**. The fully scored
   1,000-encounter sample produces 100 ranked encounters. Regenerate the list after
   changing the cohort.
4. For an individual encounter, use **Auto-fill Patient Information**, review or
   edit the fields, click **Review Encounter**, then **Submit Patient Encounter**.
   Submission shows the estimated risk percentage and adds the encounter to the
   shared cohort.
5. **Actual Readmissions** reveals known historical outcomes separately.
   **Clear Dashboard** resets the cohort; **Clear Form** clears only the draft.
