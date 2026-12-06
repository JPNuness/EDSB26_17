# Diabetes readmission dashboard

The dashboard has two tabs that share the same group of encounters, called the
**cohort**. **Director dashboard** shows population summaries and expected
readmissions. **Clinician dashboard** lets you add individual encounters and
generate a ranked follow-up list.

## Start the dashboard

Open PowerShell in the project root and activate your compatible Python
environment. For environment and data preparation, see the
[project setup guide](../README_SETUP.MD).

```powershell
python .\dashboard\app.py
```

Keep the terminal open and open **http://127.0.0.1:7860** in your browser. Use the
address printed in the terminal if it differs. If the port is already in use:

```powershell
python .\dashboard\app.py --port 7862
```

Then open **http://127.0.0.1:7862**. Stop the dashboard with **Ctrl+C** in the
terminal.

## Director: load and score a cohort

1. Expand **Load CSV / scenario date** and click **Load test_sample.csv** to load
   the supplied 1,000-encounter sample. You can also upload a project raw or
   processed CSV using **Replacement CSV**. Loading a file replaces the current
   cohort and clears its previous scores.
2. Click **Predict Readmission in Less Than 30 Days**. The dashboard calculates
   and saves an estimated readmission probability for each unscored encounter.
3. Use **Batch measures** to show encounters or distinct patients, and
   **Break down by** to explore demographic and clinical groups.
4. Click **Actual Readmissions** to show known historical outcomes. Click it
   again to hide them. Encounters without known outcomes remain unknown.

### Read the charts

| Colour | Meaning |
| --- | --- |
| Blue | Number of encounters or distinct patients, as labelled |
| Red | Expected readmissions within 30 days, calculated by adding the encounter probabilities |
| Yellow | Known historical readmissions within 30 days, shown when actual outcomes are enabled |

Expected counts can be fractional. For example, probabilities of 20% and 30%
contribute 0.5 expected readmissions together. The expected percentage is the
average probability multiplied by 100. Prediction coverage shows how many
encounters have scores; if coverage is incomplete, the estimate covers only the
scored encounters.

Changing a chart selection preserves the saved scores. The **Demo reference
date** uses `YYYY-MM-DD` and changes the displayed date windows. The batch is
assumed to represent the previous 30 days for demonstration purposes; the source
has no encounter dates from which to produce a calendar forecast.

## Clinician: generate a follow-up list

After loading a cohort and scoring every encounter in Director, open
**Clinician dashboard** and click **Generate follow-up list**.

The list shows the rank, encounter ID and estimated risk percentage for the
highest-risk **10% of the cohort, rounded up**. A cohort of 1,000 selects 100
encounters; a cohort of 11 selects 2. Risk is ordered highest first, with lower
numeric encounter IDs first when risks are equal.

An empty or partly scored cohort cannot generate a list. Follow the displayed
message and use Director's Predict button to complete scoring. Loading, reloading,
adding or scoring encounters, or clearing the dashboard, clears the displayed
list. Generate it again for the updated cohort.

## Clinician: add an individual encounter

1. Click **Auto-fill Patient Information** to create an editable synthetic draft.
   Auto-fill does not submit the encounter or calculate its risk.
2. Review or edit the fields in the form sections. Provide required values;
   choose explicit options such as **Unknown**, **Not measured** or
   **Not prescribed** where appropriate. Leaving a field blank is different from
   choosing one of these options.
3. Click **Review Encounter** to check the entries.
4. Click **Submit Patient Encounter**. The dashboard displays the estimated risk
   percentage and adds the scored encounter to the shared cohort. Its actual
   outcome remains unknown.
5. Use **Clear Form** or Auto-fill to start another encounter. A successful
   submission disables Submit until a new draft is started.

The medication shortcut marks all diabetes medications as **Not prescribed**;
review those choices before submission. Encounters ending in hospice care or
death are excluded from this demonstration.

Switch back to Director to see the added encounter and its contribution to the
expected readmission total.

## Generate synthetic batches

To add several demonstration encounters at once, use either control:

- **Director dashboard:** expand **Simulate Incoming Patients**, choose a batch
  size and click **Generate New Patient Batch**.
- **Clinician dashboard:** expand **Generate Synthetic Batch for Director**,
  choose a batch size and click **Generate Batch for Director**.

Batch sizes range from 1 to 1,000, with 20 selected by default. Each batch adds
new, automatically scored encounters to the shared cohort. Repeated batches
accumulate, and the individual form is left as it was. Any previously loaded
encounters still awaiting scores need Director's Predict button.

Synthetic encounters combine source field values into new examples. They are
not observed patients, their combinations have not been clinically validated,
and their actual outcomes remain unknown.

## Clear data and start again

| Action | Result |
| --- | --- |
| **Clear Form** | Clears the individual draft and its feedback; keeps the shared cohort |
| **Clear Dashboard** | Clears the shared cohort, scores, charts and follow-up list; keeps the individual draft |
| Load or upload a CSV | Replaces the shared cohort, clears its scores and list, and hides historical outcomes |

Data and scores are held in the current session and are not written back to the
source CSVs. Separate browser sessions have separate cohorts. Restarting the
server loses session data; do not rely on browser reloads to preserve it.

This is an academic demonstration. Estimated probabilities are not guarantees of
individual outcomes, and the follow-up list is an example of allocating limited
capacity rather than a clinical recommendation.
