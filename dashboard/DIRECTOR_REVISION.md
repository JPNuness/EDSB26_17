# Director dashboard revision notes

Historical notes below describe the former random demo. The saved HGB integration
supersedes those model/input statements as of 2026-12-05; see
[the current handover](../MODEL_HANDOVER.md) and [dashboard guide](README.md).

## Clinician extension - 2026-11-29

The application now has two dashboards: Director and Clinician. The worklist
tab is removed. Clinician registration uses 44 editable source fields across
eight compact sections, with labelled administrative information and clinical
results grouped by when they become available. Source mapping/category options
come from the raw CSV and IDS_mapping.csv. Auto-fill copies a single eligible
raw encounter into a new draft; no prediction or population change occurs.

Submission validates, applies existing fixed cleaning/feature functions, and
calls the unchanged simulated predictor through the same shared append helper
used by batch generation. Prior labels and predictions are preserved. Actual
outcomes for new encounters stay unknown. Successful drafts cannot be submitted
twice, and Clear Form starts another draft without clearing the Director.

No fitted learned preprocessor artifact is present. Clinical records therefore
use named, unscaled features for the random demo; no transformations are fitted
or approximated. MODEL_HANDOVER.md documents the required real-model boundary.
No source data, shared environment, dependencies or preprocessing were changed.

Verification: 38 baseline tests passed; the expanded suite passed all 52 tests.
The checks include source-field coverage, mapping round trips, consistent
auto-fill, manual edits, fixed preprocessing equivalence, model input/output,
duplicate/failure protection, accumulation, unknown outcomes and independent
Gradio sessions exercising both dashboards. Existing Director CSV/batch tests
continue to pass. A fresh startup returned HTTP 200 and its configuration had
exactly two tabs and 44 blank clinical controls. Visual browser inspection was
unavailable. The temporary local test server was stopped after verification.
Source raw/processed CSVs and preprocessing script hashes remained unchanged.
Windows event-loop ResourceWarnings persisted from the baseline; assertions pass.

Current instructions are in README.md and ../README.md. Earlier empty-clinician
and worklist descriptions below are historical. No commit, push or deployment.

## Current revision - 2026-11-29

The Director now supports saved, explicitly simulated early predictions, optional
actual-outcome visibility and accumulating simulated intake. This supersedes the
old descriptions of automatic loading, outcome colours and empty red placeholders
below. Current instructions are in README.md and ../README.md; the current model
replacement contract is ../MODEL_HANDOVER.md. Clinician and worklist tabs stay empty.

- Import starts with population only, replacing prior data and resetting predictions
  and actual visibility. Invalid imports preserve the valid session. Unknown or
  absent outcomes remain unknown; no actual counts appear until explicitly enabled.
- Blue is the population, red is saved simulated `<30` flags, yellow is optional
  known actual `<30`. Demographics use grouped bars and full-population categories.
- The independent predictor draws once per pending encounter and flags draws <0.2.
  This is only a simulation rule. Predictions are independent of actual outcomes.
- Intake samples processed test-sample profiles, removes outcomes, assigns unique
  simulated identities and predicts just the new rows. Existing labels/flags remain.
  Clear resets the session, file selection, plots and statuses without file writes.
- Plain reusable Python functions and one Gradio state object were sufficient;
  no dependencies, databases, APIs, background workers or real models were added.

Verification on the existing Python 3.13.9 / Gradio 6.32.0 / pandas 2.3.3 /
Plotly 6.5.0 environment:

- Baseline: 21 tests passed before changes.
- Final: 38 tests passed with `python -m unittest discover -s dashboard -p "test_*.py" -v`.
  This includes both workflows, strict random boundary, row/feature alignment,
  prediction persistence, mixed/unknown outcomes, 20-to-40 accumulation, failure
  rollback, clearing, empty tabs and two independent Gradio SessionState instances
  exercised through the actual wired button events.
- Source processed CSVs, src/config.py, src/dataset.py, src/features.py and the
  preprocessing script retained their initial SHA-256 values. Raw CSV regression
  checks also passed. Existing unrelated changes were preserved.
- Fresh local startup on test port 7863 returned HTTP 200. The test server was
  stopped afterward. No browser connection was available, so visual inspection
  was not performed. Windows event-loop ResourceWarnings appeared in tests, as
  in the baseline; all assertions passed. Gradio 5 runtime was not retested.
- `git diff --check` passed. No commit, push, deployment or publication.

Remaining limits: session-only storage, random unvalidated flags, no calendar
forecast or resource conversion, sample availability required locally, no real
raw/mixed-feature model adapter. Colleagues must generate/provide ignored CSVs.

## Earlier revision - 2026-11-07

This revision follows the user's request to reduce the app and move to Gradio.
It supersedes the earlier example follow-up UI; that design/code is retained
as a possible future addition. No publication or deployment was performed.

## Current slice and decisions

| Area | Implemented behavior |
| --- | --- |
| CSV input | Read diabetic_data.csv by default; accept same-schema CSV replacements; read only; session batches replace rather than append |
| Director | Native Gradio bulk bars with measure toggles and tooltips; two adjacent panels; plain two-row planning table |
| Demo timing | Persistent label says the entire batch is assumed to be the previous 30 days; A−29..A and A+1..A+30 are inclusive scenario windows |
| Forecast | Next-30-days panel for the same cohort; values unavailable pending model/timing support; historical targets are not forecast inputs |
| Clinician / worklist | Empty tabs; no form, assessment, example caseload or action controls |
| Follow-up | Deferred; design, reason, code and regression tests retained outside the current UI |

The user explicitly replaced the initial calendar-chart request with bulk bars
after inspection confirmed the CSV has no event dates. No separate dates file
or synthetic individual chronology was introduced. The previous active 90-day
history and two-forward-block layout is replaced by this 30/30 scenario. Calendar
grouping, custom elapsed-day thresholds and first-ever intake remain unsupported.

Verified source summaries: **101,766 encounters**, **71,518 distinct patient IDs**,
**11,357 `<30`**, **35,545 `>30`**, **54,864 `NO`**. These are source-label counts
per encounter, not model predictions, proven distinct return episodes or dated
patient intake. Any-return counts overlap the early/later counts. Outcome bars
count encounters; the patient measure counts distinct IDs. Bars start at zero.

The demo time assumption does not establish real source coverage, current
patient eligibility, discharge anchors or a first-return timing distribution.
Binary model flags alone cannot populate an expected-return forecast. No forecast,
capacity allocation, beds/staff conversion or intervention effect is invented.

## Files

- app.py: active Gradio 5 interface, session loading and event callbacks.
- history_data.py: exact-column CSV validation, literal preservation and replacement.
- director_dashboard.py: bulk measures, assumed windows and compact table.
- test_director_dashboard.py: current acceptance tests.
- requirements-gradio.txt: separate direct UI dependency record; no installation.
- demo_app.py: normal entry point forwards to the new app; old renderer remains
  importable for reference/regression, without being launched or seeded.
- README.md, DEMO_SPEC.md, MODEL_HANDOVER.md, PROJECT_CONTEXT.md, PROJECT_TASKS.md,
  DEMO_GUIDE.md and this record: current scope, run instructions, deferred design.
- .gitignore: exclude the user's separate .venv-gradio environment.

Gradio 5.50.0 and pandas 2.3.3 were already installed in .venv-gradio. Native bars
need no additional plotting library. The team .venv is preserved. The downloaded
Space directories are untouched; their Gradio 6.31.0 metadata must be aligned
and checked before a future deployment. No CLI upload/push was performed.

## Checks actually performed

- **17 current dashboard acceptance tests passed** after final layout changes:
  full supplied-file counts/preservation, literal None/?/diagnoses, valid and
  invalid CSV schemas/rows/IDs/types/outcomes, reload without duplicates,
  replacement, rejected-import retention, reordered/BOM CSV, read failures,
  each bar measure, missing/empty selections, 30-day/year-boundary windows,
  compact read-only HTML, escaped filenames, callback results/invalid dates,
  two native charts and genuinely empty clinician/worklist tabs.
- **32 retained follow-up regression checks passed**, alongside the first 15
  dashboard tests, in a combined 47-test run. Final presentation refinements and
  two added cases were then verified by the final 17-test dashboard run. These
  older workflow tests are preservation evidence, not current UI features.
- Browser inspection verified the final bars, zero baseline, scenario label,
  forecast-unavailable message, plain two-row table and empty secondary tabs.
  Selecting Readmission (any) visibly added a bar. Bulk values were also checked
  in automated callbacks. Upload failure/replacement were automated checks, not
  a full browser upload exercise. Responsive/mobile behavior was not tested.
- Restricted Windows execution blocked Gradio's internal localhost socket pair;
  rerunning construction/HTTP checks with local connection permission worked.
  Temporary diagnostic processes and the check server were stopped afterwards.
- Separate UI environment: pip check passed. Python files compiled. SHA-256
  matches confirm both CSVs, original audit scripts, shared requirements and
  both environment configuration files unchanged. No packages installed/upgraded.

Run from VS Code with the separate interpreter:

```powershell
.\.venv-gradio\Scripts\python.exe .\app.py
```

Open http://127.0.0.1:7860/ locally. No hosted app was changed. Review this small
slice together before expanding clinical inputs, forecasts or follow-up.
