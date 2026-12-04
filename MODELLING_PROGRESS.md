# Modelling progress

Completed laboratory experiments, notebook reorganization and focused-model verification 2026-12-04. No dashboard changes, commits, deployment or new test evaluation.

## Notebook roles and execution order

- `notebooks/modelling.py`: original team notebook restored byte-for-byte from Git HEAD. It was not rerun during the reorganization.
- `notebooks/lab_modelling.py` / `.ipynb`: renamed Director/general experiments, with their executed outputs preserved.
- `notebooks/lab_clinician.py` / `.ipynb`: renamed clinician experiments, with their executed outputs preserved. Run after the general lab only when regenerating experiments.
- `notebooks/Pred_Model_Director.py` / `.ipynb`: focused fit of the fixed HGB configuration and patient-OOF sigmoid calibration, followed by probability-sum estimation. No search or comparison experiments.
- `notebooks/Pred_Model_Clinician.py` / `.ipynb`: loads the same fitted model and applies the fixed top-10% follow-up policy. No additional estimator is trained.
- For the focused workflow, run `Pred_Model_Director.ipynb` first, then `Pred_Model_Clinician.ipynb` in its own kernel. The lab notebooks do not need to be rerun. Raw CSVs and the existing selected-features file remain prerequisites.
- Shared single-model artifact and role policies are saved under `reports/generated/prediction_models/`. All first-cell final-test flags remain False.

## Focused-model verification

- Both new notebook pairs executed in separate fresh kernels: Director 8 code cells (~137 seconds), clinician 7 code cells (~70 seconds). No errors; final-test branches printed only skip messages.
- The saved single-model artifact reproduces the laboratory's HGB sigmoid validation probabilities to numerical tolerance. Director expectation remains 2,291.8 versus 2,263 observed. The clinician flags 1,987 encounters with 530 TP, 1,457 FP and 1,733 FN (precision 26.67%, recall 23.42%).
- All four lab/prediction pairs pass exact `jupytext --diff`, source synchronization and the actual Jupyter file loader. Integrity checks also passed original patient/row/outcome alignment, fingerprint, feature order, probability bounds, shared-model reproduction, top-10% capacity and encounter-ID tie-breaking.
- Original `modelling.py` matches Git HEAD byte-for-byte, and its existing test-gate check passes. Renamed lab outputs were preserved exactly. User-created version backups and unrelated local files were left untouched.

## Completed laboratory work

- Read the supplied six-page project brief, original modelling/preprocessing/feature-selection notebooks and relevant source modules. Reused the existing Python 3.13.9 environment; no environment recreated.
- Preserved seed 100, original patient-grouped partitions, 59,603 training and 19,870 validation encounters, and 20 selected original inputs. Learned preprocessing is fitted within training folds; HGB internal early stopping is disabled to avoid an encounter-level random holdout.
- Completed original LR/RF/HGB development searches, dummy baseline, 15 dedicated parameter investigations, focused joint comparison, five-fold grouped comparison, grouped learning curves, class-weight comparison, out-of-fold sigmoid/isotonic calibration, Director patient-cohort experiments, permutation importance and error/subgroup diagnostics.
- Completed clinician threshold scenarios, explicit feasibility checks, capacity ranking, gains/lift, Precision@K/Recall@K, count-matched binary cohort checks, stakeholder comparison and outcomes per 1,000. No additional clinician estimator was justified by equal-capacity results.
- Both `.py`/`.ipynb` pairs are synchronized with executed outputs. Each notebook used its own fresh kernel; all 55 code cells completed without notebook errors. Main experiments took approximately 60 minutes; clinician analysis reused the saved development artifacts and took approximately 14 seconds.

## Measured findings

- Five-fold AP: original RF 0.2139; HGB 0.2137. Validation AP: 0.2189 versus 0.2206. No convincing discrimination improvement established.
- Director compromise: HGB (`learning_rate=0.03`, `max_iter=300`, `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=10`, no class weights), OOF sigmoid calibration, sum of probabilities. Expected validation count 2,291.8 versus 2,263 recorded; absolute error 28.8 (1.27%).
- Mean patient-cohort absolute error per 1,000: raw RF 9.48, raw HGB 9.59, HGB sigmoid 9.68, prevalence 11.04. The declared tolerance of one readmission per 1,000 admits HGB sigmoid, which has the lowest Brier score. Raw RF is the numerical count-error winner if no tolerance is accepted. Prevalence wins against HGB sigmoid at the largest cohort size; no method wins universally.
- Sigmoid improves HGB Brier/Log Loss only slightly and worsens its full-population count error. Avoid claiming a large calibration improvement.
- Clinician illustrative policy: same HGB model, highest-risk 10% of encounters. Precision 26.67%, recall 23.42%, 530 TP / 1,457 FP / 1,733 FN. Original RF at the same capacity finds 526 TP: only four fewer.
- Versus original RF threshold 0.15, follow-up falls from 23.36% to 10%; precision rises from 20.92% to 26.67%, recall falls from 42.91% to 23.42%. There are 2,214 fewer FP and 441 additional FN, or 111.4 fewer FP and 22.2 additional misses per 1,000.
- A count-matched binary threshold fits the complete validation total but has worse patient-cohort error than probability sums. It is not the recommended count method.

## Verification and limits

- Both integrity checks passed: synchronization, execution outputs, strict disabled test guards, input fingerprint, patient/encounter alignment, probability bounds and saved-model reproduction of validation predictions. Representative plots were visually inspected.
- Presentation-load repair: removed two extra blank lines between cells in the notebook now named `lab_modelling.py` that triggered Jupytext's stricter text comparison. Both lab pairs pass the actual Jupytext/Jupyter file loader; saved notebook outputs were preserved. The integrity script additionally checks `jupytext --diff` so parsed-cell equality alone cannot miss this issue.
- `ALLOW_FINAL_TEST = False` remains in both first code cells; both final-test branches executed only their skip messages. Historical test metrics are explicitly labelled and were not used for development decisions.
- Saved experiments and fitted shortlist: `reports/generated/modelling_development/`. Run `notebooks/lab_modelling.py` first to regenerate them, then `notebooks/lab_clinician.py` in a fresh kernel. The second lab validates the input fingerprint and saved prediction alignment.
- CV is conditional on previously selected features and is not nested over model search. Model/calibration/policy choices reuse validation; cohort repetitions are correlated. Historical test exposure means the old test is no longer pristine. No independent improvement, clinical utility, causation, calendar arrivals or occupancy is established.
- All essential development experiments completed. Remaining step is stakeholder agreement on the illustrative count tolerance/capacity/recall assumptions, freezing decisions, then manually enabling the prepared final test evaluation when appropriate. No further fitting is currently needed.
- Pre-existing edits in `src/config.py` and the original test-gate script were preserved.
