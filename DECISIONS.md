# Decisions

Each entry: choice, alternative, evidence.

## Phase 0: setup

| Choice | Alternative | Why and evidence |
|---|---|---|
| Python 3.14 | Python 3.10, also installed | 3.10 is past end-of-life. A pip dry run resolved prebuilt wheels for the main phase 0-5 libraries on 3.14. Only the phase 0 libraries have been installed so far. |
| venv + pip with exact pins of direct dependencies | Conda, Poetry, unpinned versions | venv and pip come with Python, so nothing extra to learn or install. Exact pins make installs repeatable. Indirect dependencies are not pinned. |
| Git, with data and outputs ignored | Committing the data | The CSV alone is 493,534,783 bytes. |
| pandas | Polars, chunked reading | Full file loads whole: 6,362,620 rows on a 31 GB RAM machine. Also what scikit-learn examples normally use. |
| Parquet (zstd), written with pyarrow | Keep using CSV | Keeps column types. 209,401,431 bytes against 493,534,783 for the CSV. Reloaded frame was exactly equal to the CSV frame. Trade-off: not human-readable. |
| pandera schema in one module | Manual checks in each module | One source of truth, errors name the failing column. Strict and no coercion, so unexpected columns and wrong types fail instead of being repaired. |
| Schema limits are rules (money >= 0, step >= 1), not observed maximums | Use the dataset's maximums | Maximums would include information from the future test period. |
| YAML config | Constants in code, environment variables | Rule: nothing hardcoded. Readable, and can be saved with each run. |
| pytest | unittest | Shorter tests and reusable fixtures. Tests use made-up data, so they need no dataset. |
| `convert` and `read_config` live in `load.py` | A new module | PLAN.md lists no module for them. `load(path)` is unchanged. |
| Sample whole payees (10%, seed 42) | Random rows; stratify by fraud; first 10% of time | Payee features need full payee histories. 4,099,916 of 6,362,620 rows (64%) belong to payees seen more than once. Stratifying would also use labels; a time slice misses later behaviour. |

### Sample: results and limits
- 272,236 of 2,722,362 payees; 635,240 of 6,362,620 rows (9.98%).
- Every chosen payee is complete, and a rebuild was identical.
- Covers 626 of 743 steps (1 to 742), not every step. Split boundaries
  must come from config, and the same ones used on sample and full data.
- Sender histories are not protected: 9,313 full-data rows repeat an earlier
  sender and may lose a partner row.
- Fraud rate not compared, so as not to look at labels before the split.

### Test-set note
Phase 0 structure checks (types, ranges, IDs) ran on all rows, including the
future test period. No label statistics were computed.

## Phase 1: EDA

### Choices

| Choice | Alternative | Why and evidence |
|---|---|---|
| EDA limited to steps 1 to 336 (`eda.max_step`) | Explore all rows | Later rows are for validation, test and live traffic. Steps 1 to 336 hold 75.2% of rows. Phase 2 must start validation and test after step 336. |
| Sample for exploration, one full-data check (same cutoff) | Full data throughout | Follows PLAN.md section 3. Full-data fraud rate 0.0787%, sample 0.0810%, so the sample is close. |
| Matplotlib | seaborn, Plotly | Only plain bars and histograms are needed; fewer dependencies. |
| Executed notebook run by nbconvert | Running cells by hand | Runs top to bottom in order, so results match the code. |
| No new src module | Reusable EDA code | Nothing should import the notebook. Grouping by day and hour is for charts only, not features. |

### Findings (sample, steps 1 to 336, unless stated; 477,854 rows)

| Finding | Evidence | Meaning |
|---|---|---|
| Columns match PLAN.md section 3 | No nulls, duplicates or zero amounts in the window | Schema holds |
| Fraud is very rare | 387 of 477,854 (0.0810%, about 1 in 1,235). Full data: 3,767 of 4,784,775 (0.0787%) | A model that never flags is 99.9190% accurate, so accuracy is useless |
| Fraud occurs only in TRANSFER and CASH_OUT | Full data: 1,874 TRANSFER (0.4725%) and 1,893 CASH_OUT (0.1117%); 0 in CASH_IN, DEBIT, PAYMENT | `type` matters. Whether to score other types is a phase 2 question |
| Fraud amounts are larger | Within the two types, median 478,078 against 170,570 | Amount is useful but the groups overlap |
| Amounts cluster at 10,000,000 | 262 rows have exactly this amount, 9 of them fraud; the largest fraud is also 10,000,000 | Looks like a simulator cap. Check it in phase 2 |
| Fraud volume is steady, normal volume is not | Full days 1 to 13 of the sample: 17 to 37 frauds a day. Rows a day range from 672 to 45,331 | Rate spikes (5.36% on day 2) come from low normal volume |
| Night hours have high fraud rates | Hour 4: 14 of 72 rows (19.4%); hour 19: 12 of 49,187 (0.02%) | Mostly the denominator. Frauds per hour range from 6 to 24. Hour 0 is an assumption and the pattern may be a simulator artefact |
| Fraud never goes to merchants | All merchant payees are PAYMENT rows, with 0 frauds | Payee kind is implied by type |
| Senders are nearly all seen once | 62 senders repeat; all senders are customers (C) | Sender history has little signal, though whole-payee sampling also breaks sender histories |
| Payees do repeat | 34,447 of 204,187 payees appear more than once | Payee history is worth building |
| The simulator rule is very weak | `isFlaggedFraud` fired once, catching 1 of 387 frauds | Baseline in phase 3; expect low recall |

### Limits
- 387 frauds is small, so rates for single days or hours are unreliable.
- PaySim is simulated; hour, amount cap and steady fraud counts may not hold for real payments.

### Open question for phase 2
PLAN.md section 7 lists "sender emptied (`newbalanceOrig == 0`)", but that is the
balance after the transaction. It conflicts with the rule that no feature uses
information from after the transaction. Not used in phase 1; decide in phase 2.

## Phase 2: split and features

### Choices

| Choice | Alternative | Why and evidence |
|---|---|---|
| Time split: train 1-336, validation 337-384, test 385-408, live 409-743 | Random split; longer test | Random would leak the future. Whole days keep hours comparable. Live is the low-volume tail (5.9% of rows). Weakness: test is one day |
| Frauds per part are only estimated (about 540 validation, 270 test) | Count them | Counting test labels would touch the test set. Estimate is 3,767 training frauds over 336 steps |
| scikit-learn 1.9.1 Pipeline | Own code | PLAN.md contract; the same fitted object serves training and serving |
| Payee history stored at fit, strictly earlier steps | Same-step rows too | Order inside an hour is unknown; same-step rows could be later |
| Sorted search for history counts | Loop over rows | Same results on random data (slow-loop test), much faster |
| Dropped: sender transactions in same step, day | Keep both | Only 76 of 4,784,775 training-window rows repeat a sender in a step, and it counts later rows. Validation and test days never occur in training |
| "Sender emptied" replaced by amount >= old balance | `newbalanceOrig == 0` | `newbalanceOrig` is known only after the transaction. PLAN.md section 7 updated to match |
| Balance errors only in a comparison set, never saved as a model | Use them | They use balances after the transaction; PLAN.md asks for the comparison |
| Key logic written by Claude | Written by Neel | Neel asked for it. Share-sent was explained back; the two payee functions were not, and the rule was waived by Neel. Revisit before interviews |

### Leakage analysis (sample, inside training period; fit steps 1-264, check 265-336)
- Check part: 85 frauds in 117,268 rows, base rate 0.0725%. Small, so scores are noisy.
- PR-AUC of one feature alone: payee balance error 0.0955, all others 0.0065 or less.
- Decision tree PR-AUC:

| Feature list | depth 4 | depth 8 | depth 12 |
|---|---|---|---|
| honest (share capped at 1.0, the main set) | 0.0067 | 0.0249 | 0.0235 |
| honest, share uncapped | 0.0067 | 0.0658 | 0.1020 |
| honest without share sent and empties sender | 0.0067 | 0.0245 | 0.0234 |
| honest + balance errors (share capped) | 0.0071 | 0.1093 | 0.1093 |

- Balance errors did not score near-perfect here, unlike PLAN.md expected. Trees this
  shallow cannot isolate one exact value, so the tree result is weak evidence.
- Much stronger artefact in the honest set: `amount == oldbalanceOrg` holds for 383 of
  387 frauds and 0 of 208,339 normal TRANSFER and CASH_OUT rows (sample, steps 1-336).
  A legal feature (share sent) can therefore be near-perfect for the wrong reason.
- Amounts of exactly 10,000,000: 262 rows, all TRANSFER or CASH_OUT (9 fraud). The
  largest fraud is also 10,000,000. Looks like a simulator cap.
- If the share were capped at 1.0, 383 frauds would sit with 88,298 normal rows.

### Decision (Neel): main set caps share of balance sent at 1.0
- Alternatives: leave the share out, or keep it uncapped.
- Why: uncapped, share = 1.0 exactly marks the simulator's fraud. Capped, the main set
  scores about the same as leaving the share out in the trees tried, which suggests the
  giveaway is hidden (weak evidence; check again with stronger models in phase 3), while
  the feature keeps its real meaning ("sent everything").
- Phase 3 reports the uncapped set (`share_cap: null`) beside the main set, as the
  artefact's effect. The main model uses the capped set.
- Balance errors stay out of every saved model.

## Phase 3: models and comparison

### Choices

| Choice | Alternative | Why and evidence |
|---|---|---|
| Rule, logistic regression, random forest, LightGBM | XGBoost, CatBoost, linear SVM, extra trees | LightGBM resolved as a prebuilt wheel and is quick on CPU; results below. XGBoost and CatBoost were not tried, so no claim that they are worse |
| Same scaling for every model | Only for logistic regression | Logistic regression and SMOTE need it; trees do not mind |
| Imbalance applied after features, training rows only | Resampling before features | Payee counts need complete rows; validation must stay real |
| SMOTENC, not plain SMOTE | SMOTE | Keeps 0/1 columns as 0/1 |
| PR-AUC with a 95% bootstrap range | PR-AUC alone | Few frauds, so single numbers mislead |
| `evaluate.report` has no accuracy | Report accuracy | A never-flag model scores 99.9% |
| MLflow with SQLite in mlruns/ | Plain files | Compare runs and settings; one database file. Metrics, plots and config are logged, no models yet |
| Model files and registry wait for phase 4 | Save every model | No final model exists yet |
| Settings fixed in config, not tuned | Tune now | Tuning is phase 4 |

(Superseded: these numbers still included hour. See the no-hour results below.)

### Results: full data, validation steps 337-384 (502 frauds in 776,876 rows, base rate 0.0646%)
Trained on 4,784,775 rows (steps 1-336). PR-AUC with 95% bootstrap range.

| Model | Imbalance | PR-AUC | Range | Recall at 90% precision |
|---|---|---|---|---|
| LightGBM | undersample | 0.537 | 0.496 to 0.585 | 0.380 |
| LightGBM | SMOTENC | 0.521 | 0.478 to 0.567 | 0.396 |
| LightGBM | class weights | 0.512 | 0.472 to 0.557 | 0.373 |
| Random forest | class weights | 0.400 | 0.361 to 0.447 | 0.235 |
| LightGBM | none | 0.297 | 0.253 to 0.340 | 0.000 |
| Logistic regression | class weights | 0.022 | 0.019 to 0.027 | 0.000 |
| Rule (isFlaggedFraud) | - | 0.0006 | 0.0006 to 0.0007 | 0.000 |
| Report only: LightGBM, share uncapped | class weights | 0.942 | 0.927 to 0.957 | 0.857 |
| Report only: LightGBM + balance errors | class weights | 1.000 | 1.000 to 1.000 | 1.000 |

### Reading the results
- The three LightGBM treatments are tied: their ranges overlap. Undersampling is highest, but the gap is within the noise.
- LightGBM beats random forest and logistic regression (ranges do not overlap), and no treatment is clearly worse than any treatment.
- The same runs on the 10% sample (50 frauds) gave 0.590 for LightGBM with class weights and 0.584 without treatment.
  The sample hid the gap that the full data shows, so it was not used to choose.
- The uncapped share and the balance errors give near-perfect scores, which confirms they mark the simulator's fraud
  and not skill. They are report-only and were never saved.
- The capped main set still scores 0.51 to 0.54. Which features carry it is not yet known; check with SHAP in phase 4.
  If one feature dominates, look for another simulator artefact.

### Open for phase 4
Choose the imbalance treatment for tuning. Suggestion: class weights, which keeps every row and invents none, since the three are tied.

## Phase 4: tuning, calibration, thresholds, explanations

### Choices

| Choice | Alternative | Why and evidence |
|---|---|---|
| Class weights | Undersampling, SMOTENC | Neel's decision; the three were tied in phase 3 |
| Random search, 20 trials, 3 time folds inside training | Grid or Bayesian search | Cheap. Folds checked 537, 560 and 488 frauds. Validation was not used to choose |
| Tuned settings (trial 11) | Defaults (trial 1) | Mean fold PR-AUC 0.480 against 0.466; better in all three folds, but a small gain |
| Platt scaling on steps 337-360 | Isotonic, no calibration | Raw scores predicted 22,395 frauds on the threshold part; calibrated 240; real 252. Brier 0.031 raw, 0.0004 calibrated |
| Thresholds on steps 361-384 only | Same rows as calibration | Avoids choosing on the rows used to calibrate. The thresholds' own results are still slightly optimistic, because they were picked on these rows |
| Limits: review at most 0.5%, block at most 0.1% (assumptions) | Cost alone | Cost alone reviews 15.8% of transactions (see below) |
| Built-in LightGBM SHAP (`pred_contrib`) | shap library | Same TreeSHAP idea, no new package |
| Calibration class imported by name from the command line | Class defined in the script | Found by checking: the saved model could not be loaded elsewhere. Fixed and covered by a test that runs the command in a separate process |
| `pick` and `top_reasons` written by Claude | Written by Neel | Neel asked for it and deferred the explain-back (no time). Not yet explained back; revisit before interviews |

(Superseded: these numbers still included hour. See the no-hour results below.)

### Results: steps 361-384, full data (252 frauds in 375,594 rows; PR-AUC 0.547)

| Policy | Frauds caught | Missed | Normal rows blocked | Normal rows reviewed | Cost |
|---|---|---|---|---|---|
| Rule, or allow everything | 0 | 252 | 0 | 0 | 335.6 million |
| With limits (block 0.0909, review 0.0207) | 183 (72.6%) | 69 | 163 | 1,831 | 18.2 million |
| No limits (block 0.613, review 0.00004) | 250 (99.2%) | 2 | 0 | 59,042 | 3.1 million |

- With limits: 138 blocked frauds and 45 reviewed. Block precision 0.46. Recall: TRANSFER 0.87, CASH_OUT 0.58.
- Without limits the cheapest policy reviews 59,222 of 375,594 rows (15.8%), because PaySim fraud amounts dwarf the example costs.
- Costs are the plan's examples on simulated amounts, not a real bank's. "Rs" is a label, not a converted amount.

### SHAP and artefact check
- Mean absolute SHAP: type 2.80, share of balance sent 1.11, payee received count 0.78, empties sender 0.56, amount 0.44, sender balance zero 0.23, hour 0.21, payee new senders 0.16.
- Retrained without each group (validation PR-AUC, 100 bootstrap rounds): all features 0.536; without type 0.389; without amount 0.349; without share group 0.458; without payee history 0.459; **without hour 0.258**.
- Hour matters more than SHAP suggests. Likely an artefact: frauds come at a steady rate all day while normal traffic collapses at night, so a night hour alone is a strong sign of fraud (hour 4: 14 of 72 rows in phase 1). It is known before the transaction, so it is legal, but it may not hold in real data.
- Ablations ran in a scratch script, not in the repo, and nothing was saved.

### Decision (Neel): hour is left out of the main set
- Alternative: keep it and report the gap.
- Why: removing hour cut validation PR-AUC from 0.536 to 0.258, so most of the score came from
  the simulator's timing. Hour is known before the transaction, but the steady fraud against
  falling night traffic is an artefact. `use_hour: true` remains for the comparison only.
- PLAN.md section 7 updated to match.

### Tuning without hour (trial 5 of 20, three folds)
Mean fold PR-AUC 0.280 against 0.272 for the settings tuned with hour. Small gain.
Trial 11 repeated trial 1, so 19 distinct settings were tried.
Final: 300 trees, learning rate 0.02, 127 leaves, 200 rows per leaf, subsample 0.85,
column sample 0.8, reg_lambda 10.

### Comparison without hour: full data, validation steps 337-384 (502 frauds, 776,876 rows)

| Model | Imbalance | PR-AUC | 95% range |
|---|---|---|---|
| LightGBM | none | 0.268 | 0.228 to 0.304 |
| LightGBM | class weights | 0.265 | 0.226 to 0.300 |
| LightGBM | SMOTENC | 0.258 | 0.219 to 0.297 |
| LightGBM | undersample | 0.250 | 0.211 to 0.284 |
| Random forest | class weights | 0.233 | 0.197 to 0.269 |
| Logistic regression | class weights | 0.018 | 0.015 to 0.022 |
| Rule | - | 0.001 | 0.001 to 0.001 |
| Report only: with hour | class weights | 0.514 | 0.477 to 0.561 |
| Report only: share uncapped | class weights | 0.929 | 0.912 to 0.944 |
| Report only: balance errors | class weights | 1.000 | 1.000 to 1.000 |

- All four LightGBM treatments are tied, including none. Class weights stay (Neel's choice).
- LightGBM's range overlaps random forest's, so the clear win seen with hour does not hold.
- The gap to uncapped share (0.929) shows the cap still matters most.

### Final model (run f38bf10eb24b49a9b558c5de750e7567): steps 361-384, full data
252 frauds in 375,594 rows, PR-AUC 0.276, recall at 90% precision 0.190.

| Policy | Frauds caught | Missed | Normal rows blocked | Normal rows reviewed | Cost |
|---|---|---|---|---|---|
| Rule, or allow everything | 0 | 252 | 0 | 0 | 335.6 million |
| With limits (block 0.199, review 0.0274) | 150 (59.5%) | 102 | 0 | 1,706 | 36.4 million |
| No limits (block 0.199, review 0.00003) | 251 (99.6%) | 1 | 0 | 59,043 | 3.1 million |

- With limits: 43 frauds blocked, 107 reviewed. Recall CASH_OUT 0.39, TRANSFER 0.80.
- Calibration: raw scores predicted 30,184 frauds, calibrated 225, real 252. Brier 0.0479 raw, 0.00059 calibrated.
- Global SHAP (20,000 sampled rows): type 1.25, share 0.99, payee received count 0.32, amount 0.18,
  empties sender 0.14, zero-balance flag 0.11, payee new senders 0.07.
- All 43 blocked rows are fraud. They look like large CASH_OUTs that empty the account, so large
  amounts may be another simulator artefact. Not investigated. Calibration is also least reliable at the top.
- The thresholds were picked on these rows, so the costs are slightly optimistic.
- Example reasons: "transaction type is CASH_OUT", "sent 100% of balance", "amount is 6,513,532".

### Two bugs found and fixed
- Saved models could not be loaded by another program (see above).
- Global SHAP on all validation rows took more than 13 minutes with 127-leaf trees and was stopped.
  It now uses 20,000 sampled rows (`explain.global_rows`).

## Phase 5: serving

### Payee history is looked up by payee
- Alternative: scan all 4,784,775 stored rows per call (phase 4), or a live store such as Redis.
- Why: scanning took about 7.7 s per score, and again for the reasons. Grouping rows by payee at fit
  time gives the same numbers, tested against a slow loop. A live store is what production needs,
  but it is outside this plan.
- Evidence: after refitting (run 23e3d61268c04f199628535ad6938e02) all 52 metrics and 4 thresholds
  equal run f38bf10eb24b49a9b558c5de750e7567 exactly.

| Measured on this laptop | p50 | p95 |
|---|---|---|
| predict(), allowed (500 random validation rows) | 15 ms | 18 ms |
| predict(), with reasons (200 rows) | 60 ms | 66 ms |
| POST /score over HTTP, allowed (120 calls) | 21 ms | 26 ms |
| POST /score over HTTP, with reasons (180 calls) | 68 ms | 74 ms |

The first request after start-up takes about 1 s, because the payee index is built then.
Model load is about 1 s. Reasons compute the features a second time.

### Serving uses frozen history
- History ends at step 336 for the saved model, so payments after it do not count.
  The demo bundle also keeps validation rows for its example payees, so examples score exactly as
  in the validation results. Alternative: update history per request, which needs a data store.
- Accuracy for later steps will be lower than measured when history is missing. Phase 7 must supply it.

### FastAPI, not Flask
- Flask needs extra packages for validation and API docs. FastAPI checks types with pydantic and
  documents itself at /docs. uvicorn is the server that runs it.
- Inputs are only the six fields known before the transaction; any other field is rejected, as are
  numbers sent as text (the schema's rule: never repaired).
- Each batch row is scored alone, exactly as /score would. Rows in one batch do not affect each other.

### Streamlit, not React
- React needs a separate front-end and build. Streamlit is one Python file. It is less flexible.
- The app always uses the committed bundle, so it behaves the same here and online.
- Costs come from a table computed once by evaluate.decision_metrics, so cost is not calculated twice.

### Demo bundle: app/demo
- Full LightGBM model, history of the example payees only (2 MB against 73 MB).
- Examples are 20 validation rows (steps 361-384), 4 per mix of fraud or normal and decision.
  No normal row was blocked, so that mix has no example. PLAN.md section 16 says test transactions,
  but the test set is not touched before phase 8.
- The 20 examples are chosen to show every outcome, so they are not a fair sample: most real rows are allowed.
- app/requirements.txt holds only the app's packages (Streamlit looks beside the app first).
  Checked by running the app tests in a clean environment built from it.

### PlattCalibrated lives in predict.py
- Alternative: leave it in train.py. Then serving would import MLflow and imbalanced-learn.

### Found while checking
- The PR curve is a straight line from recall 0.22 to 0.30. This is real: 19 frauds share the
  score 0.0979 with many normal rows, so one cut-off takes all of them.
- Not done yet: deployment. It needs a GitHub repository and a Streamlit sign-in.
- TestClient warns that httpx is deprecated in favour of httpx2. Tests still pass; left as planned.

### Deployed: Streamlit Community Cloud
- Live demo: https://fraud-detector-bq8fthtrc3tasqbjxt2hhs.streamlit.app/
- Alternatives: Render free tier (512 MB, sleeps after 15 idle minutes), Hugging Face Spaces
  (needs a paid plan for app Spaces), or the laptop only (no link to share).
- Checked online: all three pages load; example 1 scores 0.0266% (allow) and example 16 scores
  37.4659% (block) with the same reasons as locally; the report shows 59.5% caught, 1,706 reviewed,
  cost 36.4 million, as in the validation results.
- Only CLAUDE.md, PLAN.md and LEARNING.md stay private: removed from the public history and ignored locally.

### Bigger demo bundle and random draws
- Choice: keep history for every payee in steps 361-384 (322,451 payees) and ship all 375,594 of
  those rows (`pool.parquet`) so visitors can draw any real transaction: Any, Fraud only or Flagged only.
- Alternatives: the 2 MB bundle with 20 payees (most typed or drawn payees looked new), more
  hand-picked examples (still curated), or every payee up to step 384 (85 MB, too heavy).
- Evidence: model file 23.3 MB, pool 9.3 MB; 200 random pool rows score exactly as exported.
  The running app used about 455 MB on this laptop; the free host allows 690 MB at least.
  `demo.history: examples` restores the small bundle if memory runs out.
- Fraud only and Flagged only overstate fraud (0.07% of rows); the page says so.
- The example box was confusing (it is a search over examples, not a field). It is now labelled
  optional, with a line saying to edit the fields to score your own transaction.
- Each re-export adds about 33 MB to git history, so export only when the model changes.

### Bug found online: a stale model after an update
- After pushing the bigger bundle, the live app scored drawn transactions with the old 2 MB model:
  one fraud showed 0.0234% online against 0.0533% exported. The old bundle gives exactly 0.0234%.
- Cause: `predict.current_run` cached the model for the life of the process. Streamlit updated the
  files without restarting, so the new pool was read but the old model stayed in memory.
- Fix: the cache key now includes the run id and the model file's write time and size
  (`registry.stamp`), so a changed file is read again. The app's caches use the same key.
  Alternative: reboot by hand after every update. The check costs about 0.2 ms per score.
- Tests: a replaced model file and a switched current run are both picked up; an unchanged file
  is not read again.

## Phase 6: engineering

### Lint: ruff
- Choice: ruff 0.17.6, default rules plus the 100-character line limit (`ruff.toml`).
  Alternative: flake8 with plugins (slower, several tools).
- Found 7 issues with default rules and 17 lines over 100 characters; all fixed.
  `ruff format` was applied once (97 lines in 14 files, layout only); all 170 tests still passed.
- `notebooks/` is not linted: its saved outputs came from exactly that code.

### Quality gate
- The committed demo model scores all 375,594 pool rows in about 3 s; CI fails if PR-AUC is below
  `quality.min_pr_auc` (0.25; real 0.2759) or if any score differs from the exported one.
- PLAN.md asks for a small fixture dataset. The pool is 9.3 MB but already committed, and it tests
  the model that is actually served. Training code is still checked on the made-up fixture
  (`quality.min_fixture_pr_auc`, 0.5).

### Structured logging: src/log.py
- Choice: Python's own logging with a JSON formatter, one object per line on standard error.
  Alternative: structlog or python-json-logger (another package for the same result).
- Events: api_started, model_loaded (with seconds), one `request` line per request (id, method,
  path, status, latency), request_failed with traceback, run_finished, final_saved, demo_exported.
- Each response carries X-Request-ID (the caller's if it is safe, else a new one); the prediction
  log records it. A crash returns {"errors": [...], "request_id": ...} with no internal detail.
- Bug found: the handler used setStream(), which flushes the previous stream; after a test closed
  that stream, logging failed. It now assigns the stream; a test covers it.

### Docker
- Choice: one image (`python:3.14-slim` + libgomp1 for LightGBM), serving packages only, non-root
  user, demo model chosen with FRAUD_MODEL_ROOT=app/demo. docker-compose runs the API and the app
  from it, on 127.0.0.1 only. Alternative: mount artifacts/ for the full model (not deployable).
- Kept after asking why: Streamlit Cloud and Render can run plain Python, but Docker gives the same
  environment everywhere, one-command start, portable hosting and a commonly asked-for skill.
- Measured: build 1 min 40 s on first run, image 1.18 GB, build context 33 MB. Both containers
  healthy; the blocked fraud scored 0.3747 and example 1 scored 0.0266%, as everywhere else.
- fastapi and uvicorn joined app/requirements.txt, which is now the one serving package list.

### CI: GitHub Actions
- Job 1: Ubuntu, Python 3.14, pinned packages, ruff check, pytest (with the gate).
  Job 2: build the image, start it and call /health once (a small addition to build-only).
  Alternative: Jenkins or CircleCI (separate setup; Actions is free for public repos).
- Before the first push, all tests passed in a fresh clone without data/ or artifacts/ (2 min 27 s).

## Phase 7: operate

### Live period
- Steps 409-720. Day 30 (steps 721-743) is left out: 272 rows in the full data, every one fraud,
  a simulator artefact (counted read-only before the plan). Test steps 385-408 stay unread.
- Live traffic is the 10% sample's payees (37,758 rows, 346 frauds) instead of all 375k rows:
  at 44 ms p50 per request (70 ms p95, full-history model) the full period would take hours.
  The sample keeps every row of its payees, so their payee counts are exact.

### Replay through the API, report from the log
- Choice: monitor.py sends each row to POST /score with request id live-<row number>, then reads
  the prediction log and joins labels by that id. Alternative: call predict() directly (faster,
  but would not test the service, its validation or its log).
- Features for the drift check are rebuilt one step at a time with the served model's builder.
  A test shows this equals the logged scores exactly, so the report sees what the service saw.

### Drift measure: PSI
- Choice: population stability index per feature and for the score, 10 quantile bins of the
  training values, duplicate cut points merged, one bin per value for categories and flags,
  shares floored at 0.0001. Limits: 0.1 watch, 0.25 alert (the usual banking reading).
- Alternatives: KS test (with tens of thousands of rows nearly every difference is
  "significant"), Jensen-Shannon or Wasserstein distance (sound, less common in banking).
- PSI sees inputs only. Labelled results per day are reported beside it; here labels exist at
  once, in a bank they arrive weeks later.

### Retraining: champion and challenger (src/retrain.py)
- Choice: train a candidate on newer steps, judge both models on the same later rows that neither
  learned from, each scored as the service scores it and with its own thresholds; promote only if
  PR-AUC is at least retrain.min_gain (0.01) higher and total cost is not higher.
  Alternative: retrain on a schedule and always replace (no proof the new model is better).
- PLAN.md said "the same test window". Approved change: the comparison uses live steps 649-720,
  because the test set stays untouched until phase 8. Windows are checked in code: none may share
  a step with the test set, calibration follows the fit, thresholds follow calibration.
- train.final and retrain share train.fit_and_pick (fit, calibrate, pick thresholds), so both
  build models the same way. A retrained run records its windows in its config; the monitor uses
  them as its reference, and the demo export refuses such a run (its split would give it rows it
  learned from).
- --dry-run compares without promoting; --demo copies the comparison into the app bundle.

### Monitoring page
- Reads monitoring.json and retrain.json from the committed bundle, so the live app needs no API.
- Shows the PSI table (sorted, status as text, never colour alone), training and live shares per
  bin for any chosen input, daily volume, fraud rate and share of frauds flagged as three charts
  (one axis each, not a dual-axis chart), decision shares, and the retrain comparison.
- Colours: the app's blue for live and orange #f47230 for training; checked with a palette
  validator (colour-blind separation passes; orange is below 3:1 contrast, so every chart has a
  table view).

### First drift report, frozen history (run 23e3d612, live steps 409-720)
- Stable: type 0.009, amount 0.004, share of balance 0.015, sender balance zero 0.012, empties
  sender 0.003, payee received count 0.056, score 0.034.
- Alert: payee_new_senders 3.287. Every live row has 0 (training: 58% zero). Two causes:
  - Real drift: live traffic is about ten times thinner. Even with complete history (checked on
    steps 625-648 with the retrained model), only 0.6% of live rows are above 0 (training: 42%).
  - Training-serving skew: the served model's payee history ends at its training data, so the
    24-step window never holds a stored payment and the last 0.6% become 0 as well.
  First guess, corrected by that check: "the skew alone causes it".
- What PSI did not flag: fraud rate rose from 0.081% (training) to 0.92% live (0.33%-3.27% a
  day). Inputs look the same, so the shift is in how many rows are fraud, which only labels show.
  Blocks rose from 0.019% to 0.143% of rows, reviews from 0.51% to 1.23%.
- Daily PR-AUC 0.31-0.75, higher on days with more fraud (PR-AUC rises with the base rate);
  share of frauds flagged 38%-66%.

### Retrain comparison, frozen history (dry run, candidate b4fdaa7a)
- Candidate: fitted on steps 1-384 and 409-600 (full data), calibrated on 601-624, thresholds on
  625-648; both models judged on 649-720 (80,838 rows, 776 frauds), as served, own thresholds.
  Training took 80 s.
- PR-AUC: current 0.503 (95% range 0.470-0.540), candidate 0.545 (0.510-0.581).
  Recall at 90% precision: 0.246 for both.
- Cost: current 125.5M (9.1% of allowing everything), candidate 692.8M (50.3%). Frauds flagged:
  58.1% against 17.1%. Rule (PR-AUC +0.01 and cost not higher): not met, not promoted.
- Why: the current model's thresholds came from a period with 0.08% fraud, so live it flags 1.56%
  of rows, three times the review capacity the costs assume (0.5% review, 0.1% block). The
  candidate's thresholds were set at that capacity on high-fraud days (2-3%) and flag 0.16% on the
  comparison days. The cost gap is about capacity and threshold fit, not ranking.
- First guess, wrong: fresh history while tuning but frozen when served. Checked: the candidate's
  threshold rows score identically both ways.
- The promotion rule did its job: a better-ranking model that would cost more under its own
  thresholds was not put live.

### Settled payee history while serving (approved contract change)
- Choice: a separate feed of payments that really happened. POST /history (up to max_batch rows,
  checked like /score) calls predict.remember(), which adds them to the served model's payee
  history (FeatureBuilder.add_history) and appends them to serving.history_path
  (logs/history.jsonl), read back when the model loads, so restarts and reloads keep them.
  Alternative: remember every scored transaction. Rejected: blocked payments never happened,
  test calls would count, and anyone could fake history to make a mule payee look established.
  Banks feed this from the payment ledger (a feature store).
- Scoring never changes history. Rows the model already learned from and rows sent twice are
  skipped; the strictly-earlier rule still decides what each row sees. One lock serialises adds.
- The Streamlit app never sets a history path, so the public demo stays read-only.
- Monitor: before the replay it reports steps 337-384 as settled (77,280 sample rows); test steps
  385-408 stay unread, so counts just after them are slightly low. During the replay each step's
  rows are scored first and reported after. The report rebuilds features with the same history;
  a test shows they give the logged scores exactly. A context manager adds history to a model
  only temporarily, so no model file is saved with it.
- Retrain: both models get their own history plus every settled payment before the comparison
  window, except test steps.

### Drift report with settled history (run 23e3d612, live steps 409-720)
- PSI before -> after: payee_new_senders 3.287 -> 2.152 (still alert: real drift, live traffic
  is thinner), payee_received_count 0.056 -> 0.008, score 0.034 -> 0.020; others unchanged.
- Daily PR-AUC rose on every day (day 17: 0.547 -> 0.600, day 22: 0.308 -> 0.345).
- 33.2% of live scores changed and 97 decisions: 96 reviews became allows (all normal rows) and
  one reviewed fraud became a block. The frauds flagged are the same, so recall per day is too.

### Retrain comparison with settled history (dry run, candidate dc3bd4ce)
- PR-AUC: current 0.543 (0.511-0.576), candidate 0.548 (0.512-0.583); gap 0.004, below
  min_gain 0.01. Cost: 125.5M against 692.8M; frauds flagged 58.1% against 17.1%. Not promoted.
- Most of the candidate's earlier lead (0.545 against 0.503) was its newer history, not a better
  model: given the same settled payments, the current model ranks almost as well.
- Still open: the review-capacity problem (thresholds picked at 0.08% fraud flag 1.56% of rows at
  1% fraud), which this change does not touch.

### Commands
- `python -m uvicorn src.api:app --port 8000 --no-access-log`: run the API locally for the replay
  (module:object to serve, the port, and no plain-text access lines next to our JSON ones).
- `python -m src.monitor --demo` (also `--limit N`, `--skip-replay`): replay, report, copy to app.
- `python -m src.retrain --dry-run --demo` (also `--data sample|full`): compare without promoting.
- `POST /history`: report settled payments; answers how many were new.

## Phase 8: ship

### Test set, scored once
- Choice: `python -m src.train --test` scores the current run (23e3d612) on steps 385-408 with its
  saved model and thresholds. Validation and test steps are scored as one block so payee history
  has no gap, as when validating; only test rows are judged. It writes
  artifacts/<run>/test_metrics.json and refuses if that file exists, so the test set cannot be
  looked at twice. Alternative: re-score every compared model on test (turns test into a second
  validation set; the model comparison stays on validation).
- Results (425,766 rows, 320 frauds, base rate 0.075%): PR-AUC 0.359 (95% range 0.308-0.414),
  recall at 90% precision 0.25; 67 blocked, all fraud; 1,999 reviewed (125 fraud, 1,874 normal);
  60% of frauds flagged (TRANSFER 76%, CASH_OUT 44%); cost 61.3M against 636.9M allowing
  everything; the rule caught 1 fraud (cost 632.0M). Calibration: 260 expected, 320 real.
  predict() latency 12.7 ms p50, 16.2 ms p95 over 1,000 test rows.
- Test PR-AUC (0.359) is above validation (0.276), but the ranges are wide with 320 frauds; it is
  not evidence of a better model. Blocked rows were again all fraud (see the large-amount note).

### API host: Render free plan
- Choice: Render free web service from the Dockerfile, described in render.yaml.
  Checked 2026-12-03: 512 MB RAM, 0.1 CPU, sleeps after 15 idle minutes (about a minute to wake),
  750 free hours a month (render.com/docs/free). The container used 276 MB.
- Alternative: Hugging Face Spaces (2 vCPU, 16 GB), rejected: Docker Spaces now need a paid PRO
  account for personal users (huggingface.co/docs/hub/en/spaces-overview).
- The Dockerfile now reads PORT (Render sets it), default 8000; checked with PORT=9000 in Docker.
- Deployed: https://upi-fraud-api-i4tq.onrender.com (blueprint applied by Neel). Checked online:
  /health answers with run 23e3d612; /docs loads; a CASH_OUT of 181 that empties the balance
  scores 0.02812004225177553 (review), exactly as locally, with the same three reasons; a bad
  type and a negative amount get 422 naming both fields; POST /history answers 403.
- Latency on 0.1 CPU: allowed payments 13 ms (up to 85 ms), flagged ones with SHAP reasons
  232-315 ms; the first flagged call after start-up took 1,320 ms.

### Public API is read-only
- FRAUD_HISTORY_PATH set but empty switches history off: POST /history answers 403. Otherwise
  anyone could post fake settled payments and make a mule payee look established.
  Locally and in docker-compose history stays on.

### README and model card
- README: problem, live links, test results, validation comparison, architecture diagram
  (Mermaid, drawn by GitHub), how to run, API, deployment, layout, limitations.
- MODEL_CARD.md: model, intended use (not for real decisions), data, features, test metrics,
  monitoring results, known weaknesses (artefacts, review capacity, history gap, few signals,
  example costs, label delay), ethical considerations.

## Phase 9: project guide

### docs/PROJECT_GUIDE.md and .docx (private)
- Kept on Neel's machine only, as a personal study guide: docs/ is excluded from git like
  CLAUDE.md, PLAN.md and LEARNING.md. Alternative: publish it in the repository.
- Choice: one Markdown guide in ten parts (problem, end to end, concepts, tools, results,
  decisions, limitations, interview practice, check your understanding, glossary), exported to
  Word. Alternative: a Word document written by hand (no diff in git, two copies drift apart).
- Every number was checked against DECISIONS.md, the saved metrics.json, thresholds.json and
  test_metrics.json; numbers not found literally were only section numbers and roundings.
- The deferred explain-backs (`threshold.pick`, `explain.top_reasons`,
  `FeatureBuilder.add_history`) are Part 9, as questions with written answers.

### Export: python-docx, not pandoc
- python-docx, installed into .venv only for the export (not in requirements.txt: nothing that
  runs the app or API needs it). The converter script stays outside the repo.
- Alternative: pandoc (better Markdown support, but a separate program to install). The guide
  uses only headings, paragraphs, lists, tables, one image and inline code, which a short script
  handles. Checked by opening the result in Word and reading it as PDF: 16 tables, the diagram,
  no leftover Markdown.

### Diagram: a PNG drawn with matplotlib
- docs/architecture.png, three lanes (training, serving, monitoring).
- Alternative: Mermaid, as in the README. GitHub draws Mermaid, but Word does not, so the guide
  needs an image. Matplotlib was already a dependency.
