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
| "Sender emptied" replaced by amount >= old balance | `newbalanceOrig == 0` | `newbalanceOrig` is known only after the transaction. PLAN.md section 7 still lists the old form |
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
