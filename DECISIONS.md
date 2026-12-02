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
