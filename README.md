# Automated Weekly ML Retraining Pipeline (Customer Churn)

An end-to-end, production-style automated ML retraining pipeline that ingests fresh weekly data, validates schema and quality, preprocesses features, trains and compares candidate models via cross-validation, enforces a regression-blocking quality gate, atomically promotes approved artifacts, and logs every run durably — scheduled automatically via **GitHub Actions**.

---

## Architecture

```mermaid
flowchart LR
    A["Trigger<br/>Weekly Cron (Mon 06:00 UTC)<br/>or Manual Dispatch"] --> B["1. Ingest & Validate<br/>schema, nulls, bounds, labels"]
    B -->|Invalid data| F["Safe Failure Handler<br/>log error, prod untouched, exit 1"]
    B -->|Valid data| C["2. Preprocess & Split<br/>impute, scale, one-hot, stratify"]
    C --> D["3. Train & CV Select<br/>LogReg vs RF vs GradBoost"]
    D --> E["4. Evaluate (Holdout)<br/>F1, ROC-AUC, Precision, Recall"]
    E --> G{"5. Quality Gate<br/>Floors + Non-Regression"}
    G -->|Fail| R["REJECTED<br/>log decision, keep incumbent"]
    G -->|Pass| P["6. Atomic Promote<br/>stage, smoke-test, backup, swap"]
    P --> L["7. Durable Logging<br/>SQLite + JSONL + File + MLflow"]
    R --> L
    F --> L
```

### Key Guarantees

- **No silent corruption:** Incoming data is validated *before* mutating the baseline dataset (`data/raw/customers.csv`). Corrupt CSVs, missing columns, excessive nulls, invalid labels, or empty payloads abort safely.
- **No automatic regressions:** A candidate model is promoted **only** if it clears absolute minimum floors **and** does not regress against the currently deployed production model (`models/production/metadata.json`).
- **Atomic artifact promotion:** Approved candidates are serialized to `models/staging/`, reloaded from disk, and verified with a smoke inference check before backing up the incumbent to `models/archive/` and atomically swapping `models/production/model.joblib` via `os.replace()`.
- **Full audit trail:** Every run — `PROMOTED`, `REJECTED`, or `FAILED` — is recorded with timestamp, trigger source, stage reached, row counts, dataset SHA-256, evaluation metrics, gate checks, artifact SHA-256, and any error message.

---

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       ├── weekly_retrain.yml      # Weekly cron + manual workflow_dispatch
│       └── ci.yml                  # Automated unit/integration tests on push/PR
├── data/
│   ├── raw/customers.csv           # Cumulative validated dataset (auto-seeded)
│   └── incoming/                   # Timestamped validated weekly batches
├── logs/
│   ├── pipeline_runs.db            # Durable SQLite database (pipeline_runs table)
│   ├── pipeline_runs.jsonl         # Append-only structured JSON Lines run log
│   └── pipeline.log                # Rotating detailed execution log
├── models/
│   ├── production/
│   │   ├── model.joblib            # Currently deployed model artifact
│   │   └── metadata.json           # Version, metrics, SHA-256, gate audit
│   ├── archive/                    # Automatic backups of previous prod models
│   └── staging/                    # Ephemeral staging area (verified pre-swap)
├── scripts/
│   ├── inspect_runs.py             # Pretty-print prod model & SQLite run history
│   └── simulate_failure.py         # Run safe failure & regression demonstrations
├── src/
│   ├── config.py                   # Typed PipelineConfig, schema & env overrides
│   ├── validation.py               # Strict schema, null, range & target guards
│   ├── data_ingestion.py           # Seed data, URL/local/weekly batch ingestion
│   ├── preprocessing.py            # Cleaning, ColumnTransformer, stratified split
│   ├── train.py                    # 5-fold CV selection across 3 model families
│   ├── evaluate.py                 # Holdout metrics & numerical sanity checks
│   ├── quality_gate.py             # Minimum floor + non-regression gate logic
│   ├── model_registry.py           # Staging, smoke test, backup, atomic swap
│   ├── tracking.py                 # SQLite, JSONL, rotating log & MLflow tracker
│   └── pipeline.py                 # End-to-end orchestrator CLI
├── tests/
│   └── test_pipeline.py            # Unit & end-to-end integration tests
├── requirements.txt
└── README.md
```

---

## Weekly Schedule & GitHub Actions

The workflow [`.github/workflows/weekly_retrain.yml`](.github/workflows/weekly_retrain.yml) automates retraining on a weekly cadence:

- **Cron expression:** `0 6 * * 1` — runs automatically every **Monday at 06:00 UTC** (11:30 AM IST).
- **Manual trigger (`workflow_dispatch`):** Allows on-demand execution from the **Actions** tab with configurable inputs:
  - `simulate_new_batch` (`true` / `false`) — ingest a fresh weekly batch of synthetic customer records.
  - `simulate_failure` (`none`, `corrupt_data`, `missing_columns`, `empty_data`, `high_nulls`, `bad_labels`, `regression`) — safely verify error handling or quality gate rejection in CI.
  - `batch_size` (default `200`) — row count for the simulated weekly batch.
  - `data_url` — optional HTTPS CSV URL for fetching real arriving batches.
  - `min_f1` — optional override for the minimum F1 floor.
  - `commit_changes` (`true` / `false`) — commit updated artifacts and durable logs back to the branch (automatically skipped during failure simulation runs).
- **Step Summary:** Every run appends a formatted Markdown report (status badge, candidate vs incumbent metrics table, CV scores, quality gate check results, and error diagnostics) to `$GITHUB_STEP_SUMMARY`.
- **Artifacts:** Logs (`pipeline_runs.db`, `pipeline_runs.jsonl`, `pipeline.log`), `models/production/`, and `mlruns/` are uploaded with `if: always()` and retained for 30 days.
- **Auto-commit:** On successful scheduled/manual runs (not failure tests), updated `data/raw/`, `data/incoming/`, `models/production/`, `models/archive/`, `logs/pipeline_runs.db`, and `logs/pipeline_runs.jsonl` are committed back with `[skip ci]` to prevent CI loops.

A companion CI workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs the test suite on pushes and pull requests affecting source code.

---

## Quality Gate Rules

Implemented in [`src/quality_gate.py`](src/quality_gate.py). A candidate model must pass **all** checks before replacing production:

| Check | Default Threshold | Env Override | Applies When |
| --- | --- | --- | --- |
| `min_f1_floor` | `candidate_f1 >= 0.65` | `MIN_F1_SCORE` | Always |
| `min_roc_auc_floor` | `candidate_roc_auc >= 0.78` | `MIN_ROC_AUC` | Always |
| `non_regression_f1` | `candidate_f1 >= incumbent_f1 + 0.0` | `MIN_F1_DELTA` | Incumbent exists |
| `non_regression_roc_auc` | `candidate_roc_auc >= incumbent_roc_auc - 0.01` | `MAX_ROC_AUC_DROP` | Incumbent exists |

- **First run (bootstrap):** Only absolute minimum floors are checked.
- **Rejected run:** Logs `status=REJECTED`, `promoted=false`, preserves the incumbent artifact untouched, and exits with code `0` (use `--fail-on-reject` to exit with code `2`).
- **Hard failure (e.g., corrupt data):** Logs `status=FAILED`, `promoted=false`, records stage and exception details, preserves the incumbent artifact untouched, and exits with code `1`.

---

## Quickstart & Manual Execution

### 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Pipeline Manually (Bootstrap / Weekly Batch)

```bash
# First run: seeds data/raw/customers.csv (1,200 rows) and bootstraps the production model
python -m src.pipeline --trigger manual

# Subsequent run: ingests a fresh weekly batch (+200 rows), retrains, gates & promotes
python -m src.pipeline --trigger manual --simulate-new-batch --batch-size 200

# Optional: ingest from a remote CSV URL or local CSV file
python -m src.pipeline --trigger manual --data-url https://example.com/weekly_batch.csv
python -m src.pipeline --trigger manual --data-path path/to/custom_dataset.csv

# Optional: disable MLflow logging (SQLite + JSONL logging remain active)
python -m src.pipeline --trigger manual --no-mlflow
```

### 3. Inspect Production Model & Run History

```bash
python scripts/inspect_runs.py --limit 15
```

You can also query the SQLite database directly:

```bash
python -c "import sqlite3; c=sqlite3.connect('logs/pipeline_runs.db'); print('\n'.join(map(str, c.execute('SELECT run_id, status, rows_total, f1_score, roc_auc, promoted FROM pipeline_runs ORDER BY started_at DESC').fetchall())))"
```

### 4. Simulate Failure Cases & Regression Gate

Verify that bad inputs fail cleanly and degraded models are blocked without altering `models/production/model.joblib`:

```bash
# Run all 5 safety scenarios and verify SHA-256 of the production artifact is unchanged
python scripts/simulate_failure.py --scenario all

# Or trigger an individual scenario directly via the main CLI
python -m src.pipeline --trigger failure_test --simulate-failure corrupt_data --no-persist-batch
python -m src.pipeline --trigger failure_test --simulate-failure missing_columns --no-persist-batch
python -m src.pipeline --trigger failure_test --simulate-failure high_nulls --no-persist-batch
python -m src.pipeline --trigger failure_test --simulate-failure bad_labels --no-persist-batch
python -m src.pipeline --trigger failure_test --simulate-failure regression --no-persist-batch
```

### 5. Run the Automated Test Suite

```bash
python -m unittest discover -s tests -v
```

### 6. Trigger Manually on GitHub Actions

1. Push this repository to GitHub (make sure it is **public** if submitting a link).
2. Open the **Actions** tab → **Weekly ML Retraining Pipeline**.
3. Click **Run workflow** → choose inputs (leave `simulate_failure` as `none` for a normal run) → **Run workflow**.
4. Confirm the workflow succeeds, inspect the **Summary** tab for metrics and quality gate checks, and verify the uploaded artifact.
5. Repeat with `simulate_failure` set to `corrupt_data` or `regression` to demonstrate safe failure handling in GitHub Actions.

---

## Durable Logging & Optional MLflow UI

Every run writes to three durable local sinks (plus MLflow when installed):

1. **SQLite (`logs/pipeline_runs.db`)** — queryable `pipeline_runs` table capturing status, timings, row counts, data hash, model family, metrics, incumbent comparison, gate reason, error info, and MLflow run ID.
2. **JSON Lines (`logs/pipeline_runs.jsonl`)** — append-only structured audit log ideal for version control and downstream ingestion.
3. **Rotating text log (`logs/pipeline.log`)** — human-readable stage-by-stage logs (2 MB max, 3 backups).
4. **MLflow (`mlruns/mlflow.db`)** — automatically logs parameters, CV scores, evaluation metrics, and gate tags when `mlflow` / `mlflow-skinny` is installed. To browse locally:
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
   ```

---

## Configuration Reference

All defaults live in [`src/config.py`](src/config.py) and can be overridden via environment variables or CLI flags:

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `MIN_F1_SCORE` | `0.65` | Absolute minimum holdout F1 required for promotion |
| `MIN_ROC_AUC` | `0.78` | Absolute minimum holdout ROC-AUC required for promotion |
| `MIN_F1_DELTA` | `0.0` | Minimum F1 improvement over incumbent (`0.0` = non-regression) |
| `MAX_ROC_AUC_DROP` | `0.01` | Maximum tolerable ROC-AUC drop vs incumbent |
| `ENABLE_MLFLOW` | `true` | Toggle MLflow experiment tracking |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlruns/mlflow.db` | Custom MLflow tracking server URI |
| `CV_FOLDS` | `5` | Number of stratified CV folds during candidate selection |
| `TEST_SIZE` | `0.2` | Holdout evaluation split fraction |
| `RANDOM_STATE` | `42` | Reproducibility seed |

---

## Verified Local Run Summary

Results from running the bootstrap, weekly batch, and 5 failure/regression simulations locally (stored in `logs/pipeline_runs.db` and `logs/pipeline_runs.jsonl`):

| Scenario / Trigger | Rows / New Batch | F1 Score | ROC-AUC | Outcome | Prod Artifact |
| --- | --- | --- | --- | --- | --- |
| `manual` (bootstrap) | `1200` / `+0` | `0.7230` | `0.8394` | `PROMOTED` | Promoted `v20261227_055539` |
| `scheduled` (weekly batch) | `1400` / `+200` | `0.7634` | `0.8752` | `PROMOTED` | Archived prev, promoted `v20261227_055604` |
| `corrupt_data` | — | — | — | `FAILED` | Untouched (SHA-256 unchanged) |
| `missing_columns` | — | — | — | `FAILED` | Untouched (SHA-256 unchanged) |
| `high_nulls` | — | — | — | `FAILED` | Untouched (SHA-256 unchanged) |
| `bad_labels` | — | — | — | `FAILED` | Untouched (SHA-256 unchanged) |
| `regression` (noisy labels) | `1400` / `+0` | `0.5442` | `0.5220` | `REJECTED` | Untouched (SHA-256 unchanged) |

