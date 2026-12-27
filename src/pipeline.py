"""End-to-end automated ML retraining pipeline CLI.

Stages:
    1. ingest_and_validate  -> Load historical data + optional weekly batch, validate schema & quality
    2. preprocess           -> Clean, impute/encode/scale pipeline, stratified train/test split
    3. train                -> 5-fold stratified CV comparison across candidate model families
    4. evaluate             -> Compute held-out metrics & confusion matrix with finiteness checks
    5. quality_gate         -> Compare candidate against minimum floors & incumbent production model
    6. promote              -> Stage, smoke-test, backup incumbent, and atomically swap into production
    7. log_run              -> Persist outcome durably to SQLite, JSONL, rotating log, and MLflow
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.config import PipelineConfig
from src.data_ingestion import FailureSimulation, ingest_data
from src.evaluate import evaluate_model
from src.model_registry import load_incumbent_metadata, promote_model_safely
from src.preprocessing import prepare_train_test_split
from src.quality_gate import QualityGateDecision, evaluate_quality_gate
from src.tracking import RunRecord, close_logger, configure_logger, log_to_mlflow, record_run, utc_now_iso
from src.train import train_model


def _generate_run_id(trigger_source: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = os.urandom(2).hex()
    return f"run_{trigger_source}_{ts}_{suffix}"


def _write_github_step_summary(
    record: RunRecord,
    gate_decision: QualityGateDecision | None,
    cv_scores: dict[str, float] | None,
) -> None:
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return

    badge = {
        "PROMOTED": "PROMOTED",
        "REJECTED": "REJECTED (Quality Gate)",
        "FAILED": "FAILED (Production Safe)",
    }.get(record.status, record.status)

    lines = [
        f"## Weekly ML Retraining Run — `{badge}`",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Run ID | `{record.run_id}` |",
        f"| Trigger | `{record.trigger_source}` |",
        f"| Stage Reached | `{record.stage_reached}` |",
        f"| Duration | `{record.duration_seconds:.2f}s` |",
        f"| Data Source | `{record.data_source or 'n/a'}` |",
        f"| Total Rows / New Batch | `{record.rows_total}` / `+{record.rows_new_batch or 0}` |",
        f"| Model Family | `{record.model_family or 'n/a'}` |",
        f"| Promoted Version | `{record.model_version or 'none (incumbent retained)'}` |",
    ]

    if record.f1_score is not None and record.roc_auc is not None:
        lines.extend(
            [
                "",
                "### Evaluation Metrics (Candidate vs Incumbent)",
                "",
                "| Metric | Candidate | Incumbent |",
                "| --- | --- | --- |",
                f"| F1 Score | `{record.f1_score:.4f}` | `{f'{record.incumbent_f1:.4f}' if record.incumbent_f1 is not None else 'n/a (bootstrap)'}` |",
                f"| ROC-AUC | `{record.roc_auc:.4f}` | `{f'{record.incumbent_roc_auc:.4f}' if record.incumbent_roc_auc is not None else 'n/a (bootstrap)'}` |",
                f"| Precision | `{record.precision_score:.4f}` | — |",
                f"| Recall | `{record.recall_score:.4f}` | — |",
                f"| Accuracy | `{record.accuracy:.4f}` | — |",
                f"| Log Loss | `{record.log_loss:.4f}` | — |",
            ]
        )

    if cv_scores:
        lines.extend(["", "### 5-Fold CV F1 Scores", ""])
        for family, score in cv_scores.items():
            lines.append(f"- `{family}`: `{score:.4f}`")

    if gate_decision is not None:
        lines.extend(["", "### Quality Gate Checks", "", f"**Decision:** {gate_decision.reason}", ""])
        for check in gate_decision.checks:
            icon = "PASS" if check.passed else "FAIL"
            lines.append(f"- `[{icon}]` **{check.name}**: {check.detail}")

    if record.error_message:
        lines.extend(
            [
                "",
                "### Error Details",
                "",
                f"- **Type:** `{record.error_type}`",
                f"- **Message:** {record.error_message}",
                "- **Production Model:** Untouched / safe.",
            ]
        )

    lines.append("")
    try:
        with Path(summary_path).open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    except OSError:
        pass


def run_pipeline(
    config: PipelineConfig | None = None,
    *,
    trigger_source: str = "manual",
    data_path: Path | None = None,
    data_url: str | None = None,
    simulate_new_batch: bool = False,
    batch_size: int | None = None,
    batch_seed: int | None = None,
    simulate_failure: FailureSimulation = "none",
    persist_batch: bool = True,
    run_id: str | None = None,
) -> tuple[RunRecord, int]:
    """Execute the full automated retraining pipeline safely and log durably.

    Returns:
        Tuple of `(RunRecord, exit_code)` where:
            0 -> PROMOTED or safely REJECTED by quality gate
            1 -> FAILED (handled safely; production artifact untouched)
    """
    cfg = config or PipelineConfig()
    cfg.ensure_directories()
    logger = configure_logger(cfg)

    actual_run_id = run_id or _generate_run_id(trigger_source)
    started_at = utc_now_iso()
    timer_start = time.perf_counter()

    stage = "init"
    gate_decision: QualityGateDecision | None = None
    hyperparameters: dict[str, Any] | None = None
    cv_scores: dict[str, float] | None = None

    record = RunRecord(
        run_id=actual_run_id,
        started_at=started_at,
        finished_at=started_at,
        duration_seconds=0.0,
        status="FAILED",
        trigger_source=trigger_source,
        stage_reached=stage,
    )

    logger.info("=" * 72)
    logger.info("Starting ML retraining pipeline | run_id=%s | trigger=%s", actual_run_id, trigger_source)
    if simulate_failure != "none":
        logger.warning("Failure simulation active: %s", simulate_failure)

    exit_code = 1
    try:
        # Stage 1: Ingest & Validate
        stage = "ingest_and_validate"
        record.stage_reached = stage
        logger.info("[Stage 1/6] Ingesting and validating data...")
        ingestion = ingest_data(
            cfg,
            data_path=data_path,
            data_url=data_url,
            simulate_new_batch=simulate_new_batch,
            batch_size=batch_size,
            batch_seed=batch_seed,
            simulate_failure=simulate_failure,
            persist_batch=persist_batch,
        )
        record.data_source = ingestion.source_description
        record.rows_total = ingestion.rows_total
        record.rows_new_batch = ingestion.rows_new_batch
        record.dataset_sha256 = ingestion.dataset_sha256
        logger.info(
            "Data validated | source=%s | total_rows=%d | new_batch=%d | classes=%s",
            ingestion.source_description,
            ingestion.rows_total,
            ingestion.rows_new_batch,
            ingestion.validation_report.class_distribution,
        )

        # Stage 2: Preprocess & Split
        stage = "preprocess"
        record.stage_reached = stage
        logger.info("[Stage 2/6] Preprocessing features and splitting train/test...")
        prepared = prepare_train_test_split(ingestion.dataframe, cfg)
        record.train_rows = prepared.stats["train_rows"]
        record.test_rows = prepared.stats["test_rows"]
        logger.info(
            "Split ready | train=%d | test=%d | duplicates_removed=%d",
            prepared.stats["train_rows"],
            prepared.stats["test_rows"],
            prepared.stats["duplicates_removed"],
        )

        # Stage 3: Train & Cross-Validate Candidate Models
        stage = "train"
        record.stage_reached = stage
        logger.info("[Stage 3/6] Training candidate models with %d-fold stratified CV...", cfg.cv_folds)
        training = train_model(prepared, cfg)
        record.model_family = training.model_family
        hyperparameters = training.hyperparameters
        cv_scores = training.cv_scores
        logger.info("Winning model family: %s | CV F1 scores: %s", training.model_family, training.cv_scores)

        # Stage 4: Evaluate on Holdout Test Set
        stage = "evaluate"
        record.stage_reached = stage
        logger.info("[Stage 4/6] Evaluating winning model on held-out test set...")
        evaluation = evaluate_model(training.model, prepared.X_test, prepared.y_test)
        record.f1_score = evaluation.metrics["f1_score"]
        record.roc_auc = evaluation.metrics["roc_auc"]
        record.precision_score = evaluation.metrics["precision"]
        record.recall_score = evaluation.metrics["recall"]
        record.accuracy = evaluation.metrics["accuracy"]
        record.log_loss = evaluation.metrics["log_loss"]
        logger.info("Evaluation metrics: %s | confusion_matrix=%s", evaluation.metrics, evaluation.confusion_matrix)

        # Stage 5: Quality Gate
        stage = "quality_gate"
        record.stage_reached = stage
        logger.info("[Stage 5/6] Evaluating quality gate against floors and incumbent model...")
        incumbent_meta = load_incumbent_metadata(cfg)
        incumbent_metrics = incumbent_meta["metrics"] if incumbent_meta else None
        if incumbent_metrics:
            record.incumbent_f1 = float(incumbent_metrics["f1_score"])
            record.incumbent_roc_auc = float(incumbent_metrics["roc_auc"])

        gate_decision = evaluate_quality_gate(evaluation.metrics, incumbent_metrics, cfg)
        record.gate_reason = gate_decision.reason
        for check in gate_decision.checks:
            logger.info("  Gate [%s] %s: %s", "PASS" if check.passed else "FAIL", check.name, check.detail)

        # Stage 6: Atomic Promotion (only if approved)
        if gate_decision.approved:
            stage = "promote"
            record.stage_reached = stage
            logger.info("[Stage 6/6] Quality gate PASSED. Staging, verifying, and promoting model...")
            metadata_fields = {
                "run_id": actual_run_id,
                "trigger_source": trigger_source,
                "model_family": training.model_family,
                "hyperparameters": training.hyperparameters,
                "cv_scores": training.cv_scores,
                "metrics": evaluation.metrics,
                "confusion_matrix": evaluation.confusion_matrix,
                "data": {
                    "source": ingestion.source_description,
                    "rows_total": ingestion.rows_total,
                    "rows_new_batch": ingestion.rows_new_batch,
                    "train_rows": prepared.stats["train_rows"],
                    "test_rows": prepared.stats["test_rows"],
                    "dataset_sha256": ingestion.dataset_sha256,
                },
                "quality_gate": gate_decision.to_dict(),
            }
            promotion = promote_model_safely(training.model, prepared.X_test, metadata_fields, cfg)
            record.promoted = True
            record.model_version = promotion.version
            record.artifact_sha256 = promotion.artifact_sha256
            record.status = "PROMOTED"
            stage = "completed"
            record.stage_reached = stage
            logger.info(
                "Model promoted | version=%s | sha256=%s... | archived_prev=%s",
                promotion.version,
                promotion.artifact_sha256[:12],
                promotion.archived_previous_version or "none",
            )
            exit_code = 0
        else:
            record.promoted = False
            record.status = "REJECTED"
            stage = "completed_rejected"
            record.stage_reached = stage
            logger.warning("Model REJECTED by quality gate. Production artifact preserved untouched.")
            logger.warning("Reason: %s", gate_decision.reason)
            exit_code = 0

    except Exception as exc:
        record.status = "FAILED"
        record.promoted = False
        record.error_type = type(exc).__name__
        record.error_message = str(exc)
        exit_code = 1
        logger.error("Pipeline FAILED at stage '%s' | %s: %s", stage, record.error_type, record.error_message)
        logger.error("Production model artifact remains untouched.")
        logger.debug("Traceback:\n%s", traceback.format_exc())

    finally:
        record.finished_at = utc_now_iso()
        record.duration_seconds = round(time.perf_counter() - timer_start, 3)

        # Log to MLflow (optional, soft-fail)
        mlflow_id = log_to_mlflow(
            record,
            cfg,
            logger,
            hyperparameters=hyperparameters,
            cv_scores=cv_scores,
        )
        record.mlflow_run_id = mlflow_id

        # Persist durably to SQLite + JSONL
        try:
            record_run(record, cfg)
            logger.info(
                "Run logged durably | status=%s | duration=%.2fs | db=%s | jsonl=%s",
                record.status,
                record.duration_seconds,
                cfg.db_path.name,
                cfg.jsonl_log_path.name,
            )
        except Exception as log_exc:
            logger.critical("Failed to persist run record to durable storage: %s", log_exc)

        _write_github_step_summary(record, gate_decision, cv_scores)
        logger.info("=" * 72)
        close_logger(logger)

    return record, exit_code


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated Weekly ML Retraining Pipeline with Quality Gate & Durable Logging"
    )
    parser.add_argument(
        "--trigger",
        default="manual",
        choices=["manual", "scheduled", "ci", "failure_test"],
        help="Execution trigger label stored in run logs.",
    )
    parser.add_argument("--data-path", type=Path, default=None, help="Explicit local CSV dataset path.")
    parser.add_argument("--data-url", type=str, default=None, help="HTTP/HTTPS URL for a new batch CSV.")
    parser.add_argument(
        "--simulate-new-batch",
        action="store_true",
        help="Generate and validate a simulated weekly incoming batch before training.",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Row count for simulated weekly batch.")
    parser.add_argument("--batch-seed", type=int, default=None, help="Deterministic seed for simulated batch.")
    parser.add_argument(
        "--simulate-failure",
        default="none",
        choices=["none", "corrupt_data", "missing_columns", "empty_data", "high_nulls", "bad_labels", "regression"],
        help="Inject a failure mode to verify safe error handling or quality gate rejection.",
    )
    parser.add_argument(
        "--no-persist-batch",
        action="store_true",
        help="Do not append simulated/fetched batch rows into data/raw/customers.csv.",
    )
    parser.add_argument("--min-f1", type=float, default=None, help="Override minimum F1 floor.")
    parser.add_argument("--min-roc-auc", type=float, default=None, help="Override minimum ROC-AUC floor.")
    parser.add_argument(
        "--min-f1-delta",
        type=float,
        default=None,
        help="Override minimum F1 delta required vs incumbent (default 0.0 = non-regression).",
    )
    parser.add_argument(
        "--max-roc-auc-drop",
        type=float,
        default=None,
        help="Override max allowed ROC-AUC drop vs incumbent (default 0.01).",
    )
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking for this run.")
    parser.add_argument(
        "--fail-on-reject",
        action="store_true",
        help="Exit with code 2 when the quality gate rejects promotion (default exit 0).",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Custom run ID override.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = PipelineConfig()
    if args.min_f1 is not None:
        cfg.min_f1_score = args.min_f1
    if args.min_roc_auc is not None:
        cfg.min_roc_auc = args.min_roc_auc
    if args.min_f1_delta is not None:
        cfg.min_f1_delta = args.min_f1_delta
    if args.max_roc_auc_drop is not None:
        cfg.max_roc_auc_drop = args.max_roc_auc_drop
    if args.no_mlflow:
        cfg.enable_mlflow = False

    record, exit_code = run_pipeline(
        cfg,
        trigger_source=args.trigger,
        data_path=args.data_path,
        data_url=args.data_url,
        simulate_new_batch=args.simulate_new_batch,
        batch_size=args.batch_size,
        batch_seed=args.batch_seed,
        simulate_failure=args.simulate_failure,
        persist_batch=not args.no_persist_batch,
        run_id=args.run_id,
    )

    if record.status == "REJECTED" and args.fail_on_reject:
        return 2
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
