"""Durable pipeline run logging (SQLite + JSONL + rotating file log + optional MLflow)."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from src.config import PipelineConfig

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    duration_seconds REAL NOT NULL,
    status TEXT NOT NULL,
    trigger_source TEXT NOT NULL,
    stage_reached TEXT NOT NULL,
    data_source TEXT,
    rows_total INTEGER,
    rows_new_batch INTEGER,
    train_rows INTEGER,
    test_rows INTEGER,
    dataset_sha256 TEXT,
    model_family TEXT,
    model_version TEXT,
    promoted INTEGER NOT NULL,
    f1_score REAL,
    roc_auc REAL,
    precision_score REAL,
    recall_score REAL,
    accuracy REAL,
    log_loss REAL,
    incumbent_f1 REAL,
    incumbent_roc_auc REAL,
    gate_reason TEXT,
    artifact_sha256 TEXT,
    error_type TEXT,
    error_message TEXT,
    mlflow_run_id TEXT
);
"""


@dataclass
class RunRecord:
    """Durable record persisted for every pipeline execution (success, rejected, or failed)."""

    run_id: str
    started_at: str
    finished_at: str
    duration_seconds: float
    status: str  # PROMOTED | REJECTED | FAILED
    trigger_source: str
    stage_reached: str
    data_source: str | None = None
    rows_total: int | None = None
    rows_new_batch: int | None = None
    train_rows: int | None = None
    test_rows: int | None = None
    dataset_sha256: str | None = None
    model_family: str | None = None
    model_version: str | None = None
    promoted: bool = False
    f1_score: float | None = None
    roc_auc: float | None = None
    precision_score: float | None = None
    recall_score: float | None = None
    accuracy: float | None = None
    log_loss: float | None = None
    incumbent_f1: float | None = None
    incumbent_roc_auc: float | None = None
    gate_reason: str | None = None
    artifact_sha256: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    mlflow_run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": round(self.duration_seconds, 3),
            "status": self.status,
            "trigger_source": self.trigger_source,
            "stage_reached": self.stage_reached,
            "data_source": self.data_source,
            "rows_total": self.rows_total,
            "rows_new_batch": self.rows_new_batch,
            "train_rows": self.train_rows,
            "test_rows": self.test_rows,
            "dataset_sha256": self.dataset_sha256,
            "model_family": self.model_family,
            "model_version": self.model_version,
            "promoted": self.promoted,
            "f1_score": self.f1_score,
            "roc_auc": self.roc_auc,
            "precision_score": self.precision_score,
            "recall_score": self.recall_score,
            "accuracy": self.accuracy,
            "log_loss": self.log_loss,
            "incumbent_f1": self.incumbent_f1,
            "incumbent_roc_auc": self.incumbent_roc_auc,
            "gate_reason": self.gate_reason,
            "artifact_sha256": self.artifact_sha256,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "mlflow_run_id": self.mlflow_run_id,
        }


def close_logger(logger: logging.Logger) -> None:
    """Flush, close, and detach all handlers to prevent leaked file handles."""
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        finally:
            logger.removeHandler(handler)


def configure_logger(config: PipelineConfig) -> logging.Logger:
    """Create or retrieve a configured pipeline logger writing to console and rotating file."""
    config.ensure_directories()
    logger = logging.getLogger("ml_retraining_pipeline")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    close_logger(logger)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = RotatingFileHandler(
        config.text_log_path,
        maxBytes=2_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def init_db(db_path: Path) -> None:
    """Initialize SQLite tracking database table if missing."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute(CREATE_TABLE_SQL)


def record_run(record: RunRecord, config: PipelineConfig) -> None:
    """Persist run record to both SQLite database and append-only JSONL audit log."""
    init_db(config.db_path)
    payload = record.to_dict()

    columns = list(payload.keys())
    placeholders = ", ".join(["?"] * len(columns))
    values = [int(payload[c]) if c == "promoted" else payload[c] for c in columns]

    with closing(sqlite3.connect(config.db_path)) as conn:
        with conn:
            conn.execute(
                f"INSERT OR REPLACE INTO pipeline_runs ({', '.join(columns)}) VALUES ({placeholders})",
                values,
            )

    config.jsonl_log_path.parent.mkdir(parents=True, exist_ok=True)
    with config.jsonl_log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def fetch_recent_runs(db_path: Path, limit: int = 10) -> list[dict[str, Any]]:
    """Query the most recent pipeline runs ordered newest-first."""
    if not db_path.exists():
        return []
    init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM pipeline_runs ORDER BY started_at DESC, run_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def log_to_mlflow(
    record: RunRecord,
    config: PipelineConfig,
    logger: logging.Logger,
    *,
    hyperparameters: dict[str, Any] | None = None,
    cv_scores: dict[str, float] | None = None,
) -> str | None:
    """Optionally log run parameters, metrics, and tags to MLflow. Never breaks pipeline."""
    if not config.enable_mlflow:
        return None

    try:
        import mlflow
    except ImportError:
        logger.info("MLflow not installed; skipping MLflow logging (SQLite + JSONL remain active).")
        return None

    try:
        tracking_uri = config.mlflow_tracking_uri
        if not tracking_uri:
            mlruns_dir = (config.root_dir / "mlruns").resolve()
            mlruns_dir.mkdir(parents=True, exist_ok=True)
            tracking_uri = f"sqlite:///{(mlruns_dir / 'mlflow.db').as_posix()}"

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(config.mlflow_experiment_name)

        with mlflow.start_run(run_name=record.run_id) as run:
            params: dict[str, Any] = {
                "trigger_source": record.trigger_source,
                "data_source": record.data_source or "unknown",
                "model_family": record.model_family or "none",
                "rows_total": record.rows_total if record.rows_total is not None else -1,
                "rows_new_batch": record.rows_new_batch if record.rows_new_batch is not None else 0,
                "min_f1_score": config.min_f1_score,
                "min_roc_auc": config.min_roc_auc,
            }
            if hyperparameters:
                params.update({f"hp_{k}": v for k, v in hyperparameters.items()})
            mlflow.log_params({k: str(v) for k, v in params.items()})

            metrics: dict[str, float] = {"duration_seconds": float(record.duration_seconds)}
            for name in ("f1_score", "roc_auc", "precision_score", "recall_score", "accuracy", "log_loss"):
                val = getattr(record, name)
                if val is not None:
                    metrics[name] = float(val)
            if cv_scores:
                metrics.update({f"cv_f1_{k}": float(v) for k, v in cv_scores.items()})
            mlflow.log_metrics(metrics)

            mlflow.set_tags(
                {
                    "status": record.status,
                    "promoted": str(record.promoted),
                    "stage_reached": record.stage_reached,
                    "model_version": record.model_version or "none",
                    "gate_reason": (record.gate_reason or "")[:250],
                    "error_type": record.error_type or "",
                }
            )
            return str(run.info.run_id)
    except Exception as exc:
        logger.warning("MLflow logging failed softly (continuing): %s", exc)
        return None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
