"""Centralized configuration for the automated weekly ML retraining pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass
class PipelineConfig:
    """Typed configuration for every stage of the retraining pipeline."""

    # Paths
    root_dir: Path = PROJECT_ROOT
    raw_data_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "raw" / "customers.csv")
    incoming_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "incoming")
    production_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "models" / "production")
    staging_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "models" / "staging")
    archive_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "models" / "archive")
    logs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")
    mlflow_tracking_uri: str | None = field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI")
    )

    # Model & Experiment settings
    model_name: str = "customer_churn_classifier"
    mlflow_experiment_name: str = "weekly_churn_retraining"
    enable_mlflow: bool = field(default_factory=lambda: _env_bool("ENABLE_MLFLOW", True))
    random_state: int = field(default_factory=lambda: _env_int("RANDOM_STATE", 42))
    test_size: float = field(default_factory=lambda: _env_float("TEST_SIZE", 0.2))
    cv_folds: int = field(default_factory=lambda: _env_int("CV_FOLDS", 5))

    # Data ingestion defaults
    seed_rows: int = 1200
    weekly_batch_size: int = 200
    max_dataset_rows: int = 10000

    # Data validation thresholds
    min_rows_required: int = 200
    max_null_ratio: float = 0.15
    min_minority_class_ratio: float = 0.08
    max_unparseable_ratio: float = 0.05

    # Quality gate thresholds
    min_f1_score: float = field(default_factory=lambda: _env_float("MIN_F1_SCORE", 0.65))
    min_roc_auc: float = field(default_factory=lambda: _env_float("MIN_ROC_AUC", 0.78))
    min_f1_delta: float = field(default_factory=lambda: _env_float("MIN_F1_DELTA", 0.0))
    max_roc_auc_drop: float = field(default_factory=lambda: _env_float("MAX_ROC_AUC_DROP", 0.01))

    # Archive retention
    max_archived_models: int = 10

    @property
    def db_path(self) -> Path:
        return self.logs_dir / "pipeline_runs.db"

    @property
    def jsonl_log_path(self) -> Path:
        return self.logs_dir / "pipeline_runs.jsonl"

    @property
    def text_log_path(self) -> Path:
        return self.logs_dir / "pipeline.log"

    @property
    def prod_model_path(self) -> Path:
        return self.production_dir / "model.joblib"

    @property
    def prod_metadata_path(self) -> Path:
        return self.production_dir / "metadata.json"

    def ensure_directories(self) -> None:
        """Create required pipeline directories if they do not exist."""
        for directory in (
            self.raw_data_path.parent,
            self.incoming_dir,
            self.production_dir,
            self.staging_dir,
            self.archive_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


# Feature schema shared across ingestion, validation, preprocessing, and smoke tests
TARGET_COLUMN = "churn"
ID_COLUMN = "customer_id"
TIMESTAMP_COLUMN = "ingested_at"

NUMERIC_FEATURES: list[str] = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "late_payments",
    "usage_gb",
]

CATEGORICAL_FEATURES: list[str] = [
    "contract_type",
    "internet_service",
    "payment_method",
    "paperless_billing",
]

FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS: list[str] = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]

ALLOWED_CATEGORIES: dict[str, set[str]] = {
    "contract_type": {"Month-to-month", "One year", "Two year"},
    "internet_service": {"Fiber optic", "DSL", "No"},
    "payment_method": {"Electronic check", "Mailed check", "Bank transfer", "Credit card"},
    "paperless_billing": {"Yes", "No"},
}

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "tenure_months": (0.0, 240.0),
    "monthly_charges": (0.0, 1000.0),
    "total_charges": (0.0, 250000.0),
    "support_tickets": (0.0, 100.0),
    "late_payments": (0.0, 100.0),
    "usage_gb": (0.0, 10000.0),
}
