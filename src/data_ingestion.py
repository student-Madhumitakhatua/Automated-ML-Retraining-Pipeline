"""Data ingestion, synthetic weekly batch stream, and atomic dataset merging."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd

from src.config import ID_COLUMN, TARGET_COLUMN, TIMESTAMP_COLUMN, PipelineConfig
from src.validation import DataValidationError, ValidationReport, validate_dataframe

FailureSimulation = Literal[
    "none",
    "corrupt_data",
    "missing_columns",
    "empty_data",
    "high_nulls",
    "bad_labels",
    "regression",
]


@dataclass
class IngestionResult:
    """Metadata and dataframe returned by the ingestion stage."""

    dataframe: pd.DataFrame
    dataset_sha256: str
    source_description: str
    rows_total: int
    rows_new_batch: int
    batch_file_path: str | None
    validation_report: ValidationReport
    batch_validation_report: ValidationReport | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".csv", dir=str(target_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def generate_customer_churn_batch(
    n_rows: int,
    seed: int,
    id_offset: int = 1,
    drift_strength: float = 0.0,
    label_noise: float = 0.0,
    corrupt_mode: FailureSimulation = "none",
) -> pd.DataFrame:
    """Generate a realistic customer churn batch with controllable drift/noise.

    Args:
        n_rows: Number of customer records to generate.
        seed: Deterministic random seed for reproducibility.
        id_offset: Starting integer index for customer IDs.
        drift_strength: Optional mild covariate shift simulating weekly data evolution.
        label_noise: Probability of flipping labels (used for regression gate testing).
        corrupt_mode: Optional failure mode injection for automated tests/demos.
    """
    rng = np.random.default_rng(seed)

    tenure_months = np.clip(rng.gamma(shape=2.6, scale=10.5, size=n_rows), 1, 72).round().astype(int)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.54, 0.25, 0.21],
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_rows,
        p=[0.46, 0.34, 0.20],
    )
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_rows,
        p=[0.35, 0.20, 0.23, 0.22],
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_rows, p=[0.62, 0.38])

    base_charge = np.where(
        internet_service == "Fiber optic",
        88.0,
        np.where(internet_service == "DSL", 56.0, 26.0),
    )
    monthly_charges = np.clip(
        base_charge + rng.normal(loc=drift_strength * 6.0, scale=11.5, size=n_rows),
        18.0,
        145.0,
    ).round(2)

    total_charges = np.clip(
        monthly_charges * tenure_months + rng.normal(0.0, 45.0, size=n_rows),
        18.0,
        12000.0,
    ).round(2)

    support_tickets = np.clip(
        rng.poisson(lam=np.where(contract_type == "Month-to-month", 2.2, 0.9) + drift_strength * 0.4, size=n_rows),
        0,
        12,
    ).astype(int)

    late_payments = np.clip(
        rng.poisson(lam=np.where(payment_method == "Electronic check", 1.5, 0.6), size=n_rows),
        0,
        10,
    ).astype(int)

    usage_gb = np.clip(
        np.where(
            internet_service == "Fiber optic",
            rng.normal(430, 120, size=n_rows),
            np.where(internet_service == "DSL", rng.normal(190, 65, size=n_rows), rng.normal(20, 12, size=n_rows)),
        ),
        1.0,
        1200.0,
    ).round(1)

    # Underlying churn logit with strong, realistic domain relationships
    logit = (
        -0.85
        - 0.055 * tenure_months
        + 0.032 * (monthly_charges - 60.0)
        + 0.68 * support_tickets
        + 0.55 * late_payments
        + np.where(contract_type == "Month-to-month", 1.15, np.where(contract_type == "One year", -0.35, -1.25))
        + np.where(internet_service == "Fiber optic", 0.55, np.where(internet_service == "No", -0.60, 0.0))
        + np.where(payment_method == "Electronic check", 0.45, -0.10)
        + np.where(paperless_billing == "Yes", 0.25, -0.15)
        - 0.0012 * usage_gb
        + rng.normal(0.0, 0.55, size=n_rows)
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n_rows) < probs).astype(int)

    if label_noise > 0.0:
        flip_mask = rng.random(n_rows) < label_noise
        churn = np.where(flip_mask, 1 - churn, churn)

    customer_ids = [f"CUST-{id_offset + i:06d}" for i in range(n_rows)]
    ingested_at = _utc_now_iso()

    df = pd.DataFrame(
        {
            ID_COLUMN: customer_ids,
            "tenure_months": tenure_months.astype(float),
            "monthly_charges": monthly_charges.astype(float),
            "total_charges": total_charges.astype(float),
            "support_tickets": support_tickets.astype(float),
            "late_payments": late_payments.astype(float),
            "usage_gb": usage_gb.astype(float),
            "contract_type": contract_type,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "paperless_billing": paperless_billing,
            TARGET_COLUMN: churn,
            TIMESTAMP_COLUMN: ingested_at,
        }
    )

    # Inject mild, realistic missingness (~1.5%) in a couple of numeric features
    for col in ("total_charges", "usage_gb"):
        missing_idx = rng.random(n_rows) < 0.015
        df.loc[missing_idx, col] = np.nan

    # Apply requested failure simulation
    if corrupt_mode == "missing_columns":
        df = df.drop(columns=["monthly_charges", "contract_type"])
    elif corrupt_mode == "empty_data":
        df = df.iloc[0:0].copy()
    elif corrupt_mode == "high_nulls":
        df.loc[df.index[: int(n_rows * 0.65)], "monthly_charges"] = np.nan
        df.loc[df.index[: int(n_rows * 0.65)], "tenure_months"] = np.nan
    elif corrupt_mode == "bad_labels":
        df[TARGET_COLUMN] = rng.choice(["yes", "maybe", 99], size=n_rows)
    elif corrupt_mode == "corrupt_data":
        df["monthly_charges"] = "CORRUPT_VALUE"
        df["tenure_months"] = -9999.0

    return df


def _read_csv_safely(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise DataValidationError(f"Data file does not exist: {path}")
    if path.stat().st_size == 0:
        raise DataValidationError(f"Data file is empty (0 bytes): {path}")
    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise DataValidationError(f"Failed to parse CSV file '{path}': {exc}") from exc


def _download_url_to_file(url: str, destination: Path, timeout: int = 30) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(url, timeout=timeout) as response:  # noqa: S310
            payload = response.read()
    except (URLError, OSError, TimeoutError) as exc:
        raise DataValidationError(f"Failed to fetch data from URL '{url}': {exc}") from exc

    if not payload or not payload.strip():
        raise DataValidationError(f"Downloaded payload from '{url}' is empty.")

    destination.write_bytes(payload)
    return destination


def _next_customer_offset(df: pd.DataFrame) -> int:
    if df.empty or ID_COLUMN not in df.columns:
        return 1
    extracted = df[ID_COLUMN].astype(str).str.extract(r"(\d+)$")[0]
    numeric = pd.to_numeric(extracted, errors="coerce").dropna()
    return int(numeric.max()) + 1 if not numeric.empty else len(df) + 1


def ensure_seed_dataset(config: PipelineConfig) -> Path:
    """Create the initial baseline dataset if it does not already exist."""
    config.ensure_directories()
    if not config.raw_data_path.exists():
        seed_df = generate_customer_churn_batch(
            n_rows=config.seed_rows,
            seed=config.random_state,
            id_offset=1,
            drift_strength=0.0,
        )
        _atomic_write_csv(seed_df, config.raw_data_path)
    return config.raw_data_path


def ingest_data(
    config: PipelineConfig,
    *,
    data_path: Path | None = None,
    data_url: str | None = None,
    simulate_new_batch: bool = False,
    batch_size: int | None = None,
    batch_seed: int | None = None,
    simulate_failure: FailureSimulation = "none",
    persist_batch: bool = True,
) -> IngestionResult:
    """Load base dataset, ingest optional new data batch, validate, and return combined data.

    Atomic guarantee: any incoming batch that fails validation is rejected BEFORE
    modifying `config.raw_data_path`.
    """
    config.ensure_directories()
    timestamp_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    rows_new_batch = 0
    batch_file_path: str | None = None
    batch_report: ValidationReport | None = None

    # Mode 1: Explicit local dataset override (replaces full input for this run)
    if data_path is not None:
        df = _read_csv_safely(data_path)
        report = validate_dataframe(df, config, is_batch=False)
        sha256 = compute_file_sha256(data_path)
        return IngestionResult(
            dataframe=df,
            dataset_sha256=sha256,
            source_description=f"local_file:{data_path}",
            rows_total=len(df),
            rows_new_batch=0,
            batch_file_path=str(data_path),
            validation_report=report,
        )

    # Ensure baseline dataset exists and passes validation
    base_path = ensure_seed_dataset(config)
    base_df = _read_csv_safely(base_path)
    base_report = validate_dataframe(base_df, config, is_batch=False)
    combined_df = base_df.copy()
    source_desc = f"base_dataset:{base_path.name}"

    # Mode 2: Fetch a fresh incoming batch from an HTTP/HTTPS URL
    if data_url:
        incoming_path = config.incoming_dir / f"batch_url_{timestamp_tag}.csv"
        try:
            _download_url_to_file(data_url, incoming_path)
            batch_df = _read_csv_safely(incoming_path)
            batch_report = validate_dataframe(batch_df, config, is_batch=True)
        except Exception:
            # Remove invalid downloaded file from incoming so it doesn't linger
            incoming_path.unlink(missing_ok=True)
            raise

        batch_file_path = str(incoming_path)
        rows_new_batch = len(batch_df)
        combined_df = pd.concat([base_df, batch_df], ignore_index=True)
        source_desc = f"url_batch:{data_url}"

    # Mode 3: Simulate arriving weekly batch (default for automated showcase)
    elif simulate_new_batch or simulate_failure != "none":
        effective_size = batch_size or config.weekly_batch_size
        effective_seed = batch_seed if batch_seed is not None else int(datetime.now(timezone.utc).timestamp()) % 100000
        offset = _next_customer_offset(base_df)

        if simulate_failure == "regression":
            # Generate a large noisy/inverted-label dataset that passes schema checks
            # but severely degrades model evaluation performance so the quality gate blocks it.
            bad_df = generate_customer_churn_batch(
                n_rows=max(len(base_df), config.seed_rows),
                seed=effective_seed,
                id_offset=1,
                label_noise=0.45,
                corrupt_mode="none",
            )
            report = validate_dataframe(bad_df, config, is_batch=False)
            sha256 = hashlib.sha256(bad_df.to_csv(index=False).encode("utf-8")).hexdigest()
            return IngestionResult(
                dataframe=bad_df,
                dataset_sha256=sha256,
                source_description="simulated_failure:regression_noisy_labels",
                rows_total=len(bad_df),
                rows_new_batch=0,
                batch_file_path=None,
                validation_report=report,
            )

        batch_df = generate_customer_churn_batch(
            n_rows=effective_size,
            seed=effective_seed,
            id_offset=offset,
            drift_strength=0.08,
            corrupt_mode=simulate_failure,
        )

        # Validate the incoming batch strictly before touching raw_data_path
        batch_report = validate_dataframe(batch_df, config, is_batch=True)
        rows_new_batch = len(batch_df)

        if persist_batch:
            incoming_path = config.incoming_dir / f"batch_{timestamp_tag}.csv"
            _atomic_write_csv(batch_df, incoming_path)
            batch_file_path = str(incoming_path)

        combined_df = pd.concat([base_df, batch_df], ignore_index=True)
        source_desc = f"simulated_weekly_batch:+{rows_new_batch}_rows"

    # Deduplicate on customer_id keeping latest record and apply rolling window cap
    if ID_COLUMN in combined_df.columns:
        combined_df = combined_df.drop_duplicates(subset=[ID_COLUMN], keep="last").reset_index(drop=True)
    if len(combined_df) > config.max_dataset_rows:
        combined_df = combined_df.iloc[-config.max_dataset_rows :].reset_index(drop=True)

    # Validate final merged dataset before persisting
    final_report = validate_dataframe(combined_df, config, is_batch=False)

    if persist_batch and rows_new_batch > 0 and simulate_failure == "none":
        _atomic_write_csv(combined_df, base_path)

    sha256 = compute_file_sha256(base_path) if (persist_batch or rows_new_batch == 0) else hashlib.sha256(
        combined_df.to_csv(index=False).encode("utf-8")
    ).hexdigest()

    return IngestionResult(
        dataframe=combined_df,
        dataset_sha256=sha256,
        source_description=source_desc,
        rows_total=len(combined_df),
        rows_new_batch=rows_new_batch,
        batch_file_path=batch_file_path,
        validation_report=final_report if rows_new_batch > 0 else base_report,
        batch_validation_report=batch_report,
    )
