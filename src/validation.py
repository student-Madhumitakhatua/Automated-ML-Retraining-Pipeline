"""Schema and data quality validation guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_BOUNDS,
    NUMERIC_FEATURES,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    PipelineConfig,
)


class DataValidationError(ValueError):
    """Raised when input data fails schema or quality checks."""


@dataclass
class ValidationReport:
    """Summary of validation checks executed on a dataset."""

    row_count: int
    column_count: int
    null_ratios: dict[str, float]
    duplicate_rows: int
    class_distribution: dict[str, int]
    minority_class_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": self.row_count,
            "column_count": self.column_count,
            "null_ratios": {k: round(v, 4) for k, v in self.null_ratios.items()},
            "duplicate_rows": self.duplicate_rows,
            "class_distribution": self.class_distribution,
            "minority_class_ratio": round(self.minority_class_ratio, 4),
        }


def validate_dataframe(
    df: pd.DataFrame,
    config: PipelineConfig,
    *,
    is_batch: bool = False,
    min_rows_override: int | None = None,
) -> ValidationReport:
    """Validate dataset schema, nulls, numeric integrity, and target distribution.

    Raises:
        DataValidationError: If any critical data quality constraint fails.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise DataValidationError("Input dataset is not a valid pandas DataFrame.")

    if df.empty or len(df) == 0:
        raise DataValidationError("Dataset is empty (0 rows).")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DataValidationError(
            f"Missing required column(s): {missing_cols}. Found columns: {list(df.columns)}"
        )

    min_rows = min_rows_override if min_rows_override is not None else (10 if is_batch else config.min_rows_required)
    if len(df) < min_rows:
        raise DataValidationError(
            f"Insufficient row count: got {len(df)}, minimum required is {min_rows}."
        )

    # Null ratio checks across required columns
    null_ratios: dict[str, float] = {}
    excessive_null_cols: list[str] = []
    for col in REQUIRED_COLUMNS:
        ratio = float(df[col].isna().mean())
        null_ratios[col] = ratio
        if ratio > config.max_null_ratio:
            excessive_null_cols.append(f"{col}={ratio:.1%}")

    if excessive_null_cols:
        raise DataValidationError(
            f"Null ratio exceeded threshold ({config.max_null_ratio:.0%}) in column(s): "
            + ", ".join(excessive_null_cols)
        )

    # Numeric coercion and range checks
    for col in NUMERIC_FEATURES:
        original_non_null = df[col].notna().sum()
        coerced = pd.to_numeric(df[col], errors="coerce")
        if original_non_null > 0:
            unparseable_count = int(coerced.isna().sum() - df[col].isna().sum())
            unparseable_ratio = unparseable_count / float(original_non_null)
            if unparseable_ratio > config.max_unparseable_ratio:
                raise DataValidationError(
                    f"Column '{col}' has {unparseable_count} unparseable non-numeric value(s) "
                    f"({unparseable_ratio:.1%}, max allowed {config.max_unparseable_ratio:.0%})."
                )
        finite_values = coerced.dropna()
        if not np.isfinite(finite_values.to_numpy(dtype=float)).all():
            raise DataValidationError(f"Column '{col}' contains infinite values.")

        low, high = NUMERIC_BOUNDS[col]
        out_of_bounds = ((finite_values < low) | (finite_values > high)).sum()
        if out_of_bounds > 0:
            out_ratio = out_of_bounds / max(len(finite_values), 1)
            if out_ratio > config.max_unparseable_ratio:
                raise DataValidationError(
                    f"Column '{col}' has {int(out_of_bounds)} value(s) outside bounds [{low}, {high}] "
                    f"({out_ratio:.1%})."
                )

    # Categorical sanity check: must contain at least one non-empty string value
    for col in CATEGORICAL_FEATURES:
        non_null = df[col].dropna().astype(str).str.strip()
        if non_null.empty or (non_null == "").all():
            raise DataValidationError(f"Categorical column '{col}' contains no usable string values.")

    # Target column validation
    target_raw = df[TARGET_COLUMN]
    if target_raw.isna().any():
        target_null_ratio = float(target_raw.isna().mean())
        if target_null_ratio > 0.02:
            raise DataValidationError(
                f"Target column '{TARGET_COLUMN}' has {target_null_ratio:.1%} missing values (max 2%)."
            )

    target_numeric = pd.to_numeric(target_raw.dropna(), errors="coerce")
    if target_numeric.isna().any():
        raise DataValidationError(
            f"Target column '{TARGET_COLUMN}' contains non-numeric label(s)."
        )

    unique_labels = set(target_numeric.unique().tolist())
    valid_labels = {0.0, 1.0}
    invalid_labels = unique_labels - valid_labels
    if invalid_labels:
        raise DataValidationError(
            f"Target column '{TARGET_COLUMN}' contains invalid label(s): {sorted(invalid_labels)}. "
            "Expected binary labels {0, 1}."
        )

    if len(unique_labels) < 2:
        raise DataValidationError(
            f"Target column '{TARGET_COLUMN}' contains only a single class: {sorted(unique_labels)}."
        )

    counts = target_numeric.astype(int).value_counts().sort_index()
    class_distribution = {str(k): int(v) for k, v in counts.items()}
    minority_ratio = float(counts.min() / counts.sum())
    if not is_batch and minority_ratio < config.min_minority_class_ratio:
        raise DataValidationError(
            f"Severe class imbalance: minority class ratio is {minority_ratio:.1%}, "
            f"below minimum required {config.min_minority_class_ratio:.0%}."
        )

    duplicate_rows = int(df.duplicated(subset=["customer_id"]).sum())

    return ValidationReport(
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
        null_ratios=null_ratios,
        duplicate_rows=duplicate_rows,
        class_distribution=class_distribution,
        minority_class_ratio=minority_ratio,
    )
