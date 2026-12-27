"""Data cleaning, feature transformation, and stratified splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERIC_BOUNDS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    PipelineConfig,
)


@dataclass
class PreparedData:
    """Train/test splits and preprocessing diagnostics."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    stats: dict[str, Any]


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean types, clip extreme outliers, drop missing targets, and deduplicate."""
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Deduplicate by customer_id if present
    if ID_COLUMN in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=[ID_COLUMN], keep="last")
    duplicates_removed = initial_rows - len(cleaned)

    # Coerce numeric columns and clip to domain bounds
    for col in NUMERIC_FEATURES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        low, high = NUMERIC_BOUNDS[col]
        cleaned[col] = cleaned[col].clip(lower=low, upper=high)

    # Normalize categorical strings while preserving true NaNs for imputation
    for col in CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].where(
            cleaned[col].notna(),
            other=None,
        )
        cleaned[col] = cleaned[col].apply(
            lambda val: str(val).strip() if pd.notna(val) and str(val).strip() != "" else None
        )

    # Drop rows without valid binary target
    pre_target_rows = len(cleaned)
    cleaned[TARGET_COLUMN] = pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce")
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    invalid_targets_removed = pre_target_rows - len(cleaned)

    cleaned = cleaned.reset_index(drop=True)
    return cleaned, {
        "rows_before_cleaning": initial_rows,
        "duplicates_removed": duplicates_removed,
        "invalid_targets_removed": invalid_targets_removed,
        "rows_after_cleaning": len(cleaned),
    }


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric & categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def prepare_train_test_split(df: pd.DataFrame, config: PipelineConfig) -> PreparedData:
    """Clean raw dataframe and create a reproducible stratified train/test split."""
    cleaned_df, clean_stats = clean_dataframe(df)

    X = cleaned_df[FEATURE_COLUMNS].copy()
    y = cleaned_df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y,
    )

    stats = {
        **clean_stats,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate_train": round(float(y_train.mean()), 4),
        "positive_rate_test": round(float(y_test.mean()), 4),
        "feature_count": len(FEATURE_COLUMNS),
    }

    return PreparedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        stats=stats,
    )
