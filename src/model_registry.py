"""Safe, atomic model registry with staging verification and automatic backups."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import FEATURE_COLUMNS, PipelineConfig
from src.data_ingestion import compute_file_sha256


@dataclass
class PromotionResult:
    """Artifact details returned after safely promoting a model to production."""

    version: str
    model_path: str
    metadata_path: str
    artifact_sha256: str
    archived_previous_version: str | None


def load_incumbent_metadata(config: PipelineConfig) -> dict[str, Any] | None:
    """Load current production model metadata if a valid production artifact exists."""
    if not config.prod_metadata_path.exists() or not config.prod_model_path.exists():
        return None
    try:
        metadata = json.loads(config.prod_metadata_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(metadata, dict) or "metrics" not in metadata:
        return None
    return metadata


def _atomic_write_json(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(target_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _verify_staged_model(staged_model_path: Path, sample_X: pd.DataFrame) -> None:
    """Reload serialized artifact from disk and run a smoke prediction check."""
    loaded = joblib.load(staged_model_path)
    smoke_slice = sample_X[FEATURE_COLUMNS].head(min(5, len(sample_X)))
    preds = loaded.predict(smoke_slice)
    probs = loaded.predict_proba(smoke_slice)

    if len(preds) != len(smoke_slice):
        raise RuntimeError("Smoke inference prediction count mismatch.")
    if probs.shape != (len(smoke_slice), 2):
        raise RuntimeError(f"Smoke inference unexpected probability shape: {probs.shape}")
    if not np.isfinite(probs).all():
        raise RuntimeError("Smoke inference returned non-finite probabilities.")


def _prune_archive(archive_dir: Path, max_keep: int) -> None:
    model_files = sorted(archive_dir.glob("model_v*.joblib"))
    if len(model_files) <= max_keep:
        return
    for old_model in model_files[: len(model_files) - max_keep]:
        version_suffix = old_model.stem.replace("model_", "")
        old_meta = archive_dir / f"metadata_{version_suffix}.json"
        old_model.unlink(missing_ok=True)
        old_meta.unlink(missing_ok=True)


def promote_model_safely(
    model: Pipeline,
    sample_X: pd.DataFrame,
    metadata_fields: dict[str, Any],
    config: PipelineConfig,
) -> PromotionResult:
    """Serialize to staging, smoke-test, backup incumbent, and atomically swap into production.

    If any error occurs before or during verification, `models/production/` is untouched.
    """
    config.ensure_directories()
    version = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")
    staged_model_path = config.staging_dir / f"model_{version}.joblib"
    staged_prod_model_tmp = config.production_dir / f".incoming_{version}.joblib"
    archived_previous_version: str | None = None

    try:
        # Step 1: Write to staging and verify reload + smoke inference
        joblib.dump(model, staged_model_path, compress=3)
        _verify_staged_model(staged_model_path, sample_X)
        artifact_sha256 = compute_file_sha256(staged_model_path)

        # Step 2: Backup current production model & metadata before replacing
        existing_meta = load_incumbent_metadata(config)
        if config.prod_model_path.exists() and existing_meta is not None:
            prev_version = str(existing_meta.get("version", "v_unknown"))
            archived_model = config.archive_dir / f"model_{prev_version}.joblib"
            archived_meta = config.archive_dir / f"metadata_{prev_version}.json"
            if not archived_model.exists():
                shutil.copy2(config.prod_model_path, archived_model)
            if not archived_meta.exists() and config.prod_metadata_path.exists():
                shutil.copy2(config.prod_metadata_path, archived_meta)
            archived_previous_version = prev_version

        # Step 3: Atomically swap model artifact into production directory
        shutil.copy2(staged_model_path, staged_prod_model_tmp)
        os.replace(staged_prod_model_tmp, config.prod_model_path)

        # Step 4: Write production metadata atomically
        full_metadata = {
            "version": version,
            "model_name": config.model_name,
            "promoted_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "artifact_sha256": artifact_sha256,
            "artifact_path": str(config.prod_model_path.relative_to(config.root_dir)).replace("\\", "/"),
            **metadata_fields,
        }
        _atomic_write_json(full_metadata, config.prod_metadata_path)

        # Step 5: Retain bounded archive history
        _prune_archive(config.archive_dir, config.max_archived_models)

        return PromotionResult(
            version=version,
            model_path=str(config.prod_model_path),
            metadata_path=str(config.prod_metadata_path),
            artifact_sha256=artifact_sha256,
            archived_previous_version=archived_previous_version,
        )
    finally:
        staged_model_path.unlink(missing_ok=True)
        staged_prod_model_tmp.unlink(missing_ok=True)
