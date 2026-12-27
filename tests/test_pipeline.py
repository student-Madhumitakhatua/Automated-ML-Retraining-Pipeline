"""Unit and integration tests for the automated ML retraining pipeline."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from src.config import PipelineConfig
from src.data_ingestion import compute_file_sha256, generate_customer_churn_batch, ingest_data
from src.pipeline import run_pipeline
from src.quality_gate import evaluate_quality_gate
from src.validation import DataValidationError, validate_dataframe


def _make_temp_config(tmp_dir: str) -> PipelineConfig:
    root = Path(tmp_dir)
    return PipelineConfig(
        root_dir=root,
        raw_data_path=root / "data" / "raw" / "customers.csv",
        incoming_dir=root / "data" / "incoming",
        production_dir=root / "models" / "production",
        staging_dir=root / "models" / "staging",
        archive_dir=root / "models" / "archive",
        logs_dir=root / "logs",
        enable_mlflow=False,
        seed_rows=450,
        weekly_batch_size=80,
        cv_folds=3,
    )


class TestValidationAndIngestion(unittest.TestCase):
    def test_valid_batch_passes_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(tmp)
            df = generate_customer_churn_batch(n_rows=300, seed=10)
            report = validate_dataframe(df, cfg)
            self.assertEqual(report.row_count, 300)
            self.assertIn("0", report.class_distribution)
            self.assertIn("1", report.class_distribution)

    def test_missing_columns_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(tmp)
            df = generate_customer_churn_batch(n_rows=300, seed=10, corrupt_mode="missing_columns")
            with self.assertRaises(DataValidationError):
                validate_dataframe(df, cfg)

    def test_corrupt_numeric_values_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(tmp)
            df = generate_customer_churn_batch(n_rows=300, seed=10, corrupt_mode="corrupt_data")
            with self.assertRaises(DataValidationError):
                validate_dataframe(df, cfg)

    def test_bad_labels_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(tmp)
            df = generate_customer_churn_batch(n_rows=300, seed=10, corrupt_mode="bad_labels")
            with self.assertRaises(DataValidationError):
                validate_dataframe(df, cfg)

    def test_high_nulls_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(tmp)
            df = generate_customer_churn_batch(n_rows=300, seed=10, corrupt_mode="high_nulls")
            with self.assertRaises(DataValidationError):
                validate_dataframe(df, cfg)

    def test_empty_dataset_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(tmp)
            df = generate_customer_churn_batch(n_rows=300, seed=10, corrupt_mode="empty_data")
            with self.assertRaises(DataValidationError):
                validate_dataframe(df, cfg)

    def test_bad_batch_does_not_modify_base_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(tmp)
            ingest_data(cfg, simulate_new_batch=False)
            original_hash = compute_file_sha256(cfg.raw_data_path)

            with self.assertRaises(DataValidationError):
                ingest_data(cfg, simulate_failure="corrupt_data", persist_batch=True)

            self.assertEqual(compute_file_sha256(cfg.raw_data_path), original_hash)


class TestQualityGate(unittest.TestCase):
    def test_bootstrap_passes_above_floor(self) -> None:
        cfg = PipelineConfig(min_f1_score=0.65, min_roc_auc=0.78)
        decision = evaluate_quality_gate(
            candidate_metrics={"f1_score": 0.78, "roc_auc": 0.86},
            incumbent_metrics=None,
            config=cfg,
        )
        self.assertTrue(decision.approved)
        self.assertTrue(decision.is_bootstrap)

    def test_bootstrap_rejects_below_floor(self) -> None:
        cfg = PipelineConfig(min_f1_score=0.70, min_roc_auc=0.80)
        decision = evaluate_quality_gate(
            candidate_metrics={"f1_score": 0.55, "roc_auc": 0.62},
            incumbent_metrics=None,
            config=cfg,
        )
        self.assertFalse(decision.approved)

    def test_regression_is_rejected(self) -> None:
        cfg = PipelineConfig(min_f1_score=0.65, min_roc_auc=0.78, min_f1_delta=0.0, max_roc_auc_drop=0.01)
        decision = evaluate_quality_gate(
            candidate_metrics={"f1_score": 0.74, "roc_auc": 0.85},
            incumbent_metrics={"f1_score": 0.80, "roc_auc": 0.87},
            config=cfg,
        )
        self.assertFalse(decision.approved)
        self.assertIn("non_regression_f1", decision.reason)

    def test_improvement_is_approved(self) -> None:
        cfg = PipelineConfig(min_f1_score=0.65, min_roc_auc=0.78, min_f1_delta=0.0, max_roc_auc_drop=0.01)
        decision = evaluate_quality_gate(
            candidate_metrics={"f1_score": 0.82, "roc_auc": 0.88},
            incumbent_metrics={"f1_score": 0.80, "roc_auc": 0.87},
            config=cfg,
        )
        self.assertTrue(decision.approved)


class TestEndToEndPipeline(unittest.TestCase):
    def test_bootstrap_failure_and_regression_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(tmp)

            # 1. Bootstrap run promotes initial production model
            rec1, code1 = run_pipeline(cfg, trigger_source="manual", simulate_new_batch=False)
            self.assertEqual(code1, 0)
            self.assertEqual(rec1.status, "PROMOTED")
            self.assertTrue(rec1.promoted)
            self.assertTrue(cfg.prod_model_path.exists())
            self.assertTrue(cfg.prod_metadata_path.exists())
            prod_hash_after_bootstrap = compute_file_sha256(cfg.prod_model_path)

            # 2. Corrupt data run fails safely and preserves production artifact
            rec2, code2 = run_pipeline(
                cfg,
                trigger_source="failure_test",
                simulate_failure="corrupt_data",
                persist_batch=True,
            )
            self.assertEqual(code2, 1)
            self.assertEqual(rec2.status, "FAILED")
            self.assertFalse(rec2.promoted)
            self.assertEqual(rec2.stage_reached, "ingest_and_validate")
            self.assertEqual(compute_file_sha256(cfg.prod_model_path), prod_hash_after_bootstrap)

            # 3. Noisy labels trigger quality gate rejection without replacing prod model
            rec3, code3 = run_pipeline(
                cfg,
                trigger_source="failure_test",
                simulate_failure="regression",
                persist_batch=False,
            )
            self.assertEqual(code3, 0)
            self.assertEqual(rec3.status, "REJECTED")
            self.assertFalse(rec3.promoted)
            self.assertEqual(compute_file_sha256(cfg.prod_model_path), prod_hash_after_bootstrap)

            # 4. Verify durable logs in SQLite and JSONL contain all 3 runs
            with closing(sqlite3.connect(cfg.db_path)) as conn:
                count = conn.execute("SELECT COUNT(*) FROM pipeline_runs").fetchone()[0]
            self.assertEqual(count, 3)

            jsonl_lines = [
                json.loads(line)
                for line in cfg.jsonl_log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(jsonl_lines), 3)
            self.assertEqual([r["status"] for r in jsonl_lines], ["PROMOTED", "FAILED", "REJECTED"])


if __name__ == "__main__":
    unittest.main()
