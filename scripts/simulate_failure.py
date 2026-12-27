"""Demonstrate safe failure handling and quality gate rejection without harming production."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PipelineConfig
from src.data_ingestion import compute_file_sha256
from src.pipeline import run_pipeline

SCENARIOS = ("corrupt_data", "missing_columns", "high_nulls", "bad_labels", "regression")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify pipeline fails safely on bad data & regressions.")
    parser.add_argument(
        "--scenario",
        default="all",
        choices=["all", *SCENARIOS],
        help="Failure scenario to simulate.",
    )
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging.")
    args = parser.parse_args()

    cfg = PipelineConfig()
    if args.no_mlflow:
        cfg.enable_mlflow = False

    before_hash = compute_file_sha256(cfg.prod_model_path) if cfg.prod_model_path.exists() else None
    selected = SCENARIOS if args.scenario == "all" else (args.scenario,)

    print(f"Production model SHA-256 BEFORE simulation: {before_hash or '(none deployed yet)'}\n")
    all_safe = True

    for scenario in selected:
        record, _exit_code = run_pipeline(
            cfg,
            trigger_source="failure_test",
            simulate_failure=scenario,  # type: ignore[arg-type]
            persist_batch=False,
        )
        expected_status = "REJECTED" if scenario == "regression" else "FAILED"
        ok = record.status == expected_status and not record.promoted
        all_safe = all_safe and ok
        print(
            f"[{'PASS' if ok else 'FAIL'}] scenario={scenario:<16} -> "
            f"status={record.status:<8} promoted={record.promoted} stage={record.stage_reached}"
        )

    after_hash = compute_file_sha256(cfg.prod_model_path) if cfg.prod_model_path.exists() else None
    unchanged = before_hash == after_hash
    print(f"\nProduction model SHA-256 AFTER simulation : {after_hash or '(none deployed yet)'}")
    print(f"Production artifact integrity preserved   : {unchanged}")

    return 0 if (all_safe and unchanged) else 1


if __name__ == "__main__":
    raise SystemExit(main())
