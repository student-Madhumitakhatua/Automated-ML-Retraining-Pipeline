"""Inspect durable pipeline run history and current production model metadata."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PipelineConfig
from src.model_registry import load_incumbent_metadata
from src.tracking import fetch_recent_runs


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect ML pipeline run logs and production model.")
    parser.add_argument("--limit", type=int, default=15, help="Number of recent runs to display.")
    args = parser.parse_args()

    cfg = PipelineConfig()
    meta = load_incumbent_metadata(cfg)

    print("\n=== Production Model ===")
    if meta is None:
        print("No production model deployed yet.")
    else:
        metrics = meta.get("metrics", {})
        print(f"Version     : {meta.get('version')}")
        print(f"Family      : {meta.get('model_family')}")
        print(f"Promoted At : {meta.get('promoted_at')}")
        print(f"Artifact    : {meta.get('artifact_path')}")
        print(f"SHA-256     : {str(meta.get('artifact_sha256', ''))[:16]}...")
        print(
            f"Metrics     : F1={metrics.get('f1_score')} | ROC-AUC={metrics.get('roc_auc')} | "
            f"Precision={metrics.get('precision')} | Recall={metrics.get('recall')} | "
            f"Accuracy={metrics.get('accuracy')}"
        )

    runs = fetch_recent_runs(cfg.db_path, limit=args.limit)
    print(f"\n=== Recent Pipeline Runs (showing {len(runs)}) ===")
    if not runs:
        print("No runs recorded yet in logs/pipeline_runs.db.")
        return 0

    header = f"{'RUN ID':<40} {'STATUS':<9} {'TRIGGER':<12} {'ROWS':>6} {'NEW':>5} {'F1':>7} {'AUC':>7} {'PROMOTED':>8}"
    print(header)
    print("-" * len(header))
    for row in runs:
        f1 = f"{row['f1_score']:.4f}" if row["f1_score"] is not None else "   -   "
        auc = f"{row['roc_auc']:.4f}" if row["roc_auc"] is not None else "   -   "
        rows = str(row["rows_total"]) if row["rows_total"] is not None else "-"
        new = f"+{row['rows_new_batch']}" if row["rows_new_batch"] is not None else "-"
        promoted = "YES" if row["promoted"] else "NO"
        print(
            f"{row['run_id']:<40} {row['status']:<9} {row['trigger_source']:<12} "
            f"{rows:>6} {new:>5} {f1:>7} {auc:>7} {promoted:>8}"
        )
        if row.get("error_message"):
            print(f"   -> error [{row['error_type']}]: {row['error_message']}")
        elif row.get("gate_reason") and row["status"] == "REJECTED":
            print(f"   -> {row['gate_reason']}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
