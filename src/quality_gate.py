"""Quality gate that blocks regressions and underperforming models from production."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.config import PipelineConfig


@dataclass
class GateCheck:
    """Individual quality gate check outcome."""

    name: str
    passed: bool
    actual: float
    threshold: float
    detail: str


@dataclass
class QualityGateDecision:
    """Final promotion decision with full auditability."""

    approved: bool
    is_bootstrap: bool
    reason: str
    candidate_metrics: dict[str, float]
    incumbent_metrics: dict[str, float] | None
    checks: list[GateCheck]

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "is_bootstrap": self.is_bootstrap,
            "reason": self.reason,
            "candidate_metrics": self.candidate_metrics,
            "incumbent_metrics": self.incumbent_metrics,
            "checks": [asdict(c) for c in self.checks],
        }


def evaluate_quality_gate(
    candidate_metrics: dict[str, float],
    incumbent_metrics: dict[str, float] | None,
    config: PipelineConfig,
) -> QualityGateDecision:
    """Compare candidate metrics against absolute floors and the current production model."""
    cand_f1 = float(candidate_metrics["f1_score"])
    cand_auc = float(candidate_metrics["roc_auc"])

    checks: list[GateCheck] = [
        GateCheck(
            name="min_f1_floor",
            passed=cand_f1 >= config.min_f1_score,
            actual=cand_f1,
            threshold=config.min_f1_score,
            detail=f"Candidate F1 ({cand_f1:.4f}) >= floor ({config.min_f1_score:.4f})",
        ),
        GateCheck(
            name="min_roc_auc_floor",
            passed=cand_auc >= config.min_roc_auc,
            actual=cand_auc,
            threshold=config.min_roc_auc,
            detail=f"Candidate ROC-AUC ({cand_auc:.4f}) >= floor ({config.min_roc_auc:.4f})",
        ),
    ]

    is_bootstrap = incumbent_metrics is None
    if not is_bootstrap:
        inc_f1 = float(incumbent_metrics["f1_score"])
        inc_auc = float(incumbent_metrics["roc_auc"])
        f1_threshold = round(inc_f1 + config.min_f1_delta, 4)
        auc_threshold = round(inc_auc - config.max_roc_auc_drop, 4)

        checks.append(
            GateCheck(
                name="non_regression_f1",
                passed=cand_f1 >= f1_threshold,
                actual=cand_f1,
                threshold=f1_threshold,
                detail=(
                    f"Candidate F1 ({cand_f1:.4f}) >= incumbent F1 "
                    f"({inc_f1:.4f}) + min_delta ({config.min_f1_delta:+.4f})"
                ),
            )
        )
        checks.append(
            GateCheck(
                name="non_regression_roc_auc",
                passed=cand_auc >= auc_threshold,
                actual=cand_auc,
                threshold=auc_threshold,
                detail=(
                    f"Candidate ROC-AUC ({cand_auc:.4f}) >= incumbent ROC-AUC "
                    f"({inc_auc:.4f}) - max_drop ({config.max_roc_auc_drop:.4f})"
                ),
            )
        )

    failed_checks = [check for check in checks if not check.passed]
    approved = len(failed_checks) == 0

    if approved and is_bootstrap:
        reason = (
            f"Bootstrap model approved (F1={cand_f1:.4f}, ROC-AUC={cand_auc:.4f} "
            f"cleared minimum quality floors)."
        )
    elif approved:
        inc_f1 = float(incumbent_metrics["f1_score"])  # type: ignore[index]
        inc_auc = float(incumbent_metrics["roc_auc"])  # type: ignore[index]
        reason = (
            f"Candidate approved: F1 {cand_f1:.4f} vs {inc_f1:.4f} ({cand_f1 - inc_f1:+.4f}), "
            f"ROC-AUC {cand_auc:.4f} vs {inc_auc:.4f} ({cand_auc - inc_auc:+.4f})."
        )
    else:
        failed_summary = "; ".join(check.name for check in failed_checks)
        reason = f"Rejected by quality gate ({failed_summary}): {failed_checks[0].detail}"

    return QualityGateDecision(
        approved=approved,
        is_bootstrap=is_bootstrap,
        reason=reason,
        candidate_metrics=candidate_metrics,
        incumbent_metrics=incumbent_metrics,
        checks=checks,
    )
