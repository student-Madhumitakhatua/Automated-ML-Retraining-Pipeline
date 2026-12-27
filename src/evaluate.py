"""Held-out evaluation metrics and numerical sanity validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


@dataclass
class EvaluationResult:
    """Comprehensive evaluation summary for a trained model."""

    metrics: dict[str, float]
    confusion_matrix: dict[str, int]
    test_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "confusion_matrix": self.confusion_matrix,
            "test_samples": self.test_samples,
        }


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> EvaluationResult:
    """Evaluate a fitted classifier pipeline on held-out test data."""
    y_pred = model.predict(X_test)
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("Trained model does not expose predict_proba() required for ROC-AUC.")
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "log_loss": round(float(log_loss(y_test, y_prob)), 4),
    }

    for key, value in metrics.items():
        if not math.isfinite(value):
            raise RuntimeError(f"Evaluation metric '{key}' is non-finite: {value}")

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    cm_dict = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

    return EvaluationResult(
        metrics=metrics,
        confusion_matrix=cm_dict,
        test_samples=int(len(y_test)),
    )
