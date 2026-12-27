"""Model training with cross-validated candidate selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.config import PipelineConfig
from src.preprocessing import PreparedData, build_preprocessor


@dataclass
class TrainingResult:
    """Winning trained pipeline and cross-validation comparison details."""

    model: Pipeline
    model_family: str
    cv_scores: dict[str, float]
    hyperparameters: dict[str, Any]


def _candidate_estimators(random_state: int) -> dict[str, tuple[Any, dict[str, Any]]]:
    return {
        "logistic_regression": (
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
            {"C": 1.0, "max_iter": 1000, "class_weight": "balanced"},
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
            {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 4, "class_weight": "balanced"},
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(
                n_estimators=120,
                learning_rate=0.06,
                max_depth=3,
                subsample=0.85,
                random_state=random_state,
            ),
            {"n_estimators": 120, "learning_rate": 0.06, "max_depth": 3, "subsample": 0.85},
        ),
    }


def train_model(prepared: PreparedData, config: PipelineConfig) -> TrainingResult:
    """Benchmark candidate model families via stratified CV and fit the winner."""
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    candidates = _candidate_estimators(config.random_state)

    cv_scores: dict[str, float] = {}
    best_name: str | None = None
    best_score = -1.0

    for name, (estimator, _params) in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        scores = cross_val_score(
            pipe,
            prepared.X_train,
            prepared.y_train,
            cv=cv,
            scoring="f1",
            n_jobs=1,
        )
        mean_f1 = float(scores.mean())
        cv_scores[name] = round(mean_f1, 4)

        if mean_f1 > best_score:
            best_score = mean_f1
            best_name = name

    if best_name is None:
        raise RuntimeError("No candidate models completed cross-validation.")

    winner_estimator, winner_params = candidates[best_name]
    winning_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", winner_estimator),
        ]
    )
    winning_pipeline.fit(prepared.X_train, prepared.y_train)

    return TrainingResult(
        model=winning_pipeline,
        model_family=best_name,
        cv_scores=cv_scores,
        hyperparameters=winner_params,
    )
