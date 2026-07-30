"""Model factory definitions for supported fraud classifiers."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Factory and search-space definition for a model candidate."""

    name: str
    factory: Callable[[dict[str, Any]], Any]
    suggest_params: Callable[[Any], dict[str, Any]]
    default_params: dict[str, Any] = field(default_factory=dict)

    def build(self, params: dict[str, Any] | None = None) -> Any:
        """Instantiate a classifier with provided or default parameters."""

        merged = {**self.default_params, **(params or {})}
        return self.factory(merged)


def get_model_specs(random_state: int) -> list[ModelSpec]:
    """Return all available model specifications."""

    specs = [
        _logistic_regression_spec(random_state),
        _random_forest_spec(random_state),
        _gradient_boosting_spec(random_state),
        _extra_trees_spec(random_state),
    ]
    specs.extend(_optional_boosting_specs(random_state))
    return specs


def _logistic_regression_spec(random_state: int) -> ModelSpec:
    """Create a logistic regression model spec."""

    return ModelSpec(
        name="logistic_regression",
        default_params={
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": random_state,
            "solver": "liblinear",
        },
        factory=lambda params: LogisticRegression(**params),
        suggest_params=lambda trial: {
            "C": trial.suggest_float("C", 1e-3, 100.0, log=True),
            "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
        },
    )


def _random_forest_spec(random_state: int) -> ModelSpec:
    """Create a random forest model spec."""

    return ModelSpec(
        name="random_forest",
        default_params={
            "class_weight": "balanced",
            "n_jobs": -1,
            "random_state": random_state,
        },
        factory=lambda params: RandomForestClassifier(**params),
        suggest_params=lambda trial: {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        },
    )


def _gradient_boosting_spec(random_state: int) -> ModelSpec:
    """Create a gradient boosting model spec."""

    return ModelSpec(
        name="gradient_boosting",
        default_params={"random_state": random_state},
        factory=lambda params: GradientBoostingClassifier(**params),
        suggest_params=lambda trial: {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        },
    )


def _extra_trees_spec(random_state: int) -> ModelSpec:
    """Create an extra trees model spec."""

    return ModelSpec(
        name="extra_trees",
        default_params={
            "class_weight": "balanced",
            "n_jobs": -1,
            "random_state": random_state,
        },
        factory=lambda params: ExtraTreesClassifier(**params),
        suggest_params=lambda trial: {
            "n_estimators": trial.suggest_int("n_estimators", 150, 600),
            "max_depth": trial.suggest_int("max_depth", 3, 24),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        },
    )


def _optional_boosting_specs(random_state: int) -> list[ModelSpec]:
    """Create specs for optional third-party gradient boosting libraries."""

    specs: list[ModelSpec] = []

    with suppress(ImportError):
        from xgboost import XGBClassifier

        specs.append(
            ModelSpec(
                name="xgboost",
                default_params={
                    "eval_metric": "logloss",
                    "n_jobs": -1,
                    "random_state": random_state,
                    "tree_method": "hist",
                },
                factory=lambda params: XGBClassifier(**params),
                suggest_params=lambda trial: {
                    "n_estimators": trial.suggest_int("n_estimators", 150, 600),
                    "max_depth": trial.suggest_int("max_depth", 2, 8),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                },
            )
        )

    with suppress(ImportError):
        from lightgbm import LGBMClassifier

        specs.append(
            ModelSpec(
                name="lightgbm",
                default_params={
                    "class_weight": "balanced",
                    "n_jobs": -1,
                    "random_state": random_state,
                    "verbosity": -1,
                },
                factory=lambda params: LGBMClassifier(**params),
                suggest_params=lambda trial: {
                    "n_estimators": trial.suggest_int("n_estimators", 150, 700),
                    "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                },
            )
        )

    with suppress(ImportError):
        from catboost import CatBoostClassifier

        specs.append(
            ModelSpec(
                name="catboost",
                default_params={
                    "allow_writing_files": False,
                    "loss_function": "Logloss",
                    "random_seed": random_state,
                    "verbose": False,
                },
                factory=lambda params: CatBoostClassifier(**params),
                suggest_params=lambda trial: {
                    "iterations": trial.suggest_int("iterations", 150, 700),
                    "depth": trial.suggest_int("depth", 3, 8),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
                    "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
                },
            )
        )

    return specs
