from __future__ import annotations

from typing import Any
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC


def train_rbf_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    c_grid: list[float] | None = None,
    gamma_grid: list[str | float] | None = None,
    cv_folds: int = 5,
    seed: int = 42,
) -> tuple[SVC, dict[str, Any]]:
    c_values = c_grid or [0.1, 1.0, 10.0]
    gamma_values = gamma_grid or ["scale", 0.01, 0.1]

    min_class_count = int(np.min(np.bincount(y_train)))
    effective_folds = max(2, min(int(cv_folds), min_class_count))
    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=seed)
    scoring = "roc_auc" if num_classes == 2 else "roc_auc_ovr"

    base_svm = SVC(
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=seed,
    )
    search = GridSearchCV(
        estimator=base_svm,
        param_grid={"C": c_values, "gamma": gamma_values},
        scoring=scoring,
        cv=cv,
        n_jobs=1,
        refit=True,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")
        search.fit(X_train, y_train)
    info = {
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
        "cv_folds": effective_folds,
        "scoring": scoring,
    }
    return search.best_estimator_, info


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    n_estimators: int = 200,
    max_depth_grid: list[int | None] | None = None,
    min_samples_split_grid: list[int] | None = None,
    cv_folds: int = 5,
    seed: int = 42,
) -> tuple[RandomForestClassifier, dict[str, Any]]:
    depths = max_depth_grid if max_depth_grid is not None else [None, 10, 20]
    min_splits = min_samples_split_grid or [2, 5, 10]

    min_class_count = int(np.min(np.bincount(y_train)))
    effective_folds = max(2, min(int(cv_folds), min_class_count))
    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=seed)
    scoring = "roc_auc" if num_classes == 2 else "roc_auc_ovr"

    base_rf = RandomForestClassifier(
        n_estimators=int(n_estimators),
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    )
    search = GridSearchCV(
        estimator=base_rf,
        param_grid={"max_depth": depths, "min_samples_split": min_splits},
        scoring=scoring,
        cv=cv,
        n_jobs=1,
        refit=True,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.svm")
        search.fit(X_train, y_train)
    info = {
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
        "cv_folds": effective_folds,
        "scoring": scoring,
        "n_estimators": int(n_estimators),
    }
    return search.best_estimator_, info
