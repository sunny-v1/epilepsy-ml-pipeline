"""Classical machine learning model factories and ensemble builders."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def _probabilistic_svc(**svc_params: Any) -> CalibratedClassifierCV:
    """Wrap SVC with Platt scaling so `predict_proba` is consistently available."""
    return CalibratedClassifierCV(SVC(**svc_params), ensemble=False)


def _make_logistic(random_state: int, solver: str = "lbfgs", max_iter: int = 1000, **kw: Any) -> LogisticRegression:
    return LogisticRegression(max_iter=max_iter, random_state=random_state, solver=solver, **kw)


def _make_knn(weights: str = "uniform", n_neighbors: int = 5, **kw: Any) -> KNeighborsClassifier:
    return KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, n_jobs=-1, **kw)


_MODELS: dict[str, tuple[Callable[..., BaseEstimator], str]] = {
    "logistic_regression": (
        lambda rs, **kw: _make_logistic(rs, solver="lbfgs", max_iter=1000, **kw),
        "Linear model using logistic function (LBFGS solver)",
    ),
    "logistic_regression_saga": (
        lambda rs, **kw: _make_logistic(rs, solver="saga", max_iter=2000, **kw),
        "Logistic regression with SAGA solver (suited to large datasets)",
    ),
    "decision_tree": (
        lambda rs, **kw: DecisionTreeClassifier(
            max_depth=10, min_samples_split=5, min_samples_leaf=2, random_state=rs, **kw
        ),
        "Tree-based model with interpretable decision boundaries",
    ),
    "random_forest": (
        lambda rs, **kw: RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=rs,
            n_jobs=-1,
            **kw,
        ),
        "Ensemble of decision trees",
    ),
    "gradient_boosting": (
        lambda rs, **kw: GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=5,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=rs,
            **kw,
        ),
        "Gradient boosting ensemble",
    ),
    "svm": (
        lambda rs, **kw: _probabilistic_svc(kernel="rbf", C=1.0, gamma="scale", **kw),
        "Support Vector Machine with RBF kernel",
    ),
    "svm_linear": (
        lambda rs, **kw: _probabilistic_svc(kernel="linear", C=1.0, **kw),
        "Support Vector Machine with linear kernel",
    ),
    "svm_poly": (
        lambda rs, **kw: _probabilistic_svc(kernel="poly", degree=3, C=1.0, **kw),
        "Support Vector Machine with polynomial kernel",
    ),
    "knn": (
        lambda rs, **kw: _make_knn(weights="uniform", **kw),
        "K-Nearest Neighbors with uniform weights",
    ),
    "knn_weighted": (
        lambda rs, **kw: _make_knn(weights="distance", **kw),
        "K-Nearest Neighbors with distance-based weights",
    ),
    "naive_bayes": (
        lambda rs, **kw: GaussianNB(**kw),
        "Probabilistic classifier based on Bayes' theorem",
    ),
    "adaboost": (
        lambda rs, **kw: AdaBoostClassifier(
            n_estimators=100, learning_rate=0.8, random_state=rs, **kw
        ),
        "Adaptive boosting ensemble",
    ),
}


def make_classical_model(
    name: str = "random_forest",
    random_state: int = 42,
    **kwargs: Any,
) -> BaseEstimator:
    """Create a classical scikit-learn estimator by registry name."""
    key = name.lower()
    if key not in _MODELS:
        raise ValueError(f"Unsupported classical model '{name}'. Choose from {get_model_list()}.")
    factory, _ = _MODELS[key]
    return factory(random_state, **kwargs)


def make_ensemble_model(
    random_state: int = 42,
    model_names: Sequence[str] = ("random_forest", "gradient_boosting", "svm", "logistic_regression"),
) -> VotingClassifier:
    """Create a soft-voting ensemble from registered classical models."""
    estimators = [
        (name, make_classical_model(name, random_state=random_state))
        for name in model_names
    ]
    return VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)


def make_stacking_model(
    random_state: int = 42,
    base_names: Sequence[str] = ("random_forest", "gradient_boosting", "svm"),
    cv: int = 5,
) -> StackingClassifier:
    """Create a stacking classifier with registered base learners and logistic meta-learner."""
    base_learners = [
        (name, make_classical_model(name, random_state=random_state))
        for name in base_names
    ]
    meta_learner = make_classical_model("logistic_regression", random_state=random_state)
    return StackingClassifier(estimators=base_learners, final_estimator=meta_learner, cv=cv)


def make_clustering_model(n_clusters: int = 3, random_state: int = 42) -> KMeans:
    """Create a K-means clustering model."""
    return KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)


def get_model_list() -> list[str]:
    """Return all supported classical model names."""
    return list(_MODELS)


def get_model_info(name: str) -> str:
    """Return a short description of a registered classical model."""
    entry = _MODELS.get(name.lower())
    return entry[1] if entry else "Unknown model"
