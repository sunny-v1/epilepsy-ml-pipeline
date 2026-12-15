"""End-to-end orchestration for the Epilepsy ML pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data.loader import load_epileptic_seizure, load_public_dataset
from src.evaluation.metrics import binary_classification_summary, classification_summary
from src.features.engineer import enrich_features
from src.models.classical import make_classical_model
from src.models.deep import SimpleMLP
from src.preprocessing.pipeline import adaptive_k_best, build_preprocessing_pipeline
from src.training.train import cross_val_evaluate, predict_torch, split_data, train_torch
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for running the end-to-end training and evaluation pipeline."""

    dataset: str = "epileptic_seizure"
    fallback_dataset: str = "breast_cancer"
    data_path: str | None = None
    openml_lookup: bool = True
    model: str = "random_forest"
    k_best: int | None = None
    add_poly: bool = False
    scale_method: str = "standard"
    include_deep: bool = False
    epochs: int = 20
    cv_folds: int = 5
    seed: int = 42


def _load_dataset(config: PipelineConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    if config.dataset == "epileptic_seizure":
        try:
            return load_epileptic_seizure(
                local_path=config.data_path, openml_lookup=config.openml_lookup
            )
        except FileNotFoundError:
            logger.warning(
                "Epileptic seizure dataset unavailable; falling back to '%s'.",
                config.fallback_dataset,
            )
            return load_public_dataset(config.fallback_dataset)
    return load_public_dataset(config.dataset)


def _summarize(
    y_true: Any,
    y_pred: Any,
    y_proba: np.ndarray | None,
    target_names: list[str] | None,
) -> dict[str, Any]:
    if len(np.unique(y_true)) == 2:
        return binary_classification_summary(y_true, y_pred, y_proba, target_names)
    return classification_summary(y_true, y_pred, y_proba, target_names)


def run_pipeline(config: PipelineConfig | None = None) -> dict[str, Any]:
    """Execute data loading, feature engineering, preprocessing, training, and evaluation."""
    cfg = config or PipelineConfig()
    set_seed(cfg.seed)

    df, meta = _load_dataset(cfg)
    if "target" not in df.columns:
        raise ValueError("Loaded dataset does not contain a 'target' column.")

    features = df.drop(columns=["target"]).select_dtypes(include=[np.number])
    enriched = enrich_features(features, include_statistical=True, include_interactions=False)
    full_df = enriched.assign(target=df["target"])

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        full_df, target_col="target", random_state=cfg.seed
    )

    k = cfg.k_best if cfg.k_best is not None else adaptive_k_best(X_train, percentile=0.8, min_k=5)
    preproc = build_preprocessing_pipeline(
        k_best=k, scale_method=cfg.scale_method, add_poly=cfg.add_poly
    )
    X_train_p = preproc.fit_transform(X_train, y_train)
    X_val_p = preproc.transform(X_val)
    X_test_p = preproc.transform(X_test)

    classical_model = make_classical_model(cfg.model, random_state=cfg.seed)
    cv_raw = cross_val_evaluate(
        classical_model, X_train_p, y_train, cv=cfg.cv_folds, random_state=cfg.seed
    )
    cv_means = {
        metric: float(np.mean(scores))
        for metric, scores in cv_raw.items()
        if metric.startswith("test_")
    }

    classical_model.fit(X_train_p, y_train)
    y_pred = classical_model.predict(X_test_p)
    y_proba = (
        classical_model.predict_proba(X_test_p)
        if hasattr(classical_model, "predict_proba")
        else None
    )
    target_names = meta.get("class_names")
    classical_metrics = _summarize(y_test, y_pred, y_proba, target_names)

    results: dict[str, Any] = {
        "dataset": meta["name"],
        "n_samples": meta["n_samples"],
        "n_engineered_features": enriched.shape[1],
        "n_selected_features": X_train_p.shape[1],
        "classical_model": cfg.model,
        "cv_metrics": cv_means,
        "classical_metrics": classical_metrics,
    }

    if cfg.include_deep:
        n_classes = int(full_df["target"].nunique())
        mlp = SimpleMLP(input_dim=X_train_p.shape[1], n_classes=n_classes)
        mlp, history = train_torch(
            mlp,
            X_train_p,
            y_train,
            X_val_p,
            y_val,
            epochs=cfg.epochs,
            verbose=False,
        )
        dl_pred, dl_proba = predict_torch(mlp, X_test_p)
        results["deep_metrics"] = _summarize(y_test, dl_pred, dl_proba, target_names)
        results["deep_history"] = history

    return results
