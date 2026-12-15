"""Preprocessing pipelines and transformers for tabular biomedical and EEG data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, RobustScaler, StandardScaler

from src.preprocessing.eeg_filters import apply_artifact_removal, apply_eeg_filter


def _base_steps(scale_method: str) -> list[tuple[str, BaseEstimator]]:
    if scale_method == "robust":
        scaler: BaseEstimator = RobustScaler()
    elif scale_method == "standard":
        scaler = StandardScaler()
    else:
        raise ValueError(f"Unsupported scale_method '{scale_method}'. Use 'standard' or 'robust'.")
    return [("imputer", SimpleImputer(strategy="median")), ("scaler", scaler)]


def build_preprocessing_pipeline(
    k_best: int | str | None = 12,
    scale_method: str = "standard",
    add_poly: bool = True,
) -> Pipeline:
    """
    Create a scikit-learn preprocessing pipeline for numeric tabular data.

    Args:
        k_best: Number of top features to keep via ANOVA F-value, or `None` to skip selection.
        scale_method: `'standard'` or `'robust'`.
        add_poly: Whether to add degree-2 polynomial features before selection.
    """
    steps = _base_steps(scale_method)
    if add_poly:
        steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
    if k_best is not None:
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k_best)))
    return Pipeline(steps)


def build_pca_pipeline(
    n_components: int | float = 20,
    scale_method: str = "standard",
    random_state: int = 42,
) -> Pipeline:
    """Create a scikit-learn preprocessing pipeline ending with PCA."""
    steps = _base_steps(scale_method)
    steps.append(("pca", PCA(n_components=n_components, random_state=random_state)))
    return Pipeline(steps)


class EEGFilterTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying row-wise EEG filtering and optional artifact removal."""

    def __init__(
        self,
        fs: float = 256.0,
        filter_type: str = "bandpass",
        lowcut: float = 1.0,
        highcut: float = 50.0,
        order: int = 4,
        remove_artifacts: bool = False,
        artifact_threshold: float = 3.0,
    ) -> None:
        self.fs = fs
        self.filter_type = filter_type
        self.lowcut = lowcut
        self.highcut = highcut
        self.order = order
        self.remove_artifacts = remove_artifacts
        self.artifact_threshold = artifact_threshold

    def fit(self, X: np.ndarray | pd.DataFrame, y: object = None) -> EEGFilterTransformer:
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (n_samples, n_timepoints), got {arr.ndim}D.")

        rows = []
        for row in arr:
            filtered = apply_eeg_filter(
                row,
                fs=self.fs,
                filter_type=self.filter_type,
                lowcut=self.lowcut,
                highcut=self.highcut,
                order=self.order,
            )
            if self.remove_artifacts:
                filtered = apply_artifact_removal(filtered, threshold=self.artifact_threshold)
            rows.append(filtered)
        return np.vstack(rows)


def adaptive_k_best(
    X: np.ndarray | pd.DataFrame,
    percentile: float = 0.8,
    min_k: int = 5,
    max_k: int | None = None,
) -> int:
    """Choose a bounded number of features `k` proportional to the column count."""
    n_features = X.shape[1]
    k = max(min_k, int(n_features * percentile))
    if max_k is not None:
        k = min(k, max_k)
    return min(k, n_features)


class EEGPreprocessor:
    """Single-signal EEG preprocessor: bandpass filtering, artifact removal, and z-scoring."""

    def __init__(
        self,
        fs: float = 256.0,
        lowcut: float = 1.0,
        highcut: float = 50.0,
        order: int = 4,
    ) -> None:
        self.fs = fs
        self.lowcut = lowcut
        self.highcut = highcut
        self.order = order

    def apply_bandpass_filter(self, signal_data: np.ndarray) -> np.ndarray:
        """Apply zero-phase bandpass filter to remove drift and high-frequency noise."""
        return apply_eeg_filter(
            signal_data,
            fs=self.fs,
            filter_type="bandpass",
            lowcut=self.lowcut,
            highcut=self.highcut,
            order=self.order,
        )

    def remove_artifacts(self, signal_data: np.ndarray, threshold: float = 3.0) -> np.ndarray:
        """Attenuate amplitude outliers using `apply_artifact_removal`."""
        return apply_artifact_removal(signal_data, method="zscore", threshold=threshold)

    @staticmethod
    def normalize(signal_data: np.ndarray) -> np.ndarray:
        """Standardize signal to zero mean and unit variance."""
        arr = np.asarray(signal_data, dtype=float)
        return (arr - np.mean(arr)) / (np.std(arr) + 1e-8)

    def preprocess(self, signal_data: np.ndarray) -> np.ndarray:
        """Apply bandpass filtering, artifact removal, and standardization."""
        filtered = self.apply_bandpass_filter(signal_data)
        cleaned = self.remove_artifacts(filtered)
        return self.normalize(cleaned)
