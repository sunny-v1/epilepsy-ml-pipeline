"""EEG filtering and tabular preprocessing pipelines."""

from src.preprocessing.eeg_filters import (
    apply_artifact_removal,
    apply_eeg_filter,
    apply_notch_filter,
    common_average_reference,
)
from src.preprocessing.pipeline import (
    EEGFilterTransformer,
    EEGPreprocessor,
    adaptive_k_best,
    build_pca_pipeline,
    build_preprocessing_pipeline,
)

__all__ = [
    "EEGFilterTransformer",
    "EEGPreprocessor",
    "adaptive_k_best",
    "apply_artifact_removal",
    "apply_eeg_filter",
    "apply_notch_filter",
    "build_pca_pipeline",
    "build_preprocessing_pipeline",
    "common_average_reference",
]
