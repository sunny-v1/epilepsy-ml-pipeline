"""Visualization helpers for EDA and evaluation."""

from src.visualization.plots import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_correlation_matrix,
    plot_eeg_signal,
    plot_feature_distributions,
    plot_feature_importance,
    plot_pca_embedding,
    plot_precision_recall_curve,
    plot_roc_curve,
    plot_training_history,
    plot_tsne_embedding,
)

__all__ = [
    "plot_class_distribution",
    "plot_confusion_matrix",
    "plot_correlation_matrix",
    "plot_eeg_signal",
    "plot_feature_distributions",
    "plot_feature_importance",
    "plot_pca_embedding",
    "plot_precision_recall_curve",
    "plot_roc_curve",
    "plot_training_history",
    "plot_tsne_embedding",
]
