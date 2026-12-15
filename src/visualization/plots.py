"""Visualization utilities for EDA, signal inspection, and model evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import auc, precision_recall_curve, roc_curve


def _plot_2d_embedding(
    projection: np.ndarray,
    y: Any,
    xlabel: str,
    ylabel: str,
    title: str,
    labels: Sequence[str] | None = None,
    figsize: tuple[int, int] = (8, 6),
) -> Figure:
    """Shared scatter-plot builder for 2D projections (PCA, t-SNE)."""
    fig, ax = plt.subplots(figsize=figsize)
    n_classes = len(np.unique(y))
    palette = sns.color_palette("tab10", n_colors=n_classes)

    sns.scatterplot(
        x=projection[:, 0],
        y=projection[:, 1],
        hue=y,
        palette=palette,
        legend="full",
        ax=ax,
        s=80,
        alpha=0.75,
    )
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    if labels:
        ax.legend(labels, title="Class", loc="best")

    plt.tight_layout()
    return fig


def plot_correlation_matrix(
    df: pd.DataFrame,
    figsize: tuple[int, int] = (12, 10),
    cmap: str = "coolwarm",
) -> Figure:
    """Plot correlation matrix heatmap for numeric features."""
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        df.corr(),
        annot=False,
        cmap=cmap,
        center=0,
        square=True,
        ax=ax,
        cbar_kws={"label": "Correlation"},
    )
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_pca_embedding(
    X: np.ndarray,
    y: Any,
    n_components: int = 2,
    labels: Sequence[str] | None = None,
    figsize: tuple[int, int] = (8, 6),
) -> Figure:
    """Plot 2D PCA projection of features."""
    pca = PCA(n_components=n_components, random_state=42)
    projection = pca.fit_transform(X)
    return _plot_2d_embedding(
        projection,
        y,
        xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
        ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",
        title="PCA Projection of Features",
        labels=labels,
        figsize=figsize,
    )


def plot_tsne_embedding(
    X: np.ndarray,
    y: Any,
    n_components: int = 2,
    labels: Sequence[str] | None = None,
    figsize: tuple[int, int] = (8, 6),
    perplexity: float = 30.0,
) -> Figure:
    """Plot 2D t-SNE embedding of features."""
    effective_perplexity = min(perplexity, max(1.0, len(X) - 1.0))
    tsne = TSNE(n_components=n_components, random_state=42, perplexity=effective_perplexity)
    projection = tsne.fit_transform(X)
    return _plot_2d_embedding(
        projection,
        y,
        xlabel="t-SNE 1",
        ylabel="t-SNE 2",
        title="t-SNE Embedding of Features",
        labels=labels,
        figsize=figsize,
    )


def plot_feature_importance(
    feature_names: Sequence[str],
    importances: np.ndarray | Sequence[float],
    top_n: int = 20,
    figsize: tuple[int, int] = (10, 8),
) -> Figure:
    """Plot horizontal bar chart of the top-N most important features."""
    imp_arr = np.asarray(importances)
    count = min(top_n, len(imp_arr))
    top_indices = np.argsort(imp_arr)[-count:][::-1]
    top_features = [feature_names[i] for i in top_indices]
    top_importances = imp_arr[top_indices]

    fig, ax = plt.subplots(figsize=figsize)
    y_pos = np.arange(len(top_features))
    ax.barh(y_pos, top_importances, color="steelblue")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features)
    ax.invert_yaxis()
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(f"Top {count} Feature Importances", fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_training_history(
    history: dict[str, Sequence[float]],
    figsize: tuple[int, int] = (12, 4),
) -> Figure:
    """Plot training/validation loss and accuracy curves for deep models."""
    has_acc = "train_acc" in history or "val_acc" in history
    fig, axes = plt.subplots(1, 2 if has_acc else 1, figsize=figsize, squeeze=False)
    ax_loss = axes[0, 0]

    if "train_loss" in history:
        ax_loss.plot(history["train_loss"], label="Train Loss", marker="o")
    if "val_loss" in history:
        ax_loss.plot(history["val_loss"], label="Val Loss", marker="s")
    ax_loss.set_xlabel("Epoch", fontsize=12)
    ax_loss.set_ylabel("Loss", fontsize=12)
    ax_loss.set_title("Training Loss", fontsize=12, fontweight="bold")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    if has_acc:
        ax_acc = axes[0, 1]
        if "train_acc" in history:
            ax_acc.plot(history["train_acc"], label="Train Acc", marker="o")
        if "val_acc" in history:
            ax_acc.plot(history["val_acc"], label="Val Acc", marker="s")
        ax_acc.set_xlabel("Epoch", fontsize=12)
        ax_acc.set_ylabel("Accuracy", fontsize=12)
        ax_acc.set_title("Training Accuracy", fontsize=12, fontweight="bold")
        ax_acc.legend()
        ax_acc.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_class_distribution(
    y: Any,
    labels: Sequence[str] | None = None,
    figsize: tuple[int, int] = (8, 6),
) -> Figure:
    """Plot class sample counts as a bar chart."""
    fig, ax = plt.subplots(figsize=figsize)
    unique, counts = np.unique(y, return_counts=True)

    x_labels = [
        labels[int(idx)] if labels and int(idx) < len(labels) else str(val)
        for idx, val in enumerate(unique)
    ]
    colors = sns.color_palette("husl", len(unique))
    ax.bar(x_labels, counts, color=colors, edgecolor="black", linewidth=1.2)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Class Distribution", fontsize=14, fontweight="bold")

    for idx, count in enumerate(counts):
        ax.text(idx, count, str(count), ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    return fig


def plot_feature_distributions(
    df: pd.DataFrame,
    n_features: int = 6,
    figsize: tuple[int, int] = (12, 8),
) -> Figure:
    """Plot histograms for up to `n_features` numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    count = min(n_features, len(numeric_cols))
    n_rows = max(1, math.ceil(count / 3))

    fig, axes = plt.subplots(n_rows, 3, figsize=figsize, squeeze=False)
    flat_axes = axes.flatten()

    for idx, col in enumerate(numeric_cols[:count]):
        flat_axes[idx].hist(df[col], bins=30, color="steelblue", edgecolor="black", alpha=0.7)
        flat_axes[idx].set_title(f"Distribution of {col}", fontweight="bold")
        flat_axes[idx].set_xlabel("Value")
        flat_axes[idx].set_ylabel("Frequency")

    for idx in range(count, len(flat_axes)):
        flat_axes[idx].axis("off")

    plt.tight_layout()
    return fig


def plot_eeg_signal(
    eeg_data: np.ndarray,
    channel: int = 0,
    start: int = 0,
    end: int | None = None,
    figsize: tuple[int, int] = (12, 4),
    fs: float = 256.0,
) -> Figure:
    """Plot a 1D or single-channel 2D EEG waveform over time."""
    sig = eeg_data[channel, :] if eeg_data.ndim == 2 else eeg_data
    segment = sig[start:end]
    time_axis = np.arange(len(segment)) / fs

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(time_axis, segment, linewidth=1, color="steelblue")
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Amplitude (µV)", fontsize=12)
    ax.set_title(f"EEG Signal - Channel {channel}", fontsize=14, fontweight="bold")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    target_names: Sequence[str] | None = None,
    figsize: tuple[int, int] = (8, 6),
    title: str = "Confusion Matrix",
) -> Figure:
    """Plot a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names if target_names is not None else "auto",
        yticklabels=target_names if target_names is not None else "auto",
        ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_roc_curve(
    y_true: Any,
    y_proba: np.ndarray,
    figsize: tuple[int, int] = (8, 6),
) -> Figure:
    """Plot Receiver Operating Characteristic (ROC) curve for binary classification."""
    if len(np.unique(y_true)) != 2:
        raise ValueError("ROC curve is only supported for binary classification.")

    fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic (ROC) Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def plot_precision_recall_curve(
    y_true: Any,
    y_proba: np.ndarray,
    figsize: tuple[int, int] = (8, 6),
) -> Figure:
    """Plot Precision-Recall curve for binary classification."""
    if len(np.unique(y_true)) != 2:
        raise ValueError("Precision-Recall curve is only supported for binary classification.")

    precision, recall, _ = precision_recall_curve(y_true, y_proba[:, 1])
    pr_auc = auc(recall, precision)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(recall, precision, color="darkorange", lw=2, label=f"PR curve (AUC = {pr_auc:.3f})")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig
