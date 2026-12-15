"""Vectorized tabular feature engineering utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


def _numeric_values(df: pd.DataFrame) -> np.ndarray:
    numeric = df.select_dtypes(include=[np.number])
    if numeric.empty:
        raise ValueError("Input DataFrame must contain at least one numeric column.")
    return numeric.to_numpy(dtype=float)


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append row-wise ratio and aggregate features computed from the input numeric columns."""
    engineered = df.copy()
    values = _numeric_values(df)

    if values.shape[1] >= 2:
        row_mean = np.mean(values, axis=1)
        row_std = np.std(values, axis=1, ddof=1)
        row_min = np.min(values, axis=1)
        row_max = np.max(values, axis=1)
        row_median = np.median(values, axis=1)

        safe_min = np.where(row_min == 0, 1e-8, row_min)
        engineered["mean_div_std"] = row_mean / (row_std + 1e-8)
        engineered["max_div_min"] = row_max / safe_min
        engineered["cv"] = row_std / (np.abs(row_mean) + 1e-8)
        engineered["range_div_median"] = (row_max - row_min) / (np.abs(row_median) + 1e-8)

    engineered["row_sum"] = np.sum(values, axis=1)
    engineered["row_l2_norm"] = np.linalg.norm(values, axis=1)
    return engineered


def add_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append vectorized higher-order moments, quantiles, and Shannon entropy."""
    engineered = df.copy()
    values = _numeric_values(df)

    q25 = np.quantile(values, 0.25, axis=1)
    q50 = np.quantile(values, 0.50, axis=1)
    q75 = np.quantile(values, 0.75, axis=1)

    abs_vals = np.abs(values)
    totals = np.sum(abs_vals, axis=1, keepdims=True) + 1e-12
    probs = abs_vals / totals
    entropy = -np.sum(probs * np.log(probs + 1e-12), axis=1)

    engineered["skewness"] = np.nan_to_num(skew(values, axis=1), nan=0.0)
    engineered["kurtosis"] = np.nan_to_num(kurtosis(values, axis=1), nan=0.0)
    engineered["q25"] = q25
    engineered["q50"] = q50
    engineered["q75"] = q75
    engineered["iqr"] = q75 - q25
    engineered["entropy"] = entropy
    return engineered


def add_interaction_features(df: pd.DataFrame, n_interactions: int = 5) -> pd.DataFrame:
    """Append pairwise product interactions among the highest-variance numeric features."""
    engineered = df.copy()
    variances = df.select_dtypes(include=[np.number]).var()
    top_features = variances.nlargest(min(n_interactions, len(variances))).index.tolist()

    for i, feat1 in enumerate(top_features):
        for feat2 in top_features[i + 1 :]:
            engineered[f"{feat1}_x_{feat2}"] = df[feat1] * df[feat2]
    return engineered


def enrich_features(
    df: pd.DataFrame,
    include_statistical: bool = True,
    include_interactions: bool = False,
    n_interactions: int = 3,
) -> pd.DataFrame:
    """
    Compute engineered summary columns from the raw input features without cross-contaminating
    statistics across newly derived columns.
    """
    parts = [df.copy()]

    ratio_df = add_ratio_features(df)
    new_ratio_cols = [c for c in ratio_df.columns if c not in df.columns]
    if new_ratio_cols:
        parts.append(ratio_df[new_ratio_cols])

    if include_statistical:
        stat_df = add_statistical_features(df)
        new_stat_cols = [c for c in stat_df.columns if c not in df.columns]
        if new_stat_cols:
            parts.append(stat_df[new_stat_cols])

    if include_interactions:
        inter_df = add_interaction_features(df, n_interactions=n_interactions)
        new_inter_cols = [c for c in inter_df.columns if c not in df.columns]
        if new_inter_cols:
            parts.append(inter_df[new_inter_cols])

    return pd.concat(parts, axis=1)
