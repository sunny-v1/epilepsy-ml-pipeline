"""EEG signal filtering and artifact-handling utilities."""

from __future__ import annotations

import logging

import numpy as np
from scipy import signal

logger = logging.getLogger(__name__)

_VALID_FILTER_TYPES = {"bandpass", "highpass", "lowpass", "notch"}


def _clip_normalized(freq_hz: float, fs: float) -> float:
    """Convert a cutoff frequency (Hz) to a normalized Nyquist fraction inside (0, 1)."""
    return float(np.clip(freq_hz / (fs / 2.0), 0.001, 0.999))


def apply_notch_filter(
    signal_data: np.ndarray,
    fs: float = 256.0,
    freq: float = 50.0,
    quality: float = 30.0,
) -> np.ndarray:
    """Apply a zero-phase IIR notch filter to suppress power-line interference."""
    arr = np.asarray(signal_data, dtype=float)
    try:
        b, a = signal.iirnotch(freq, quality, fs=fs)
        return signal.filtfilt(b, a, arr)
    except ValueError as exc:
        logger.warning("Notch filter failed (%s); returning original signal.", exc)
        return arr.copy()


def apply_eeg_filter(
    signal_data: np.ndarray,
    fs: float = 256.0,
    filter_type: str = "bandpass",
    lowcut: float = 1.0,
    highcut: float = 50.0,
    order: int = 4,
    notch_freq: float = 50.0,
) -> np.ndarray:
    """
    Apply zero-phase frequency-domain Butterworth or notch filtering to an EEG signal.

    Args:
        signal_data: Input 1D or N-D signal array (filtered along the last axis).
        fs: Sampling frequency in Hz.
        filter_type: One of `'bandpass'`, `'highpass'`, `'lowpass'`, or `'notch'`.
        lowcut: Low cutoff frequency in Hz.
        highcut: High cutoff frequency in Hz.
        order: Butterworth filter order.
        notch_freq: Center frequency in Hz when `filter_type='notch'`.
    """
    if fs <= 0:
        raise ValueError(f"Sampling frequency fs must be positive, got {fs}.")
    if filter_type not in _VALID_FILTER_TYPES:
        raise ValueError(
            f"Unsupported filter_type '{filter_type}'. Choose from {sorted(_VALID_FILTER_TYPES)}."
        )

    arr = np.asarray(signal_data, dtype=float)
    if filter_type == "notch":
        return apply_notch_filter(arr, fs=fs, freq=notch_freq)

    try:
        if filter_type == "bandpass":
            low = _clip_normalized(lowcut, fs)
            high = _clip_normalized(highcut, fs)
            if low >= high:
                low, high = 0.01, 0.99
            b, a = signal.butter(order, [low, high], btype="band")
        elif filter_type == "highpass":
            b, a = signal.butter(order, _clip_normalized(lowcut, fs), btype="high")
        else:  # lowpass
            b, a = signal.butter(order, _clip_normalized(highcut, fs), btype="low")

        return signal.filtfilt(b, a, arr)
    except ValueError as exc:
        logger.warning("EEG filter '%s' failed (%s); returning original signal.", filter_type, exc)
        return arr.copy()


def apply_artifact_removal(
    signal_data: np.ndarray,
    method: str = "zscore",
    threshold: float = 3.0,
    window_size: int = 5,
) -> np.ndarray:
    """
    Detect amplitude outliers and replace them with the median of nearby valid samples.

    Args:
        signal_data: 1D signal array.
        method: `'zscore'` (or `'simple_threshold'`) or `'iqr'`.
        threshold: Multiplier applied to standard deviation or IQR.
        window_size: Half-window radius used to compute replacement medians.
    """
    signal_clean = np.asarray(signal_data, dtype=float).copy()
    if signal_clean.size == 0:
        return signal_clean

    if method in ("zscore", "simple_threshold"):
        mean = np.mean(signal_clean)
        std = np.std(signal_clean)
        if std == 0:
            return signal_clean
        artifact_mask = np.abs(signal_clean - mean) > (threshold * std)
    elif method == "iqr":
        q1, q3 = np.percentile(signal_clean, [25, 75])
        iqr = q3 - q1
        if iqr == 0:
            return signal_clean
        artifact_mask = (signal_clean < q1 - threshold * iqr) | (
            signal_clean > q3 + threshold * iqr
        )
    else:
        raise ValueError(f"Unsupported artifact removal method '{method}'. Use 'zscore' or 'iqr'.")

    if not artifact_mask.any():
        return signal_clean

    valid_indices = np.flatnonzero(~artifact_mask)
    if valid_indices.size == 0:
        return signal_clean

    for idx in np.flatnonzero(artifact_mask):
        start = max(0, idx - window_size)
        end = min(len(signal_clean), idx + window_size + 1)
        local_valid = signal_clean[start:end][~artifact_mask[start:end]]
        if local_valid.size > 0:
            signal_clean[idx] = np.median(local_valid)
        else:
            nearest = valid_indices[np.argmin(np.abs(valid_indices - idx))]
            signal_clean[idx] = signal_clean[nearest]

    return signal_clean


def common_average_reference(eeg_data: np.ndarray) -> np.ndarray:
    """Subtract the across-channel mean from 2D EEG data `(n_channels, n_timepoints)`."""
    arr = np.asarray(eeg_data, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (n_channels, n_timepoints), got {arr.ndim}D.")
    return arr - np.mean(arr, axis=0, keepdims=True)
