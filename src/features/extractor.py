"""Time-domain, spectral, bandpower, Hjorth, and wavelet feature extraction for EEG signals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pywt
from scipy.fft import fft
from scipy.signal import welch
from scipy.stats import kurtosis, skew

DEFAULT_EEG_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 100.0),
}


def _shannon_entropy(values: np.ndarray) -> float:
    """Compute normalized Shannon entropy of absolute signal amplitudes."""
    abs_vals = np.abs(values)
    total = np.sum(abs_vals)
    if total <= 0:
        return 0.0
    probs = abs_vals / total
    return float(-np.sum(probs * np.log(probs + 1e-12)))


class SignalFeatureExtractor:
    """Extract deterministic feature vectors from 1D, 2D, or 3D time-series signals."""

    @staticmethod
    def time_domain_features(x: np.ndarray) -> dict[str, float]:
        """Extract time-domain statistical features."""
        arr = np.asarray(x, dtype=float)
        if arr.size == 0:
            raise ValueError("Cannot extract time-domain features from an empty signal.")

        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "var": float(np.var(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "median": float(np.median(arr)),
            "skewness": float(skew(arr)),
            "kurtosis": float(kurtosis(arr)),
            "peak_to_peak": float(np.ptp(arr)),
            "rms": float(np.sqrt(np.mean(arr**2))),
            "energy": float(np.sum(arr**2)),
            "entropy": _shannon_entropy(arr),
        }

    @staticmethod
    def hjorth_parameters(x: np.ndarray) -> dict[str, float]:
        """Calculate Hjorth parameters (activity, mobility, complexity)."""
        arr = np.asarray(x, dtype=float)
        dx = np.diff(arr)
        ddx = np.diff(dx)

        activity = float(np.var(arr))
        var_dx = float(np.var(dx)) if dx.size > 0 else 0.0
        mobility = float(np.sqrt(var_dx / activity)) if activity > 0 else 0.0
        complexity = (
            float(np.sqrt(np.var(ddx) / var_dx) / mobility)
            if ddx.size > 0 and var_dx > 0 and mobility > 0
            else 0.0
        )

        return {
            "hjorth_activity": activity,
            "hjorth_mobility": mobility,
            "hjorth_complexity": complexity,
        }

    @staticmethod
    def frequency_domain_features(
        x: np.ndarray,
        fs: float = 1.0,
        bands: dict[str, tuple[float, float]] | None = None,
    ) -> dict[str, float]:
        """Extract Welch PSD, EEG bandpower, and FFT spectral summary features."""
        arr = np.asarray(x, dtype=float)
        freqs, psd = welch(arr, fs=fs, nperseg=min(256, len(arr)))
        psd_sum = float(np.sum(psd))

        if psd_sum > 0:
            centroid = float(np.sum(freqs * psd) / psd_sum)
            bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * psd) / psd_sum))
        else:
            centroid = 0.0
            bandwidth = 0.0

        features: dict[str, float] = {
            "psd_mean": float(np.mean(psd)) if psd.size else 0.0,
            "psd_std": float(np.std(psd)) if psd.size else 0.0,
            "psd_max": float(np.max(psd)) if psd.size else 0.0,
            "psd_energy": psd_sum,
            "spectral_centroid": centroid,
            "spectral_bandwidth": bandwidth,
        }

        target_bands = DEFAULT_EEG_BANDS if bands is None else bands
        for band_name, (low, high) in target_bands.items():
            mask = (freqs >= low) & (freqs <= high)
            features[f"bandpow_{band_name}"] = (
                float(np.trapezoid(psd[mask], freqs[mask])) if mask.any() else 0.0
            )

        fft_vals = np.abs(fft(arr))
        features["fft_mean"] = float(np.mean(fft_vals))
        features["fft_std"] = float(np.std(fft_vals))
        features["fft_max"] = float(np.max(fft_vals))
        return features

    @staticmethod
    def wavelet_features(
        x: np.ndarray,
        wavelet: str = "db4",
        level: int = 3,
    ) -> dict[str, float]:
        """Extract multi-level discrete wavelet decomposition statistics."""
        arr = np.asarray(x, dtype=float)
        max_level = pywt.dwt_max_level(len(arr), pywt.Wavelet(wavelet).dec_len)
        effective_level = min(level, max_level)
        if effective_level < 1:
            coeffs = [arr] + [np.zeros(1, dtype=float) for _ in range(level)]
        else:
            coeffs = pywt.wavedec(arr, wavelet, level=effective_level)
            while len(coeffs) < level + 1:
                coeffs.append(np.zeros(1, dtype=float))

        features: dict[str, float] = {}
        for idx, coeff in enumerate(coeffs):
            prefix = "wavelet_a" if idx == 0 else f"wavelet_d{idx}"
            features[f"{prefix}_mean"] = float(np.mean(coeff))
            features[f"{prefix}_std"] = float(np.std(coeff))
            features[f"{prefix}_energy"] = float(np.sum(coeff**2))
            features[f"{prefix}_entropy"] = _shannon_entropy(coeff)
        return features

    @staticmethod
    def zero_crossings(x: np.ndarray) -> dict[str, float]:
        """Calculate zero crossing count and normalized rate."""
        arr = np.asarray(x, dtype=float)
        crossings = float(np.sum(np.abs(np.diff(np.sign(arr)))) / 2.0)
        return {
            "zero_crossing_rate": crossings / len(arr) if len(arr) > 0 else 0.0,
            "zero_crossings": crossings,
        }

    @classmethod
    def extract_feature_dict(
        cls,
        x: np.ndarray,
        fs: float = 1.0,
        include_wavelets: bool = True,
    ) -> dict[str, float]:
        """Extract all features as a sorted name-to-value dictionary."""
        features: dict[str, float] = {}
        features.update(cls.time_domain_features(x))
        features.update(cls.hjorth_parameters(x))
        features.update(cls.zero_crossings(x))
        features.update(cls.frequency_domain_features(x, fs=fs))
        if include_wavelets:
            features.update(cls.wavelet_features(x))
        return {k: features[k] for k in sorted(features)}

    @classmethod
    def extract_all_features(
        cls,
        x: np.ndarray,
        fs: float = 1.0,
        include_wavelets: bool = True,
    ) -> np.ndarray:
        """Extract all features from a 1D signal as a finite float64 vector."""
        features = cls.extract_feature_dict(x, fs=fs, include_wavelets=include_wavelets)
        vector = np.array(list(features.values()), dtype=float)
        return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)

    @classmethod
    def get_feature_names(cls, include_wavelets: bool = True) -> list[str]:
        """Return feature names matching the exact column order of `extract_all_features`."""
        return list(cls.extract_feature_dict(np.zeros(64), fs=1.0, include_wavelets=include_wavelets))

    @classmethod
    def extract_batch(
        cls,
        signals: np.ndarray,
        fs: float = 256.0,
        include_wavelets: bool = False,
    ) -> pd.DataFrame:
        """
        Convert 2D `(n_samples, n_timepoints)` or 3D `(n_samples, n_channels, n_timepoints)`
        EEG arrays into a labeled 2D tabular feature DataFrame.
        """
        arr = np.asarray(signals, dtype=float)
        base_names = cls.get_feature_names(include_wavelets=include_wavelets)

        if arr.ndim == 2:
            rows = [
                cls.extract_all_features(sample, fs=fs, include_wavelets=include_wavelets)
                for sample in arr
            ]
            return pd.DataFrame(rows, columns=base_names)

        if arr.ndim == 3:
            n_channels = arr.shape[1]
            col_names = [f"ch{ch}_{name}" for ch in range(n_channels) for name in base_names]
            rows = [
                np.concatenate(
                    [
                        cls.extract_all_features(
                            sample[ch], fs=fs, include_wavelets=include_wavelets
                        )
                        for ch in range(n_channels)
                    ]
                )
                for sample in arr
            ]
            return pd.DataFrame(rows, columns=col_names)

        raise ValueError(f"Expected 2D or 3D signal array, got {arr.ndim}D.")
