"""Data loading utilities for epilepsy and public biomedical datasets."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EPILEPSY_CSV = REPO_ROOT / "data" / "epileptic_seizure.csv"

_PUBLIC_DATASET_SPECS: dict[str, dict[str, Any]] = {
    "breast_cancer": {
        "loader": load_breast_cancer,
        "display_name": "Breast Cancer Wisconsin (Diagnostic)",
        "source": "UCI ML Repository",
        "url": "https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)",
        "paper": "Wolberg, Street, Mangasarian (1995)",
    },
    "wine": {
        "loader": load_wine,
        "display_name": "Wine Classification",
        "source": "UCI ML Repository",
        "url": "https://archive.ics.uci.edu/ml/datasets/Wine",
        "paper": "Aeberhard, Coomans, De Vel (1992)",
    },
    "iris": {
        "loader": load_iris,
        "display_name": "Iris Flower Dataset",
        "source": "UCI ML Repository",
        "url": "https://archive.ics.uci.edu/ml/datasets/Iris",
        "paper": "Fisher (1936)",
    },
    "digits": {
        "loader": load_digits,
        "display_name": "Optical Recognition of Handwritten Digits",
        "source": "UCI ML Repository",
        "url": "https://archive.ics.uci.edu/ml/datasets/Optical+Recognition+of+Handwritten+Digits",
        "paper": "Alpaydin, Kaynak (1995)",
    },
}


def get_dataset_info(name: str | None = None) -> dict[str, Any]:
    """Return metadata summary for all supported public datasets or a specific one."""
    info = {
        key: {k: v for k, v in spec.items() if k != "loader"}
        for key, spec in _PUBLIC_DATASET_SPECS.items()
    }
    if name is None:
        return info
    if name not in info:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(info)}")
    return info[name]


def _build_metadata(
    df: pd.DataFrame,
    name: str,
    source: str,
    class_names: list[str] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a standardized metadata dictionary for any loaded dataset."""
    has_target = "target" in df.columns
    feature_names = [col for col in df.columns if col != "target"]

    metadata: dict[str, Any] = {
        "name": name,
        "n_samples": len(df),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "source": source,
    }
    if has_target:
        y = df["target"]
        n_classes = int(y.nunique())
        resolved_names = class_names or [str(label) for label in sorted(y.unique())]
        metadata.update(
            {
                "n_classes": n_classes,
                "class_names": resolved_names,
                "class_distribution": {str(k): int(v) for k, v in y.value_counts().items()},
            }
        )
    metadata.update(extra)
    return metadata


def load_public_dataset(name: str = "breast_cancer") -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load a bundled UCI benchmark dataset as a DataFrame with a `target` column.

    Args:
        name: One of `'breast_cancer'`, `'wine'`, `'iris'`, or `'digits'`.

    Returns:
        Tuple of `(dataframe, metadata)`.
    """
    if name not in _PUBLIC_DATASET_SPECS:
        raise ValueError(
            f"Dataset '{name}' not found. Available: {list(_PUBLIC_DATASET_SPECS)}"
        )

    spec = _PUBLIC_DATASET_SPECS[name]
    raw = spec["loader"]()
    X = pd.DataFrame(raw.data, columns=list(raw.feature_names))
    y = pd.Series(raw.target, name="target")
    df = pd.concat([X, y], axis=1)

    class_names = [str(t) for t in raw.target_names]
    metadata = _build_metadata(
        df,
        name=name,
        source=spec["source"],
        class_names=class_names,
        display_name=spec["display_name"],
        url=spec["url"],
        paper=spec["paper"],
        description=raw.DESCR,
    )
    return df, metadata


def _normalize_target_column(df: pd.DataFrame) -> pd.DataFrame:
    """Drop index artifacts and rename the label column to `target`."""
    cleaned = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed:")])
    for col in ("target", "class", "y", "label"):
        if col in cleaned.columns:
            return cleaned.rename(columns={col: "target"})

    last_col = cleaned.columns[-1]
    if pd.api.types.is_numeric_dtype(cleaned[last_col]):
        return cleaned.rename(columns={last_col: "target"})
    return cleaned


def _fetch_epileptic_from_openml() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch the UCI Epileptic Seizure Recognition dataset from OpenML."""
    import openml

    dlist = openml.datasets.list_datasets(output_format="dataframe")
    matches = dlist[dlist["name"].str.contains("epileptic", case=False, na=False)]
    if matches.empty:
        raise RuntimeError("No OpenML dataset name contains 'epileptic'.")

    did = int(matches.iloc[0]["did"])
    ds = openml.datasets.get_dataset(did)
    X, y, *_ = ds.get_data(target=ds.default_target_attribute)

    if y is None:
        if not (isinstance(X, pd.DataFrame) and X.shape[1] > 0):
            raise RuntimeError("OpenML dataset had no target column.")
        X, y = X.iloc[:, :-1], X.iloc[:, -1]

    df = _normalize_target_column(
        pd.concat([pd.DataFrame(X), pd.Series(y, name="target")], axis=1)
    )
    meta = _build_metadata(
        df,
        name=ds.name or "epileptic_seizure",
        source="openml",
        openml_id=did,
    )
    return df, meta


def load_epileptic_seizure(
    local_path: str | Path | None = None,
    openml_lookup: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load the Epileptic Seizure Recognition dataset (UCI).

    Prefers a local CSV (`local_path` or `data/epileptic_seizure.csv`). When absent
    and `openml_lookup` is True, falls back to fetching from OpenML.
    """
    csv_path = Path(local_path) if local_path else DEFAULT_EPILEPSY_CSV

    if csv_path.exists():
        df = _normalize_target_column(pd.read_csv(csv_path))
        meta = _build_metadata(df, name="epileptic_seizure", source=str(csv_path))
        return df, meta

    if not openml_lookup:
        raise FileNotFoundError(
            "Local Epileptic Seizure CSV not found and OpenML lookup is disabled. "
            f"Expected file at: {csv_path}"
        )

    try:
        return _fetch_epileptic_from_openml()
    except Exception as exc:
        logger.debug("OpenML fetch failed for epileptic seizure dataset: %s", exc)
        raise FileNotFoundError(
            "Could not find local CSV and OpenML fetch failed. "
            "Download the UCI Epileptic Seizure Recognition CSV and save it to "
            f"{DEFAULT_EPILEPSY_CSV}. Original error: {exc}"
        ) from exc
