"""Command-line interface for running the Epilepsy ML pipeline."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

from src.models.classical import get_model_list
from src.pipeline import PipelineConfig, run_pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="epilepsy-pipeline",
        description="Run the Epilepsy ML training and evaluation pipeline.",
    )
    parser.add_argument(
        "--dataset",
        default="epileptic_seizure",
        choices=["epileptic_seizure", "breast_cancer", "wine", "iris", "digits"],
        help="Primary dataset to load (defaults to epileptic_seizure with fallback).",
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help="Optional path to local epileptic seizure CSV.",
    )
    parser.add_argument(
        "--no-openml",
        action="store_true",
        help="Disable OpenML lookup if the local CSV is absent.",
    )
    parser.add_argument(
        "--model",
        default="random_forest",
        choices=get_model_list(),
        help="Classical classifier to train.",
    )
    parser.add_argument(
        "--k-best",
        type=int,
        default=None,
        help="Number of features selected by ANOVA F-test (default: adaptive).",
    )
    parser.add_argument(
        "--include-deep",
        action="store_true",
        help="Also train and evaluate the PyTorch SimpleMLP model.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs for PyTorch MLP.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = PipelineConfig(
        dataset=args.dataset,
        data_path=args.data_path,
        openml_lookup=not args.no_openml,
        model=args.model,
        k_best=args.k_best,
        include_deep=args.include_deep,
        epochs=args.epochs,
        seed=args.seed,
    )
    results = run_pipeline(config)

    cm = results["classical_metrics"]
    print(f"Dataset: {results['dataset']} ({results['n_samples']} samples)")
    print(
        f"Features: {results['n_engineered_features']} engineered -> "
        f"{results['n_selected_features']} selected"
    )
    print(
        f"Classical ({results['classical_model']}): "
        f"accuracy={cm['accuracy']:.4f} f1={cm['f1_score']:.4f}"
        + (f" roc_auc={cm['roc_auc']:.4f}" if "roc_auc" in cm else "")
    )
    if "deep_metrics" in results:
        dm = results["deep_metrics"]
        print(
            f"Deep (SimpleMLP): "
            f"accuracy={dm['accuracy']:.4f} f1={dm['f1_score']:.4f}"
            + (f" roc_auc={dm['roc_auc']:.4f}" if "roc_auc" in dm else "")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
