"""Classical and deep learning models."""

from src.models.classical import (
    get_model_info,
    get_model_list,
    make_classical_model,
    make_clustering_model,
    make_ensemble_model,
    make_stacking_model,
)
from src.models.deep import (
    AttentionBlock,
    AttentionMLP,
    ConvNet1D,
    DeepMLP,
    ResidualBlock,
    ResidualMLP,
    SimpleMLP,
    count_parameters,
    get_device,
)

__all__ = [
    "AttentionBlock",
    "AttentionMLP",
    "ConvNet1D",
    "DeepMLP",
    "ResidualBlock",
    "ResidualMLP",
    "SimpleMLP",
    "count_parameters",
    "get_device",
    "get_model_info",
    "get_model_list",
    "make_classical_model",
    "make_clustering_model",
    "make_ensemble_model",
    "make_stacking_model",
]
