"""PyTorch neural network architectures for tabular and EEG time-series classification."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


def _build_mlp_layers(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    dropout: float | Sequence[float] = 0.3,
    use_batchnorm: bool = False,
) -> nn.Sequential:
    """Build a feed-forward MLP block sequence ending in a linear output layer."""
    if isinstance(dropout, (int, float)):
        dropouts = [float(dropout)] * len(hidden_dims)
    else:
        if len(dropout) != len(hidden_dims):
            raise ValueError("Length of `dropout` sequence must match `hidden_dims`.")
        dropouts = [float(d) for d in dropout]

    layers: list[nn.Module] = []
    prev_dim = input_dim
    for hidden_dim, drop_rate in zip(hidden_dims, dropouts):
        layers.append(nn.Linear(prev_dim, hidden_dim))
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.ReLU())
        if drop_rate > 0:
            layers.append(nn.Dropout(drop_rate))
        prev_dim = hidden_dim

    layers.append(nn.Linear(prev_dim, output_dim))
    return nn.Sequential(*layers)


class SimpleMLP(nn.Module):
    """Configurable Multi-Layer Perceptron for tabular data."""

    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = _build_mlp_layers(input_dim, hidden_dims, n_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepMLP(nn.Module):
    """Deep Multi-Layer Perceptron with BatchNorm and progressive dropout."""

    def __init__(self, input_dim: int, n_classes: int) -> None:
        super().__init__()
        self.net = _build_mlp_layers(
            input_dim,
            hidden_dims=(256, 128, 64, 32),
            output_dim=n_classes,
            dropout=(0.3, 0.3, 0.2, 0.2),
            use_batchnorm=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvNet1D(nn.Module):
    """1D Convolutional Neural Network for multi-channel EEG time-series data."""

    def __init__(self, input_channels: int, n_classes: int, pooled_length: int = 4) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(pooled_length),
            nn.Dropout(0.2),
        )
        self.fc = _build_mlp_layers(
            128 * pooled_length,
            hidden_dims=(256, 128),
            output_dim=n_classes,
            dropout=(0.3, 0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.flatten(1)
        return self.fc(x)


class AttentionBlock(nn.Module):
    """Scaled dot-product self-attention block."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.scale = dim**-0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_weights = torch.softmax(scores, dim=-1)
        return torch.matmul(attn_weights, v)


class AttentionMLP(nn.Module):
    """Tabular MLP applying multi-token self-attention over latent feature groups."""

    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        num_tokens: int = 8,
        token_dim: int = 16,
    ) -> None:
        super().__init__()
        embed_dim = num_tokens * token_dim
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.embedding = nn.Linear(input_dim, embed_dim)
        self.attention = AttentionBlock(token_dim)
        self.fc = _build_mlp_layers(
            embed_dim,
            hidden_dims=(64, 32),
            output_dim=n_classes,
            dropout=(0.3, 0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        embedded = self.embedding(x).view(batch_size, self.num_tokens, self.token_dim)
        attended = self.attention(embedded).reshape(batch_size, -1)
        return self.fc(attended)


class ResidualBlock(nn.Module):
    """Two-layer residual block with BatchNorm and skip connection."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.block(x) + x)


class ResidualMLP(nn.Module):
    """MLP with stacked residual skip blocks."""

    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden_dim: int = 128,
        num_blocks: int = 3,
    ) -> None:
        super().__init__()
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.residual_blocks = nn.Sequential(*(ResidualBlock(hidden_dim) for _ in range(num_blocks)))
        self.output_layer = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(x)
        x = self.residual_blocks(x)
        return self.output_layer(x)


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
