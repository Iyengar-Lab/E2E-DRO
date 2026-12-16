"""Prediction layers g_theta: features x_t -> predicted asset returns y_hat_t."""

from __future__ import annotations

import torch
from torch import nn

from e2edro.enums import PredictorType


class LinearPredictor(nn.Linear):
    """Linear prediction layer y_hat = W x + b, with an ordinary least squares initializer.

    Args:
        n_features: Number of features m.
        n_assets: Number of assets n.
    """

    def __init__(self, n_features: int, n_assets: int) -> None:
        super().__init__(n_features, n_assets, dtype=torch.float64)

    @torch.no_grad()
    def fit_ols(self, X: torch.Tensor, Y: torch.Tensor) -> None:
        """Set the weights to the OLS fit of Y on [1, X] (with intercept).

        Args:
            X: Features, shape (N, m), one row per observation (week).
            Y: Targets, shape (N, n).
        """
        design = torch.cat([torch.ones(X.shape[0], 1, dtype=X.dtype), X], dim=1)
        coef = torch.linalg.lstsq(design, Y).solution  # (m + 1, n)
        self.bias.copy_(coef[0])
        self.weight.copy_(coef[1:].T)


def _mlp(sizes: list[int]) -> nn.Sequential:
    """Fully connected ReLU network through the given layer sizes (no activation at the end)."""
    layers: list[nn.Module] = []
    for i, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        layers.append(nn.Linear(fan_in, fan_out, dtype=torch.float64))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def build_predictor(kind: PredictorType | str, n_features: int, n_assets: int) -> nn.Module:
    """Build a prediction layer.

    The network widths follow the original code: hidden layers of int(0.5 (m + n)) and, for the
    three-layer network, int(0.6 (m + n)) units, then n units, then a linear output layer.

    Args:
        kind: Predictor architecture.
        n_features: Number of features m.
        n_assets: Number of assets n.

    Returns:
        A float64 nn.Module mapping (..., m) to (..., n).
    """
    kind = PredictorType(kind)
    if kind is PredictorType.LINEAR:
        return LinearPredictor(n_features, n_assets)
    h1 = int(0.5 * (n_features + n_assets))
    if kind is PredictorType.MLP2:
        return _mlp([n_features, h1, n_assets, n_assets])
    h2 = int(0.6 * (n_features + n_assets))
    return _mlp([n_features, h1, h2, n_assets, n_assets])
