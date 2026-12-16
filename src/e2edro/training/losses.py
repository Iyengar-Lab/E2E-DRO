"""Task losses: out-of-sample performance of the decision plus prediction accuracy.

For a decision z_t and the realized returns y_t, ..., y_{t+h-1} of the look-ahead window, the
per-sample task loss is

    l_task = l_perf(z_t, y_t..y_{t+h-1}) + pred_loss_weight * l_mse(y_hat_t, y_t),

with l_mse = (1/n) ||y_t - y_hat_t||^2 (paper, eqs. 6-7 and Section 3.1). The training objective
is the average of l_task over the decision dates (paper, Algorithm 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from e2edro.enums import PerformanceLoss


@dataclass(frozen=True)
class LossConfig:
    """Task-loss configuration.

    Args:
        performance: Performance part of the loss.
        horizon: Look-ahead periods h (13 weeks = one quarter in the paper).
        pred_loss_weight: Weight of the prediction MSE (0.5 in the paper's text).
    """

    performance: PerformanceLoss = PerformanceLoss.SHARPE
    horizon: int = 13
    pred_loss_weight: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "performance", PerformanceLoss(self.performance))
        min_horizon = 1 if self.performance is PerformanceLoss.RETURN else 2
        if self.horizon < min_horizon:
            raise ValueError(f"{self.performance} needs horizon >= {min_horizon}.")
        if self.pred_loss_weight < 0:
            raise ValueError("pred_loss_weight must be non-negative.")


def portfolio_returns(z: torch.Tensor, lookahead: torch.Tensor) -> torch.Tensor:
    """Returns of each portfolio over its look-ahead window.

    Args:
        z: Portfolios, shape (B, n).
        lookahead: Realized returns, shape (B, h, n).

    Returns:
        Tensor of shape (B, h).
    """
    return torch.einsum("bhn,bn->bh", lookahead, z)


def performance_loss(
    z: torch.Tensor, lookahead: torch.Tensor, kind: PerformanceLoss | str
) -> torch.Tensor:
    """Per-sample performance loss (lower is better).

    Args:
        z: Portfolios, shape (B, n).
        lookahead: Realized returns, shape (B, h, n).
        kind: Performance loss type.

    Returns:
        Tensor of shape (B,).
    """
    kind = PerformanceLoss(kind)
    rets = portfolio_returns(z, lookahead)
    if kind is PerformanceLoss.SHARPE:
        return -rets.mean(dim=1) / rets.std(dim=1)
    if kind is PerformanceLoss.RETURN:
        return -rets[:, 0]
    return -rets[:, 0] / rets.std(dim=1)


def task_loss(
    z: torch.Tensor, y_hat: torch.Tensor, lookahead: torch.Tensor, config: LossConfig
) -> torch.Tensor:
    """Per-sample task loss.

    Args:
        z: Portfolios, shape (B, n).
        y_hat: Predictions, shape (B, n).
        lookahead: Realized returns of the look-ahead windows, shape (B, h, n).
        config: Loss configuration.

    Returns:
        Tensor of shape (B,).
    """
    loss = performance_loss(z, lookahead, config.performance)
    if config.pred_loss_weight > 0:
        mse = ((y_hat - lookahead[:, 0]) ** 2).mean(dim=1)
        loss = loss + config.pred_loss_weight * mse
    return loss
