"""Synthetic factor-model returns with jumps (paper, Section 3.3, Experiment 5).

    y_t = alpha + B x_t + xi_t + kappa_t * omega_t,

with alpha ~ U(0, alpha_max), B_ij ~ N(0, beta_std^2), Gaussian noise xi_t ~ N(0, noise_std^2),
exponential jump sizes omega_t ~ Exp(mean jump_mean), and jump signs kappa_t in {-1, 0, 1} with
probabilities (p_jump / 2, 1 - p_jump, p_jump / 2), independently per asset and period.

Interpretation choices (the paper does not pin them down):
- "Uncorrelated zero-mean Brownian motion" features are taken as Brownian increments, i.e. IID
  N(0, feature_std^2) per feature, so that returns are stationary.
- The 0.015 in N(0, 0.015) is a standard deviation, and Exp(0.015) has mean 0.015.
- Row t of the features predicts row t of the returns (the model's own pairing), so the generated
  X and Y are already aligned for SeriesData.from_frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticConfig:
    """Parameters of the synthetic return process (defaults from the paper's description).

    Args:
        n_assets: Number of assets n.
        n_features: Number of features m.
        n_rows: Number of periods.
        alpha_max: Upper bound of the uniform intercepts.
        beta_std: Standard deviation of the factor loadings.
        feature_std: Standard deviation of the feature increments.
        noise_std: Standard deviation of the Gaussian noise.
        jump_mean: Mean of the exponential jump sizes.
        p_jump: Probability of a jump (half up, half down).
        start: First period-end date (weekly dates are attached for convenience).
        seed: Seed of the numpy generator.
    """

    n_assets: int = 10
    n_features: int = 5
    n_rows: int = 1200
    alpha_max: float = 0.015
    beta_std: float = 0.015
    feature_std: float = 1.0
    noise_std: float = 0.015
    jump_mean: float = 0.015
    p_jump: float = 0.3
    start: str = "2000-01-07"
    seed: int = 100

    def __post_init__(self) -> None:
        if min(self.n_assets, self.n_features, self.n_rows) < 1:
            raise ValueError("Sizes must be positive.")
        if not 0 <= self.p_jump <= 1:
            raise ValueError("p_jump must be in [0, 1].")


def generate_synthetic(config: SyntheticConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw features and returns from the synthetic process.

    Args:
        config: Process parameters.

    Returns:
        (X, Y): features (n_rows x m) and returns (n_rows x n), weekly-dated, row-aligned.
    """
    c = config if config is not None else SyntheticConfig()
    rng = np.random.default_rng(c.seed)
    alpha = rng.uniform(0.0, c.alpha_max, c.n_assets)
    loadings = rng.normal(0.0, c.beta_std, (c.n_features, c.n_assets))
    X = rng.normal(0.0, c.feature_std, (c.n_rows, c.n_features))
    noise = rng.normal(0.0, c.noise_std, (c.n_rows, c.n_assets))
    signs = rng.choice(
        [-1.0, 0.0, 1.0], size=(c.n_rows, c.n_assets), p=[c.p_jump / 2, 1 - c.p_jump, c.p_jump / 2]
    )
    jumps = signs * rng.exponential(c.jump_mean, (c.n_rows, c.n_assets))
    Y = alpha + X @ loadings + noise + jumps
    dates = pd.date_range(c.start, periods=c.n_rows, freq="W-FRI", name="date")
    features = [f"x{i + 1}" for i in range(c.n_features)]
    assets = [f"asset{i + 1}" for i in range(c.n_assets)]
    return pd.DataFrame(X, index=dates, columns=features), pd.DataFrame(
        Y, index=dates, columns=assets
    )
