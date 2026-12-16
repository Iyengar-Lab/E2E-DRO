"""String enumerations for the model components.

Members are strings, so ``LayerType.HELLINGER == "hellinger"`` and either form can be passed
wherever a member is expected. The values are the keys used in configs, model names and saved
results.
"""

from __future__ import annotations

from enum import StrEnum


class LayerType(StrEnum):
    """Names of the built-in optimization layers (see e2edro.layers; new layers can be registered
    under other names).

    BASE maximizes the predicted return; NOMINAL trades off the deviation risk of past prediction
    errors (uniform weights) against the predicted return; HELLINGER and TV replace the uniform
    weights by the worst case over a phi-divergence ball (distributionally robust layers).
    """

    BASE = "base"
    """max y_hat' z over the long-only simplex (paper, system (iii))."""
    NOMINAL = "nominal"
    """min f(z, q) - gamma * y_hat' z with uniform q (paper, eq. 2)."""
    HELLINGER = "hellinger"
    """Robust layer with a Hellinger-distance ambiguity set (paper, eq. 4 and Appendix A.1)."""
    TV = "tv"
    """Robust layer with a total-variation (variational) distance set (paper, Appendix A.2)."""


class RiskMeasure(StrEnum):
    """Per-scenario deviation function R in the deviation risk measure (paper, Prop. 2.1)."""

    VARIANCE = "variance"
    """R(x) = x^2: the deviation risk measure is the variance of the portfolio error."""
    MAD = "mad"
    """R(x) = |x|: the deviation risk measure is a mean absolute deviation."""


class PredictorType(StrEnum):
    """Prediction layer architecture."""

    LINEAR = "linear"
    """Linear model y_hat = W x + b (initialized to OLS in the paper's experiments)."""
    MLP2 = "mlp2"
    """Fully connected ReLU network with two hidden layers (paper, Experiment 5)."""
    MLP3 = "mlp3"
    """Fully connected ReLU network with three hidden layers (paper, Experiment 5)."""


class PerformanceLoss(StrEnum):
    """Out-of-sample performance part of the task loss, evaluated on the look-ahead window."""

    SHARPE = "sharpe"
    """Negative Sharpe ratio, mean / std of the portfolio returns (paper, eq. 7)."""
    RETURN = "return"
    """Negative portfolio return of the first look-ahead period."""
    RETURN_OVER_VOL = "return_over_vol"
    """Negative first-period return divided by the look-ahead volatility."""
