"""Portfolio accounting for a sequence of target weights.

The portfolio is rebalanced to the target weights w_t at the start of every period t and earns
r_t = w_t' y_t. Between rebalances the weights drift with returns, so the trades at t are
w_t - w_{t-1}^drift with w_{t-1}^drift = w_{t-1} * (1 + y_{t-1}) / (1 + r_{t-1}). The first
rebalance buys the whole portfolio from cash.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from e2edro.utils.validation import check_index


def drifted_weights(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Weights at the end of each period after drifting with that period's returns.

    Args:
        weights: Target weights set at the start of each period (dates x assets).
        returns: Asset returns of the same periods.

    Returns:
        End-of-period weights (dates x assets).
    """
    grown = weights * (1.0 + returns)
    return grown.div(grown.sum(axis=1), axis=0)


def account(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Returns and turnover of a rebalanced portfolio.

    Args:
        weights: Target weights per period (dates x assets).
        returns: Asset returns per period, same index and columns as weights.

    Returns:
        DataFrame indexed by date with columns return and turnover.
    """
    if not weights.index.equals(returns.index):
        raise ValueError("weights and returns must share the same index.")
    check_index("weights", returns.columns, weights.columns)
    returns = returns[weights.columns]
    portfolio_return = (weights * returns).sum(axis=1)
    before = drifted_weights(weights, returns).shift(1)
    before.iloc[0] = 0.0  # the first rebalance buys from cash
    trades = weights - before
    out = pd.DataFrame(
        {"return": portfolio_return, "turnover": trades.abs().sum(axis=1)},
        index=weights.index,
    )
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Portfolio accounting produced non-finite values.")
    return out
