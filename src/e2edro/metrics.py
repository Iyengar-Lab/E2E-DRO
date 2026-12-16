"""Performance metrics (single source of truth for the formulas).

Conventions follow the paper's tables: the annualized return is the compound annual growth rate
of the portfolio's returns, the volatility is the sample standard deviation times
sqrt(periods_per_year), and the Sharpe ratio is their ratio (returns, not excess returns, as in
the paper). IHHI is the average inverse Herfindahl-Hirschman index of the weights, 1 / sum_i w_i^2:
n for equal weights, 1 for a single asset.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from e2edro.backtest.rolling import BacktestResult


def cagr(returns: pd.Series, periods_per_year: int = 52) -> float:
    """Compound annual growth rate of simple returns."""
    growth = float(np.prod(1.0 + returns.to_numpy()))
    return float(growth ** (periods_per_year / len(returns))) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = 52) -> float:
    """Sample standard deviation per period times sqrt(periods_per_year)."""
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 52) -> float:
    """Annualized return (CAGR) over annualized volatility, as in the paper's tables."""
    vol = annualized_volatility(returns, periods_per_year)
    return cagr(returns, periods_per_year) / vol if vol > 0 else np.nan


def inverse_hhi(weights: pd.DataFrame) -> float:
    """Average over periods of 1 / sum_i w_i^2."""
    return float((1.0 / (weights**2).sum(axis=1)).mean())


def max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough decline of cumulative wealth (a non-positive number)."""
    wealth = (1.0 + returns).cumprod().to_numpy()
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float((wealth / peak - 1.0).min())


def summary(result: BacktestResult, periods_per_year: int = 52) -> dict[str, float]:
    """Headline statistics of one backtest (returns in percent, as in the paper's tables)."""
    r = result.returns
    return {
        "Return (%)": 100 * cagr(r, periods_per_year),
        "Volatility (%)": 100 * annualized_volatility(r, periods_per_year),
        "Sharpe ratio": sharpe_ratio(r, periods_per_year),
        "IHHI": inverse_hhi(result.weights),
        "Max drawdown (%)": 100 * max_drawdown(r),
        "Turnover (ann.)": float(result.performance["turnover"].iloc[1:].mean() * periods_per_year),
    }


def summary_table(results: Mapping[str, BacktestResult] | list[BacktestResult]) -> pd.DataFrame:
    """Statistics of several backtests side by side (one column per system)."""
    items = results.values() if isinstance(results, Mapping) else results
    return pd.DataFrame({r.name: summary(r) for r in items})
