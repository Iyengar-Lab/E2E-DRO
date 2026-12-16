"""Portfolio accounting, rolling backtest and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from e2edro.backtest.portfolio import account
from e2edro.backtest.rolling import RollingConfig, equal_weight_backtest, rolling_backtest
from e2edro.enums import LayerType
from e2edro.metrics import cagr, inverse_hhi, summary
from e2edro.models.e2e import ModelConfig
from e2edro.training.losses import LossConfig
from e2edro.training.trainer import TrainConfig
from e2edro.training.windows import SeriesData

DATES = pd.date_range("2020-01-03", periods=3, freq="W-FRI")


def _two_assets() -> tuple[pd.DataFrame, pd.DataFrame]:
    weights = pd.DataFrame([[0.5, 0.5], [0.5, 0.5], [1.0, 0.0]], index=DATES, columns=["A", "B"])
    returns = pd.DataFrame([[0.1, -0.1], [0.0, 0.0], [0.02, 0.0]], index=DATES, columns=["A", "B"])
    return weights, returns


def test_account_returns_and_turnover() -> None:
    weights, returns = _two_assets()
    out = account(weights, returns)
    assert out["return"].tolist() == pytest.approx([0.0, 0.0, 0.02])
    # After period 1 the weights drift to (0.55, 0.45): trading back to (0.5, 0.5) turns over 0.1.
    assert out["turnover"].tolist() == pytest.approx([1.0, 0.1, 1.0])


def test_rolling_windows() -> None:
    assert RollingConfig().windows(1134) == [(680, 794), (794, 907), (907, 1021), (1021, 1134)]
    assert RollingConfig(train_size=0.7, n_rolls=1).windows(1200) == [(840, 1200)]


def test_rolling_and_equal_weight_backtests(small_data: SeriesData) -> None:
    config = RollingConfig(train_size=0.6, n_rolls=2)
    model = ModelConfig(LayerType.NOMINAL, n_obs=20)
    result = rolling_backtest(
        "Nom", model, TrainConfig(epochs=1, loss=LossConfig(horizon=4)), small_data, config
    )
    first = config.windows(small_data.n_rows)[0][0]
    assert len(result.weights) == small_data.n_rows - first
    assert np.allclose(result.weights.sum(axis=1), 1, atol=1e-6)
    assert len(result.rolls) == 2 and {"gamma", "theta_l2"} <= set(result.rolls.columns)
    ew = equal_weight_backtest(small_data, config)
    assert ew.weights.index.equals(result.weights.index)
    assert inverse_hhi(ew.weights) == pytest.approx(small_data.n_assets)
    stats = summary(result)
    assert np.isfinite(stats["Sharpe ratio"])


def test_cagr() -> None:
    assert cagr(pd.Series([0.1, 0.1]), periods_per_year=2) == pytest.approx(0.21)


def test_parallel_rolling_matches_serial(small_data: SeriesData) -> None:
    config = RollingConfig(train_size=0.6, n_rolls=2)
    model = ModelConfig(LayerType.NOMINAL, n_obs=20)
    train_config = TrainConfig(epochs=1, loss=LossConfig(horizon=4))
    serial = rolling_backtest("S", model, train_config, small_data, config)
    parallel = rolling_backtest("P", model, train_config, small_data, config, n_jobs=2)
    assert np.allclose(serial.weights.to_numpy(), parallel.weights.to_numpy(), atol=1e-6)
