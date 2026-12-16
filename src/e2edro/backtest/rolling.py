"""Rolling out-of-sample test with periodic retraining (paper, Section 3.2).

The test period (the last 1 - train_size fraction of the rows) is split into n_rolls windows. Before
each window the model is re-initialized (OLS weights for a linear predictor, initial gamma and
delta) and trained on all rows before the window, with fixed hyperparameters. It then chooses a
portfolio for every week of the window; each portfolio is held for one week. The decisions of a
window are solved in one batched call, and the windows are independent, so they run in parallel
processes when n_jobs > 1.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from e2edro import profiling
from e2edro.backtest.portfolio import account
from e2edro.models.e2e import E2EModel, ModelConfig
from e2edro.models.predictors import LinearPredictor
from e2edro.training.trainer import TrainConfig, history_rows, predict, train
from e2edro.training.windows import SeriesData, decision_rows, fraction_bounds


@dataclass(frozen=True)
class RollingConfig:
    """Out-of-sample test layout.

    Args:
        train_size: Fraction of rows before the first test window (0.6 in the paper).
        n_rolls: Number of test windows, i.e. retraining dates (4 in the paper).
    """

    train_size: float = 0.6
    n_rolls: int = 4

    def __post_init__(self) -> None:
        if not 0 < self.train_size < 1:
            raise ValueError("train_size must be in (0, 1).")
        if self.n_rolls < 1:
            raise ValueError("n_rolls must be >= 1.")

    def windows(self, n_rows: int) -> list[tuple[int, int]]:
        """(start, stop) rows of each test window; the last window ends at the last row."""
        step = (1.0 - self.train_size) / self.n_rolls
        bounds = fraction_bounds(n_rows, (self.train_size,) + (step,) * self.n_rolls)
        bounds[-1] = n_rows
        return list(zip(bounds[:-1], bounds[1:], strict=True))


@dataclass
class BacktestResult:
    """Out-of-sample results of one system.

    Args:
        name: System name.
        weights: Portfolio held in each test period (dates x assets).
        performance: Columns return and turnover per test period.
        rolls: One row per retraining: window dates, initial and trained gamma and delta,
            predictor norms.
        history: Training loss, gamma and delta per retraining and epoch.
    """

    name: str
    weights: pd.DataFrame
    performance: pd.DataFrame
    rolls: pd.DataFrame = field(default_factory=pd.DataFrame)
    history: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def returns(self) -> pd.Series:
        """Portfolio returns per period."""
        return self.performance["return"].rename(self.name)

    def wealth(self, initial: float = 1.0) -> pd.Series:
        """Cumulative wealth from compounding net returns."""
        return (initial * (1.0 + self.returns).cumprod()).rename(self.name)


def _theta_norms(model: E2EModel, ols: dict[str, torch.Tensor] | None) -> dict[str, float]:
    """Squared L2 norm of a linear predictor's weights and their distance from OLS."""
    if not isinstance(model.predictor, LinearPredictor):
        return {}
    theta = torch.cat([model.predictor.bias.detach(), model.predictor.weight.detach().ravel()])
    out = {"theta_l2": float(theta.pow(2).sum())}
    if ols is not None:
        out["theta_dist_ols_l2"] = float((theta - ols["theta"]).pow(2).sum())
    return out


def _run_window(
    model_config: ModelConfig,
    train_config: TrainConfig,
    data: SeriesData,
    start: int,
    stop: int,
    single_thread: bool,
) -> tuple[pd.DataFrame, dict, list[dict], profiling.StageTimer]:
    """Initialize, train on the rows before start, and choose the portfolios of [start, stop).

    Returns:
        (weights, retraining record, training-history rows, stage timings of this window).
    """
    if single_thread:
        torch.set_num_threads(1)
        model_config = dataclasses.replace(
            model_config, solver=dataclasses.replace(model_config.solver, n_jobs=1)
        )
    with profiling.capture() as timer, profiling.stage("window"):
        with profiling.stage("init"):
            model = E2EModel(model_config, data.n_features, data.n_assets)
            model.initialize(data.X[:start], data.Y[:start])
        uses_risk = model_config.uses_risk
        initial = {
            "gamma_init": model.gamma.item() if uses_risk else np.nan,
            "delta_init": model.delta.item() if model.delta is not None else np.nan,
        }
        ols = None
        if model_config.ols_init and isinstance(model.predictor, LinearPredictor):
            p = model.predictor
            ols = {"theta": torch.cat([p.bias.detach(), p.weight.detach().ravel()]).clone()}
        rows = decision_rows(0, start, model_config.n_obs, train_config.loss.horizon)
        with profiling.stage("train"):
            history = train(model, data, rows, train_config)
        with profiling.stage("test"):
            test_rows = decision_rows(start, stop, model_config.n_obs, 1)
            z, _ = predict(model, data, test_rows)
    weights = pd.DataFrame(
        z.numpy(), index=data.dates[test_rows.numpy()], columns=list(data.assets)
    )
    roll = {
        "start": data.dates[start],
        "end": data.dates[stop - 1],
        **initial,
        "gamma": model.gamma.item() if uses_risk else np.nan,
        "delta": model.delta.item() if model.delta is not None else np.nan,
        **_theta_norms(model, ols),
    }
    return weights, roll, history_rows(history), timer


def rolling_backtest(
    name: str,
    model_config: ModelConfig,
    train_config: TrainConfig,
    data: SeriesData,
    config: RollingConfig | None = None,
    n_jobs: int = 1,
) -> BacktestResult:
    """Rolling out-of-sample test of an end-to-end system.

    Args:
        name: System name.
        model_config: Model configuration (a fresh model is built and initialized for each
            test window).
        train_config: Learning rate, epochs and loss used at every retraining.
        data: Aligned series.
        config: Test layout.
        n_jobs: Parallel processes over the test windows; 1 runs serially.

    Returns:
        BacktestResult.
    """
    config = config if config is not None else RollingConfig()
    windows = config.windows(data.n_rows)
    parallel = n_jobs != 1 and len(windows) > 1
    with profiling.stage("rolling"):
        runs = Parallel(n_jobs=n_jobs if parallel else 1)(
            delayed(_run_window)(model_config, train_config, data, start, stop, parallel)
            for start, stop in windows
        )
        for *_, timer in runs:
            profiling.merge(timer)
    weights = pd.concat([w for w, *_ in runs])
    returns = pd.DataFrame(data.Y.numpy(), index=data.dates, columns=list(data.assets))
    performance = account(weights, returns.loc[weights.index])
    rolls = pd.DataFrame([r for _, r, _, _ in runs])
    history = pd.DataFrame(
        [{**row, "roll": k + 1} for k, (_, _, rows, _) in enumerate(runs) for row in rows]
    )
    return BacktestResult(name, weights, performance, rolls, history)


def equal_weight_backtest(
    data: SeriesData,
    config: RollingConfig | None = None,
    name: str = "EW",
) -> BacktestResult:
    """Equal-weight portfolio rebalanced every period over the same test windows.

    Args:
        data: Aligned series.
        config: Test layout (only the test period is used).
        name: System name.

    Returns:
        BacktestResult.
    """
    config = config if config is not None else RollingConfig()
    first = config.windows(data.n_rows)[0][0]
    dates = data.dates[first:]
    n = data.n_assets
    weights = pd.DataFrame(1.0 / n, index=dates, columns=list(data.assets))
    returns = pd.DataFrame(data.Y[first:].numpy(), index=dates, columns=list(data.assets))
    return BacktestResult(name, weights, account(weights, returns))
