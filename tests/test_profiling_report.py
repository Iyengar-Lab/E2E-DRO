"""Stage profiler (nesting, capture, merging across processes) and the experiment report."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from e2edro import profiling
from e2edro.backtest.rolling import RollingConfig
from e2edro.data.synthetic import SyntheticConfig
from e2edro.enums import LayerType
from e2edro.metrics import sharpe_ratio
from e2edro.models.e2e import ModelConfig
from e2edro.report import cumulative_sharpe, timing, write_report
from e2edro.runner import ExperimentResult, ExperimentSpec, SystemSpec, run_experiment
from e2edro.training.cv import CVConfig, cross_validate
from e2edro.training.losses import LossConfig
from e2edro.training.windows import SeriesData

LOSS = LossConfig(horizon=4)


# ------------------------------------------------------------------------------- profiler
def test_stages_nest_and_count() -> None:
    timer = profiling.StageTimer()
    with timer.stage("outer"):
        for _ in range(3):
            with timer.stage("inner"):
                time.sleep(0.002)
                timer.count("events", 2)
    assert timer.calls == {"outer": 1, "outer/inner": 3}
    assert timer.seconds["outer"] >= timer.seconds["outer/inner"] >= 0.006
    assert timer.counters == {"outer/inner/events": 6}
    frame = timer.to_frame()
    assert list(frame["stage"]) == ["outer", "outer/inner"]
    restored = profiling.StageTimer.from_frame(frame, timer.counters)
    assert restored.seconds == pytest.approx(timer.seconds) and restored.calls == timer.calls


def test_capture_restores_and_merges_under_open_stage() -> None:
    before = profiling.current()
    with profiling.capture() as outer:
        with profiling.stage("cv"):
            with profiling.capture() as worker, profiling.stage("fold"):
                profiling.count("samples", 5)
            assert profiling.current() is outer  # restored after the inner capture
            profiling.merge(worker)
    assert profiling.current() is before
    assert set(outer.seconds) == {"cv", "cv/fold"}
    assert outer.counters == {"cv/fold/samples": 5}


def test_parallel_cv_profile_matches_serial(small_data: SeriesData) -> None:
    """Workers' timings are merged into the parent: same stages, calls and counters."""
    config = ModelConfig(LayerType.HELLINGER, n_obs=20, seed=3)
    grid = {"learning_rates": (0.02,), "epochs": (1, 2), "n_folds": 2, "fold_size": 0.2}
    profiles = []
    for n_jobs in (1, 2):
        with profiling.capture() as timer:
            cross_validate(config, LOSS, small_data, 150, CVConfig(**grid, n_jobs=n_jobs))
        profiles.append(timer)
    serial, parallel = profiles
    stages = {k for k in serial.calls if "setup" not in k}  # first Adam() differs per process
    assert stages == {k for k in parallel.calls if "setup" not in k}
    assert {k: serial.calls[k] for k in stages} == {k: parallel.calls[k] for k in stages}
    assert serial.counters == parallel.counters
    assert serial.counters["cv/fold/train/forward/layer.implicit_samples"] > 0


# --------------------------------------------------------------------------------- report
@pytest.fixture(scope="module")
def tiny_result(tmp_path_factory: pytest.TempPathFactory) -> tuple[ExperimentResult, Path]:
    root = tmp_path_factory.mktemp("results")
    exp = ExperimentSpec(
        "tiny",
        (
            SystemSpec("EW"),
            SystemSpec("Nom", ModelConfig(LayerType.NOMINAL, n_obs=20), LOSS),
            SystemSpec("DR", ModelConfig(LayerType.HELLINGER, n_obs=20), LOSS),
        ),
        dataset="synthetic",
        synthetic=SyntheticConfig(n_assets=4, n_features=2, n_rows=220, seed=7),
        cv=CVConfig(learning_rates=(0.02,), epochs=(1, 2), n_folds=1, fold_size=0.3),
        rolling=RollingConfig(train_size=0.6, n_rolls=2),
    )
    return run_experiment(exp, root=root), root


def test_results_record_histories_profile_and_environment(
    tiny_result: tuple[ExperimentResult, Path],
) -> None:
    result, root = tiny_result
    dr = result.systems["DR"]
    assert len(dr.backtest.history) == 2 * dr.epochs and set(dr.backtest.history["roll"]) == {1, 2}
    assert {"gamma_init", "delta_init", "gamma", "delta"} <= set(dr.backtest.rolls.columns)
    assert dr.cv is not None and not dr.cv.history.empty
    assert dr.profile.seconds["rolling"] > 0 and dr.profile.seconds["cv"] > 0
    for name in ("history.parquet", "cv_history.parquet", "profile.csv", "manifest.json"):
        assert (root / "tiny" / "DR" / name).is_file()
    assert result.profile.calls == {"data": 1}


def test_report_writes_tables_and_figures(
    tiny_result: tuple[ExperimentResult, Path], tmp_path: Path
) -> None:
    result, root = tiny_result
    written = write_report(result, tmp_path)
    names = {p.name for p in written}
    for stem in ("wealth", "cumulative_sharpe", "learned_parameters", "time_breakdown"):
        assert {f"{stem}.pdf", f"{stem}.png"} <= names
    for table in ("summary", "cv_losses", "hyperparameters", "learned_parameters", "timing"):
        assert f"{table}.csv" in names
    assert all(p.stat().st_size > 0 for p in written)
    times = timing(result)
    assert times.loc["DR", "fallback_rate"] == 0.0 and times.loc["DR", "worker"] > 0

    # A report rebuilt from the cache matches the fresh one (profiles and histories included).
    reloaded = run_experiment(result.spec, root=root)
    pd.testing.assert_frame_equal(timing(reloaded), times, check_dtype=False, rtol=1e-9)


def test_cumulative_sharpe_ends_at_the_full_period_sharpe(
    tiny_result: tuple[ExperimentResult, Path],
) -> None:
    returns = tiny_result[0].systems["DR"].backtest.returns
    yearly = cumulative_sharpe(returns)
    assert yearly.iloc[-1] == pytest.approx(sharpe_ratio(returns))
    assert np.isfinite(yearly.to_numpy()).all()
