"""Synthetic data and the experiment runner (caching and spec validation)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from e2edro.backtest.rolling import RollingConfig
from e2edro.data.synthetic import SyntheticConfig, generate_synthetic
from e2edro.enums import LayerType
from e2edro.models.e2e import ModelConfig
from e2edro.paper import EXPERIMENTS, experiment
from e2edro.runner import (
    CacheMismatchError,
    ExperimentSpec,
    SystemSpec,
    new_run_id,
    run_experiment,
)
from e2edro.training.cv import CVConfig
from e2edro.training.losses import LossConfig


def test_synthetic_is_reproducible() -> None:
    X1, Y1 = generate_synthetic(SyntheticConfig(seed=1))
    X2, Y2 = generate_synthetic(SyntheticConfig(seed=1))
    assert X1.shape == (1200, 5) and Y1.shape == (1200, 10)
    assert np.array_equal(Y1.to_numpy(), Y2.to_numpy()) and X1.index.equals(Y1.index)


def test_paper_experiments_are_valid() -> None:
    names = {number: [s.name for s in experiment(number).systems] for number in EXPERIMENTS}
    assert names[1] == ["EW", "PO", "Base", "Nominal", "DR"]
    assert len(names[5]) == 6
    assert not experiment(1).systems[1].is_trainable  # PO learns nothing


def test_runner_caches_and_detects_changes(tmp_path: Path) -> None:
    loss = LossConfig(horizon=4)
    nominal = SystemSpec("Nom", ModelConfig(LayerType.NOMINAL, n_obs=20), loss)
    exp = ExperimentSpec(
        "tiny",
        (SystemSpec("EW"), nominal),
        dataset="synthetic",
        synthetic=SyntheticConfig(n_assets=4, n_features=2, n_rows=160, seed=7),
        cv=CVConfig(learning_rates=(0.02,), epochs=(1, 2), n_folds=1, fold_size=0.3),
        rolling=RollingConfig(train_size=0.6, n_rolls=1),
    )
    first = run_experiment(exp, root=tmp_path)
    assert (tmp_path / "tiny" / "Nom" / "manifest.json").is_file()
    assert first.systems["Nom"].epochs in (1, 2)
    again = run_experiment(exp, root=tmp_path)
    assert again.summary.equals(first.summary)
    changed = dataclasses.replace(
        exp, systems=(SystemSpec("Nom", ModelConfig(LayerType.NOMINAL, n_obs=20, seed=5), loss),)
    )
    with pytest.raises(CacheMismatchError):
        run_experiment(changed, root=tmp_path)
    run_experiment(changed, root=tmp_path, rerun=["Nom"])


def test_spec_validation() -> None:
    with pytest.raises(ValueError):
        SystemSpec("bad/name")
    with pytest.raises(ValueError):
        SystemSpec("x", lr=0.01)
    with pytest.raises(ValueError):
        ExperimentSpec("e", (SystemSpec("A"), SystemSpec("A")))


def test_runs_get_their_own_folders_and_resume(tmp_path: Path) -> None:
    exp = ExperimentSpec(
        "tiny",
        (SystemSpec("EW"),),
        dataset="synthetic",
        synthetic=SyntheticConfig(n_assets=3, n_features=2, n_rows=120, seed=1),
        rolling=RollingConfig(train_size=0.6, n_rolls=1),
    )
    run = new_run_id()
    assert len(run) == 17 and run[10] == "_"  # YYYY-MM-DD_HHMMSS
    run_experiment(exp, root=tmp_path, run=run)
    run_experiment(exp, root=tmp_path, run="other")
    manifest = tmp_path / "tiny" / run / "EW" / "manifest.json"
    assert manifest.is_file() and (tmp_path / "tiny" / "other" / "EW" / "manifest.json").is_file()
    saved = manifest.stat().st_mtime_ns
    run_experiment(exp, root=tmp_path, run=run)  # resuming loads, does not recompute
    assert manifest.stat().st_mtime_ns == saved
