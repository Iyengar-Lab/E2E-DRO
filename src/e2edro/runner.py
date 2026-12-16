"""Experiment runner: declarative system specs, cached results and summary tables.

An experiment fixes the data, the cross-validation grid and the test layout; systems are run
inside it. A system is an end-to-end model configuration (or equal weights) plus its task loss.
Trainable systems without fixed hyperparameters are tuned by cross-validation first; then the
rolling out-of-sample test is run. Results are saved under

    <root>/<experiment>/<run>/<system>/   (default root: <repo>/results/experiments)

where <run> names one run of the experiment (experiments/run_paper.py uses its start time,
YYYY-MM-DD_HHMMSS, from new_run_id; without a run the systems go directly under <experiment>/).
Each system folder holds parquet files plus manifest.json:

    weights.parquet       portfolio per test week
    performance.parquet   portfolio returns and turnover per test week
    rolls.parquet         per retraining: window, initial and trained gamma and delta, theta norms
    history.parquet       per retraining and epoch: training loss, gamma, delta
    cv.parquet            validation loss per learning rate, epochs and fold
    cv_history.parquet    per learning rate, fold and epoch: training loss, gamma, delta
    profile.csv           wall time and calls per stage (see e2edro.profiling)
    manifest.json         settings hash, selected hyperparameters, runtime, n_jobs, event
                          counters (e.g. fallback samples), environment, summary statistics

Caching: the manifest records a hash of the system spec,
the experiment settings and a fingerprint of the data. A later call loads the saved result when
the hash matches; if the folder exists with a different hash, CacheMismatchError is raised
(pass rerun=True to recompute and overwrite).

Example:
    >>> from e2edro.paper import experiment
    >>> from e2edro.runner import run_experiment
    >>> result = run_experiment(experiment(1), n_jobs=4)
    >>> result.summary
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import platform
import time
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from e2edro import profiling
from e2edro.backtest.rolling import (
    BacktestResult,
    RollingConfig,
    equal_weight_backtest,
    rolling_backtest,
)
from e2edro.data.cache import _find_repo_root
from e2edro.data.loader import load_paper_data
from e2edro.data.synthetic import SyntheticConfig, generate_synthetic
from e2edro.metrics import summary_table
from e2edro.models.e2e import ModelConfig
from e2edro.training.cv import CVConfig, CVResult, cross_validate
from e2edro.training.losses import LossConfig
from e2edro.training.trainer import TrainConfig
from e2edro.training.windows import SeriesData

logger = logging.getLogger(__name__)


class CacheMismatchError(RuntimeError):
    """A saved system has the same name but was produced with different settings."""


@dataclass(frozen=True)
class SystemSpec:
    """One investment system of an experiment.

    Args:
        name: Display and folder name (unique within the experiment).
        model: End-to-end model configuration; None means the equal-weight portfolio.
        loss: Task loss used for training and validation.
        lr: Fixed learning rate; None selects it by cross-validation (trainable systems).
        epochs: Fixed number of epochs; None selects it by cross-validation.
    """

    name: str
    model: ModelConfig | None = None
    loss: LossConfig = field(default_factory=LossConfig)
    lr: float | None = None
    epochs: int | None = None

    def __post_init__(self) -> None:
        if not self.name or "/" in self.name or "\\" in self.name:
            raise ValueError(f"Invalid system name {self.name!r}.")
        if (self.lr is None) != (self.epochs is None):
            raise ValueError("Give both lr and epochs, or neither (cross-validation).")

    @property
    def is_trainable(self) -> bool:
        """True if the system learns any parameter."""
        m = self.model
        if m is None:
            return False
        return m.learn_theta or (m.learn_gamma and m.uses_risk) or (m.learn_delta and m.is_robust)


@dataclass(frozen=True)
class ExperimentSpec:
    """An experiment: data, cross-validation grid, test layout and systems.

    Args:
        name: Experiment name (results folder).
        systems: Systems to run.
        dataset: "paper" (Tiingo assets and French factors) or "synthetic".
        synthetic: Synthetic process parameters (dataset "synthetic" only).
        cv: Cross-validation configuration.
        rolling: Out-of-sample test layout.
        description: Free text.
    """

    name: str
    systems: tuple[SystemSpec, ...]
    dataset: str = "paper"
    synthetic: SyntheticConfig | None = None
    cv: CVConfig = field(default_factory=CVConfig)
    rolling: RollingConfig = field(default_factory=RollingConfig)
    description: str = ""

    def __post_init__(self) -> None:
        names = [s.name for s in self.systems]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate system names in {names}.")
        if self.dataset not in ("paper", "synthetic"):
            raise ValueError(f"Unknown dataset {self.dataset!r}.")


@dataclass
class SystemResult:
    """Output of one system: its backtest, cross-validation and selected hyperparameters."""

    spec: SystemSpec
    backtest: BacktestResult
    cv: CVResult | None
    lr: float | None
    epochs: int | None
    runtime_s: float
    profile: profiling.StageTimer = field(default_factory=profiling.StageTimer)
    n_jobs: int | None = None


@dataclass
class ExperimentResult:
    """Output of an experiment.

    Args:
        spec: Experiment specification.
        systems: Results per system name.
        profile: Stage timings of the experiment-level work (data loading).
    """

    spec: ExperimentSpec
    systems: dict[str, SystemResult]
    profile: profiling.StageTimer = field(default_factory=profiling.StageTimer)

    @property
    def summary(self) -> pd.DataFrame:
        """Performance statistics, one column per system."""
        return summary_table([r.backtest for r in self.systems.values()])

    def wealth(self) -> pd.DataFrame:
        """Wealth paths of all systems (dates x systems)."""
        return pd.concat([r.backtest.wealth() for r in self.systems.values()], axis=1)


# --------------------------------------------------------------------------------- helpers
def default_results_dir() -> Path:
    """<repo>/results/experiments (or ./results/experiments outside a repository)."""
    root = _find_repo_root(Path(__file__).resolve().parent)
    return (root if root is not None else Path.cwd()) / "results" / "experiments"


def load_dataset(spec: ExperimentSpec) -> SeriesData:
    """Load the experiment's data as aligned series."""
    if spec.dataset == "synthetic":
        X, Y = generate_synthetic(spec.synthetic)
    else:
        X, Y = load_paper_data()
    return SeriesData.from_frames(X, Y)


def data_fingerprint(data: SeriesData) -> str:
    """SHA-256 of the data values and dates."""
    digest = hashlib.sha256()
    for array in (data.X.numpy(), data.Y.numpy(), data.dates.asi8):
        digest.update(array.tobytes())
    digest.update(json.dumps([data.features, data.assets]).encode())
    return digest.hexdigest()


def _jsonable(obj: Any) -> Any:  # noqa: ANN401 (JSON-like values of any shape)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    return obj if isinstance(obj, int | float | bool | type(None)) else str(obj)


def _settings(system: SystemSpec, exp: ExperimentSpec, fingerprint: str) -> dict:
    """Everything that determines a system's result (solver threads excluded)."""
    spec = _jsonable(system)
    if spec.get("model"):
        spec["model"]["solver"].pop("n_jobs", None)
    cv = _jsonable(exp.cv)
    cv.pop("n_jobs", None)
    return {"system": spec, "cv": cv, "rolling": _jsonable(exp.rolling), "data": fingerprint}


def environment() -> dict[str, str | int]:
    """Machine and library versions, recorded with every result for runtime comparisons."""
    versions = {}
    for package in ("torch", "cvxpy", "clarabel", "cvxpylayers", "diffcp", "numpy", "pandas"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count() or 0,
        "torch_threads": torch.get_num_threads(),
        **versions,
    }


def new_run_id() -> str:
    """Run folder name from the current local time, YYYY-MM-DD_HHMMSS (sortable)."""
    return time.strftime("%Y-%m-%d_%H%M%S")


def run_dir(exp: ExperimentSpec, run: str | None = None, root: Path | str | None = None) -> Path:
    """Folder of an experiment run: <root>/<experiment>/<run> (or <root>/<experiment>)."""
    base = (Path(root) if root is not None else default_results_dir()) / exp.name
    return base / run if run else base


def _hash(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def _save(path: Path, result: SystemResult, settings: dict, digest: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    bt = result.backtest
    bt.weights.to_parquet(path / "weights.parquet")
    bt.performance.to_parquet(path / "performance.parquet")
    if not bt.rolls.empty:
        bt.rolls.to_parquet(path / "rolls.parquet")
    if not bt.history.empty:
        bt.history.to_parquet(path / "history.parquet")
    if result.cv is not None:
        result.cv.table.to_parquet(path / "cv.parquet")
        if not result.cv.history.empty:
            result.cv.history.to_parquet(path / "cv_history.parquet")
    result.profile.to_frame().to_csv(path / "profile.csv", index=False)
    manifest = {
        "hash": digest,
        "name": result.spec.name,
        "lr": result.lr,
        "epochs": result.epochs,
        "runtime_s": result.runtime_s,
        "n_jobs": result.n_jobs,
        "counters": result.profile.counters,
        "environment": environment(),
        "settings": settings,
        "summary": {
            k: (None if pd.isna(v) else v) for k, v in summary_table([bt]).iloc[:, 0].items()
        },
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _load(path: Path, spec: SystemSpec) -> SystemResult:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))

    def optional(name: str) -> pd.DataFrame:
        file = path / name
        return pd.read_parquet(file) if file.is_file() else pd.DataFrame()

    backtest = BacktestResult(
        name=spec.name,
        weights=pd.read_parquet(path / "weights.parquet"),
        performance=pd.read_parquet(path / "performance.parquet"),
        rolls=optional("rolls.parquet"),
        history=optional("history.parquet"),
    )
    cv = None
    if (path / "cv.parquet").is_file():
        table = pd.read_parquet(path / "cv.parquet")
        summary = table.groupby(["lr", "epochs"])["val_loss"].mean().reset_index()
        history = optional("cv_history.parquet")
        cv = CVResult(table, summary, manifest["lr"], manifest["epochs"], history)
    profile = profiling.StageTimer()
    if (path / "profile.csv").is_file():
        frame = pd.read_csv(path / "profile.csv")
        profile = profiling.StageTimer.from_frame(frame, manifest.get("counters"))
    return SystemResult(
        spec,
        backtest,
        cv,
        manifest["lr"],
        manifest["epochs"],
        manifest["runtime_s"],
        profile,
        manifest.get("n_jobs"),
    )


# ---------------------------------------------------------------------------------- runner
def _layer_note(timer: profiling.StageTimer) -> str:
    """Solver and backward-pass health of a run, for the log (empty if nothing to report)."""

    def total(name: str) -> int:
        return sum(n for k, n in timer.counters.items() if k.endswith(name))

    parts = []
    if native := total("layer.native_samples"):
        parts.append(
            f"{total('layer.native_fallbacks')} of {native} native solves sent to Clarabel"
        )
    if solves := total("layer.solves"):
        parts.append(f"{total('layer.inaccurate_solves')} of {solves} solves inaccurate")
    if samples := total("layer.implicit_samples"):
        fallback = total("layer.fallback_samples")
        parts.append(f"{fallback} of {samples} gradients from the cvxpylayers fallback")
    return f" ({'; '.join(parts)})" if parts else ""


def _bound_warnings(system: SystemSpec, timer: profiling.StageTimer) -> list[str]:
    """Log lines for the parameter bounds that were active during training (empty if none).

    Counts are split into cross-validation (every candidate learning rate, so a large lr may hit
    a bound without consequence) and the rolling backtest (the models actually used).
    """
    config = system.model
    if config is None:
        return []
    lo, hi = config.delta_bounds
    bounds = {
        "param.gamma_floor": f"gamma at its floor ({config.param_floor:g})",
        "param.delta_floor": f"delta at its floor ({lo:g})",
        "param.delta_cap": f"delta at its cap ({config.delta_cap} delta_max = {hi:.4g})",
    }

    def total(name: str, phase: str) -> int:
        return sum(n for k, n in timer.counters.items() if k.startswith(phase) and k.endswith(name))

    phases = {"cv": "cross-validation", "rolling": "the backtest"}
    updates = {phase: total("param.updates", phase) for phase in phases}
    lines = []
    for counter, label in bounds.items():
        hits = {phase: total(counter, phase) for phase in phases}
        if any(hits.values()):
            where = " and ".join(
                f"{hits[phase]} of {updates[phase]} updates in {name}"
                for phase, name in phases.items()
                if updates[phase]
            )
            lines.append(f"{system.name}: {label} after {where}")
    return lines


def run_system(
    system: SystemSpec, exp: ExperimentSpec, data: SeriesData, n_jobs: int = 1
) -> SystemResult:
    """Cross-validate (if needed) and backtest one system, without caching.

    Args:
        system: System to run.
        exp: Experiment it belongs to (cross-validation grid and test layout).
        data: Aligned series.
        n_jobs: Parallel processes for cross-validation and the rolling test windows.

    Returns:
        SystemResult, with the stage timings of the run in its profile.
    """
    start = time.perf_counter()
    with profiling.capture() as timer:
        if system.model is None:
            with profiling.stage("rolling"):
                backtest = equal_weight_backtest(data, exp.rolling, name=system.name)
            runtime = time.perf_counter() - start
            return SystemResult(system, backtest, None, None, None, runtime, timer, n_jobs)

        cv_result, lr, epochs = None, system.lr, system.epochs
        if not system.is_trainable:
            lr, epochs = lr or 1.0, 0
        elif lr is None:
            n_train = exp.rolling.windows(data.n_rows)[0][0]
            cv_config = dataclasses.replace(exp.cv, n_jobs=n_jobs)
            cv_result = cross_validate(system.model, system.loss, data, n_train, cv_config)
            lr, epochs = cv_result.lr, cv_result.epochs
            logger.info("%s: selected lr=%s, epochs=%s", system.name, lr, epochs)
        # SystemSpec gives both lr and epochs or neither, and cross-validation sets both.
        assert lr is not None and epochs is not None
        train_config = TrainConfig(lr=lr, epochs=epochs, loss=system.loss)
        backtest = rolling_backtest(
            system.name, system.model, train_config, data, exp.rolling, n_jobs=n_jobs
        )
    runtime = time.perf_counter() - start
    logger.info("%s: done in %.1fs%s", system.name, runtime, _layer_note(timer))
    for line in _bound_warnings(system, timer):
        logger.warning(line)
    return SystemResult(system, backtest, cv_result, lr, epochs, runtime, timer, n_jobs)


def run_experiment(
    exp: ExperimentSpec,
    systems: list[str] | None = None,
    n_jobs: int = 1,
    root: Path | str | None = None,
    rerun: bool | list[str] = False,
    data: SeriesData | None = None,
    run: str | None = None,
) -> ExperimentResult:
    """Run (or load from cache) the systems of an experiment.

    Args:
        exp: Experiment specification.
        systems: Names of the systems to run; None runs all.
        n_jobs: Parallel processes for cross-validation and the rolling test windows.
        root: Results root; defaults to <repo>/results/experiments.
        rerun: True to recompute every system, or a list of system names to recompute.
        data: Pre-loaded data (default: loaded according to exp.dataset).
        run: Run folder under the experiment (e.g. new_run_id()); systems already saved in it
            with the same settings are loaded, so passing an existing run resumes it.

    Returns:
        ExperimentResult with the systems in spec order.

    Raises:
        CacheMismatchError: If a saved system was produced with different settings and is not
            listed in rerun.
    """
    folder = run_dir(exp, run, root)
    with profiling.capture() as timer, profiling.stage("data"):
        data = data if data is not None else load_dataset(exp)
        fingerprint = data_fingerprint(data)
    wanted = [s for s in exp.systems if systems is None or s.name in systems]
    out: dict[str, SystemResult] = {}
    for system in wanted:
        path = folder / system.name
        settings = _settings(system, exp, fingerprint)
        digest = _hash(settings)
        force = rerun is True or (isinstance(rerun, list) and system.name in rerun)
        manifest = path / "manifest.json"
        if manifest.is_file() and not force:
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            if saved.get("hash") == digest:
                out[system.name] = _load(path, system)
                continue
            raise CacheMismatchError(
                f"{path} was saved with different settings; pass rerun=[{system.name!r}] "
                "to recompute it."
            )
        logger.info("Running %s / %s", exp.name, system.name)
        result = run_system(system, exp, data, n_jobs=n_jobs)
        _save(path, result, settings, digest)
        out[system.name] = result
    return ExperimentResult(exp, out, timer)
