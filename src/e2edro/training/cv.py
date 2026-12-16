"""Time-series cross-validation of the learning rate and the number of epochs (paper, Sec. 3.2).

The training data are split into expanding folds that end at the last training row: the last
fold trains on the first 1 - fold_size of the rows and validates on the rest, and each earlier
fold drops one more block (paper: 4 folds training on 20/40/60/80% and validating on the next 20%;
Experiment 5: one fold, 80/20). Every (learning rate, epochs) pair is scored by its validation loss averaged over
the folds.

Efficiency: one training run per (learning rate, fold) to the largest epoch count, recording the
validation loss at every candidate epoch count (exact, see e2edro.training.trainer). The runs are
independent and can be spread over processes (n_jobs).
"""

from __future__ import annotations

import dataclasses
import itertools
from dataclasses import dataclass, field

import pandas as pd
import torch
from joblib import Parallel, delayed

from e2edro import profiling
from e2edro.models.e2e import E2EModel, ModelConfig
from e2edro.training.losses import LossConfig
from e2edro.training.trainer import TrainConfig, history_rows, train
from e2edro.training.windows import SeriesData, decision_rows, fraction_bounds


@dataclass(frozen=True)
class CVConfig:
    """Cross-validation grid and folds.

    Args:
        learning_rates: Candidate learning rates.
        epochs: Candidate numbers of epochs.
        n_folds: Number of expanding folds.
        fold_size: Size of each block as a fraction of the training rows.
        n_jobs: Parallel processes for the (learning rate, fold) runs; 1 runs serially.
    """

    learning_rates: tuple[float, ...] = (0.005, 0.0125, 0.02)
    epochs: tuple[int, ...] = (30, 40, 50, 60, 80, 100)
    n_folds: int = 4
    fold_size: float = 0.2
    n_jobs: int = 1

    def __post_init__(self) -> None:
        if not self.learning_rates or not self.epochs:
            raise ValueError("learning_rates and epochs must not be empty.")
        if self.n_folds < 1 or not 0 < self.fold_size < 1:
            raise ValueError("Need n_folds >= 1 and 0 < fold_size < 1.")
        if self.n_folds * self.fold_size >= 1 - 1e-9:
            raise ValueError("The folds do not fit in the training data.")

    def folds(self, n_rows: int) -> list[tuple[int, int]]:
        """(train_stop, val_stop) row bounds of each fold for n_rows training rows."""
        out = []
        for k in range(self.n_folds, 0, -1):
            train_frac = 1.0 - self.fold_size * k
            train_stop, val_stop = fraction_bounds(n_rows, (train_frac, self.fold_size))
            out.append((train_stop, val_stop))
        return out


@dataclass
class CVResult:
    """Cross-validation results.

    Args:
        table: Validation loss per learning rate, epochs and fold.
        summary: Validation loss averaged over folds, per learning rate and epochs.
        lr: Selected learning rate (lowest average validation loss).
        epochs: Selected number of epochs.
        history: Training loss, gamma and delta per learning rate, fold and epoch.
    """

    table: pd.DataFrame
    summary: pd.DataFrame
    lr: float
    epochs: int
    history: pd.DataFrame = field(default_factory=pd.DataFrame)


def _fold_run(
    model_config: ModelConfig,
    loss: LossConfig,
    data: SeriesData,
    lr: float,
    fold: int,
    train_stop: int,
    val_stop: int,
    epochs: tuple[int, ...],
    single_thread: bool,
) -> tuple[list[dict], list[dict], profiling.StageTimer]:
    """Train one (learning rate, fold) to max(epochs) and record the validation losses.

    Returns:
        (validation rows, training-history rows, stage timings of this run).
    """
    if single_thread:
        torch.set_num_threads(1)
        model_config = dataclasses.replace(
            model_config, solver=dataclasses.replace(model_config.solver, n_jobs=1)
        )
    with profiling.capture() as timer, profiling.stage("fold"):
        with profiling.stage("init"):
            model = E2EModel(model_config, data.n_features, data.n_assets)
            model.initialize(data.X[:train_stop], data.Y[:train_stop])
        rows = decision_rows(0, train_stop, model_config.n_obs, loss.horizon)
        val_rows = decision_rows(train_stop, val_stop, model_config.n_obs, loss.horizon)
        with profiling.stage("train"):
            history = train(
                model,
                data,
                rows,
                TrainConfig(lr=lr, epochs=max(epochs), loss=loss),
                val_rows,
                epochs,
            )
    validation = [
        {"lr": lr, "epochs": e, "fold": fold, "val_loss": history.validation[e]} for e in epochs
    ]
    return validation, history_rows(history, lr=lr, fold=fold), timer


def cross_validate(
    model_config: ModelConfig,
    loss: LossConfig,
    data: SeriesData,
    n_train_rows: int,
    config: CVConfig | None = None,
) -> CVResult:
    """Select the learning rate and number of epochs by time-series cross-validation.

    Args:
        model_config: Model to tune (rebuilt and initialized for every run).
        loss: Task-loss configuration.
        data: Aligned series; only the first n_train_rows rows are used.
        n_train_rows: Number of training rows available for cross-validation.
        config: Cross-validation configuration.

    Returns:
        CVResult with the full table, the fold averages and the selected pair.
    """
    config = config if config is not None else CVConfig()
    epochs = tuple(sorted(set(config.epochs)))
    jobs = [
        (lr, k + 1, train_stop, val_stop)
        for lr, (k, (train_stop, val_stop)) in itertools.product(
            config.learning_rates, enumerate(config.folds(n_train_rows))
        )
    ]
    parallel = config.n_jobs != 1
    with profiling.stage("cv"):
        runs = Parallel(n_jobs=config.n_jobs if parallel else 1)(
            delayed(_fold_run)(model_config, loss, data, lr, fold, a, b, epochs, parallel)
            for lr, fold, a, b in jobs
        )
        for _, _, timer in runs:
            profiling.merge(timer)
    table = pd.DataFrame([row for validation, _, _ in runs for row in validation])
    history = pd.DataFrame([row for _, rows, _ in runs for row in rows])
    summary = table.groupby(["lr", "epochs"])["val_loss"].mean().reset_index()
    best = summary.iloc[int(summary["val_loss"].to_numpy().argmin())]  # first minimum, as idxmin
    return CVResult(
        table=table,
        summary=summary,
        lr=float(best["lr"]),
        epochs=int(best["epochs"]),
        history=history,
    )
