"""Training loop of the end-to-end system (paper, Algorithm 1).

Each epoch evaluates the task loss on every training decision date, averages it, takes one Adam
step, and clamps gamma and delta to their bounds (E2EModel.project). Optional minibatches
(batch_size) give several steps per epoch instead.

Memory: a differentiable solve keeps its derivative data (a few MB per problem) until the backward
pass. Each step is therefore processed in chunks of at most chunk_size decision dates: forward and
backward per chunk, with the gradients accumulated before the single optimizer step. The step is
the same as with one big batch; memory is bounded by the chunk size.

Validation losses can be recorded at chosen epochs during a single run. Because training is
deterministic, the state after k epochs equals the end state of a k-epoch run, so one run to the
largest epoch count evaluates every candidate epoch count of a grid search.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import torch

from e2edro import profiling
from e2edro.models.e2e import E2EModel
from e2edro.training.losses import LossConfig, task_loss
from e2edro.training.windows import SeriesData


@dataclass(frozen=True)
class TrainConfig:
    """Training configuration.

    Args:
        lr: Adam learning rate.
        epochs: Number of epochs.
        loss: Task-loss configuration.
        batch_size: Decision dates per step; None uses all dates (one step per epoch, as in
            the paper).
        chunk_size: Most decision dates solved and differentiated at once (memory bound; does
            not change the result).
        seed: Seed for the minibatch order (unused with full batches).
    """

    lr: float = 0.0125
    epochs: int = 50
    loss: LossConfig = field(default_factory=LossConfig)
    batch_size: int | None = None
    chunk_size: int = 64
    seed: int = 0

    def __post_init__(self) -> None:
        if self.lr <= 0:
            raise ValueError("lr must be positive.")
        if self.epochs < 0:
            raise ValueError("epochs must be non-negative.")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("batch_size must be positive or None.")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive.")


@dataclass
class TrainHistory:
    """Record of a training run.

    Args:
        loss: Average training loss of each epoch (before that epoch's update).
        gamma: gamma after each epoch.
        delta: delta after each epoch (empty for non-robust layers).
        validation: Validation loss at the requested epochs, {epoch: loss}.
    """

    loss: list[float] = field(default_factory=list)
    gamma: list[float] = field(default_factory=list)
    delta: list[float] = field(default_factory=list)
    validation: dict[int, float] = field(default_factory=dict)


def _check_gradients(model: E2EModel, epoch: int) -> None:
    """Stop training on a non-finite gradient rather than corrupting the parameters.

    Raises:
        FloatingPointError: If any parameter's gradient is inf or nan.
    """
    bad = [
        name
        for name, p in model.named_parameters()
        if p.grad is not None and not bool(torch.isfinite(p.grad).all())
    ]
    if bad:
        raise FloatingPointError(
            f"Non-finite gradient for {', '.join(bad)} in epoch {epoch} "
            f"(layer {model.config.layer}); the update was not applied."
        )


def history_rows(history: TrainHistory, **keys: float | int) -> list[dict]:
    """One record per epoch (loss, gamma, delta), tagged with keys such as lr and fold."""
    rows: list[dict] = []
    for i, loss in enumerate(history.loss):
        delta = history.delta[i] if history.delta else float("nan")
        rows.append(
            {**keys, "epoch": i + 1, "loss": loss, "gamma": history.gamma[i], "delta": delta}
        )
    return rows


@torch.no_grad()
def predict(
    model: E2EModel, data: SeriesData, rows: torch.Tensor, chunk_size: int = 256
) -> tuple[torch.Tensor, torch.Tensor]:
    """Portfolios and predictions for decision rows, without gradients, in chunks.

    Args:
        model: The model.
        data: Aligned series.
        rows: Decision rows.
        chunk_size: Most decision dates solved at once.

    Returns:
        (z, y_hat), each of shape (len(rows), n).
    """
    parts = [model(data.X, data.Y, chunk) for chunk in rows.split(chunk_size)]
    return torch.cat([z for z, _ in parts]), torch.cat([y for _, y in parts])


@torch.no_grad()
def evaluate(
    model: E2EModel, data: SeriesData, rows: torch.Tensor, loss: LossConfig, chunk_size: int = 256
) -> float:
    """Average task loss over decision rows, without gradients.

    Args:
        model: The model.
        data: Aligned series.
        rows: Decision rows.
        loss: Loss configuration (its horizon sets the look-ahead window).
        chunk_size: Most decision dates solved at once.

    Returns:
        Mean task loss.
    """
    z, y_hat = predict(model, data, rows, chunk_size)
    return float(task_loss(z, y_hat, data.lookahead(rows, loss.horizon), loss).mean())


def train(
    model: E2EModel,
    data: SeriesData,
    rows: torch.Tensor,
    config: TrainConfig,
    val_rows: torch.Tensor | None = None,
    eval_epochs: Iterable[int] = (),
) -> TrainHistory:
    """Train a model in place.

    Args:
        model: Model to train (call model.initialize first to reset it).
        data: Aligned series.
        rows: Training decision rows.
        config: Training configuration.
        val_rows: Validation decision rows, required if eval_epochs is not empty.
        eval_epochs: Epoch counts after which to record the validation loss.

    Returns:
        TrainHistory of the run.
    """
    eval_epochs = sorted(set(eval_epochs))
    if eval_epochs and val_rows is None:
        raise ValueError("val_rows is required when eval_epochs is given.")
    val_rows = val_rows if val_rows is not None else rows[:0]
    if eval_epochs and eval_epochs[-1] > config.epochs:
        raise ValueError(f"eval_epochs exceed the number of epochs ({config.epochs}).")

    history = TrainHistory()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or config.epochs == 0:
        if 0 in eval_epochs:
            with profiling.stage("validate"):
                history.validation[0] = evaluate(model, data, val_rows, config.loss)
        return history

    # Single-tensor Adam: same update; avoids the multi-tensor path, which imports torch.distributed
    # on first use (about a second per process) and has no benefit for a few small tensors. The
    # first Adam() of a process still takes ~1.7 s (torch loads its compiler stack), hence a stage.
    with profiling.stage("setup"):
        optimizer = torch.optim.Adam(params, lr=config.lr, foreach=False)
    lookahead = data.lookahead(rows, config.loss.horizon)
    generator = torch.Generator().manual_seed(config.seed)
    batch_size = config.batch_size or len(rows)

    for epoch in range(1, config.epochs + 1):
        order = torch.randperm(len(rows), generator=generator) if batch_size < len(rows) else None
        epoch_loss = 0.0
        for start in range(0, len(rows), batch_size):
            idx = (
                slice(start, start + batch_size)
                if order is None
                else order[start : start + batch_size]
            )
            step_rows, step_lookahead = rows[idx], lookahead[idx]
            optimizer.zero_grad()
            for chunk in torch.arange(len(step_rows)).split(config.chunk_size):
                with profiling.stage("forward"):
                    z, y_hat = model(data.X, data.Y, step_rows[chunk])
                    losses = task_loss(z, y_hat, step_lookahead[chunk], config.loss)
                with profiling.stage("backward"):
                    (losses.sum() / len(step_rows)).backward()  # accumulates the step's mean loss
                epoch_loss += losses.sum().item()
            _check_gradients(model, epoch)
            with profiling.stage("step"):
                optimizer.step()
                model.project()
        history.loss.append(epoch_loss / len(rows))
        history.gamma.append(model.gamma.item())
        if model.delta is not None:
            history.delta.append(model.delta.item())
        if epoch in eval_epochs:
            with profiling.stage("validate"):
                history.validation[epoch] = evaluate(model, data, val_rows, config.loss)
    return history
