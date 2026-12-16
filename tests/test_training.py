"""Windows, losses, trainer and cross-validation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from e2edro.enums import LayerType, PerformanceLoss
from e2edro.models.e2e import E2EModel, ModelConfig
from e2edro.training.cv import CVConfig, cross_validate
from e2edro.training.losses import LossConfig, performance_loss, task_loss
from e2edro.training.trainer import TrainConfig, evaluate, train
from e2edro.training.windows import SeriesData, decision_rows, fraction_bounds

LOSS = LossConfig(horizon=4)


def test_decision_rows_and_bounds() -> None:
    assert decision_rows(0, 120, 104, 13).tolist() == [104, 105, 106, 107]
    assert decision_rows(110, 115, 104, 1).tolist() == list(range(110, 115))
    with pytest.raises(ValueError):
        decision_rows(0, 110, 104, 13)
    assert fraction_bounds(680, (0.2, 0.2)) == [136, 272]


def test_cv_folds_follow_original_code() -> None:
    assert CVConfig().folds(680) == [(136, 272), (272, 408), (408, 544), (544, 680)]
    assert CVConfig(n_folds=1).folds(840) == [(672, 840)]
    with pytest.raises(ValueError):
        CVConfig(n_folds=5)


def test_lookahead_and_losses(small_data: SeriesData) -> None:
    rows = torch.tensor([30, 31])
    look = small_data.lookahead(rows, 3)
    assert torch.equal(look[1, 0], small_data.Y[31]) and torch.equal(look[0, 2], small_data.Y[32])
    z = torch.full((2, small_data.n_assets), 1 / small_data.n_assets, dtype=torch.float64)
    rets = look.mean(dim=2)
    expected = -rets.mean(dim=1) / rets.std(dim=1)
    assert torch.allclose(performance_loss(z, look, PerformanceLoss.SHARPE), expected)
    y_hat = torch.zeros_like(z)
    mse = (look[:, 0] ** 2).mean(dim=1)
    assert torch.allclose(task_loss(z, y_hat, look, LossConfig(horizon=3)), expected + 0.5 * mse)
    with pytest.raises(ValueError):
        LossConfig(horizon=1)


def test_checkpoint_validation_equals_shorter_run(small_data: SeriesData) -> None:
    """The validation loss after k epochs of a long run equals that of a k-epoch run."""
    config = ModelConfig(LayerType.NOMINAL, n_obs=20, seed=3)
    rows, val = decision_rows(0, 100, 20, 4), decision_rows(100, 140, 20, 4)

    def fresh() -> E2EModel:
        model = E2EModel(config, small_data.n_features, small_data.n_assets)
        model.initialize(small_data.X[:100], small_data.Y[:100])
        return model

    long = train(fresh(), small_data, rows, TrainConfig(lr=0.02, epochs=3, loss=LOSS), val, (2, 3))
    short_model = fresh()
    train(short_model, small_data, rows, TrainConfig(lr=0.02, epochs=2, loss=LOSS))
    assert long.validation[2] == pytest.approx(
        evaluate(short_model, small_data, val, LOSS), rel=1e-6
    )
    assert len(long.loss) == 3 and len(long.gamma) == 3


def test_training_updates_parameters(small_data: SeriesData) -> None:
    model = E2EModel(
        ModelConfig(LayerType.HELLINGER, n_obs=20), small_data.n_features, small_data.n_assets
    )
    model.initialize(small_data.X[:100], small_data.Y[:100])
    gamma0, delta0 = float(model.gamma), float(model.delta)
    train(
        model,
        small_data,
        decision_rows(0, 100, 20, 4),
        TrainConfig(lr=0.05, epochs=2, loss=LOSS, batch_size=30),
    )
    assert float(model.gamma) != gamma0 and float(model.delta) != delta0
    assert float(model.gamma) >= model.config.param_floor


def test_untrainable_model_is_untouched(small_data: SeriesData) -> None:
    model = E2EModel(
        ModelConfig(LayerType.NOMINAL, n_obs=20, learn_theta=False, learn_gamma=False),
        small_data.n_features,
        small_data.n_assets,
    )
    history = train(model, small_data, decision_rows(0, 100, 20, 4), TrainConfig(loss=LOSS))
    assert history.loss == []


def test_cross_validate_selects_from_grid(small_data: SeriesData) -> None:
    config = ModelConfig(LayerType.NOMINAL, n_obs=20)
    cv = CVConfig(learning_rates=(0.01, 0.03), epochs=(1, 2), n_folds=2, fold_size=0.3)
    result = cross_validate(config, LOSS, small_data, 150, cv)
    assert len(result.table) == 2 * 2 * 2 and len(result.summary) == 4
    best = result.summary.loc[result.summary["val_loss"].idxmin()]
    assert (result.lr, result.epochs) == (best["lr"], best["epochs"])


def test_parallel_cross_validation_matches_serial(small_data: SeriesData) -> None:
    config = ModelConfig(LayerType.NOMINAL, n_obs=20)
    grid = dict(learning_rates=(0.01, 0.03), epochs=(1,), n_folds=1, fold_size=0.3)
    serial = cross_validate(config, LOSS, small_data, 150, CVConfig(**grid))
    parallel = cross_validate(config, LOSS, small_data, 150, CVConfig(**grid, n_jobs=2))
    assert np.allclose(serial.table["val_loss"], parallel.table["val_loss"], atol=1e-6)


def test_chunked_step_equals_single_batch(small_data: SeriesData) -> None:
    """Gradient accumulation over chunks gives the same update as one big batch.

    Up to floating-point summation order, which Adam's normalization can amplify on near-zero
    gradient components (about 3e-5 for the Hellinger layer), hence the nominal layer here.
    """
    config = ModelConfig(LayerType.NOMINAL, n_obs=20, seed=4)
    rows = decision_rows(0, 100, 20, 4)
    params = []
    for chunk in (len(rows), 7):
        model = E2EModel(config, small_data.n_features, small_data.n_assets)
        model.initialize(small_data.X[:100], small_data.Y[:100])
        train(model, small_data, rows, TrainConfig(lr=0.02, epochs=2, loss=LOSS, chunk_size=chunk))
        params.append(torch.cat([p.detach().ravel() for p in model.parameters()]))
    assert torch.allclose(params[0], params[1], atol=1e-7)


def test_training_stops_on_non_finite_gradients(
    small_data: SeriesData, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = ModelConfig(LayerType.NOMINAL, n_obs=20, seed=3)
    model = E2EModel(config, small_data.n_features, small_data.n_assets)
    model.initialize(small_data.X[:100], small_data.Y[:100])
    forward = E2EModel.forward

    def poisoned(
        self: E2EModel, X: torch.Tensor, Y: torch.Tensor, index: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z, y_hat = forward(self, X, Y, index)
        return z * torch.tensor(float("nan")), y_hat

    monkeypatch.setattr(E2EModel, "forward", poisoned)
    before = model.gamma.item()
    with pytest.raises(FloatingPointError, match="epoch 1"):
        train(
            model,
            small_data,
            decision_rows(0, 100, 20, 4),
            TrainConfig(lr=0.02, epochs=2, loss=LOSS),
        )
    assert model.gamma.item() == before  # no update applied
