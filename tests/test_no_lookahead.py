"""No lookahead: training and decisions are invariant to corrupting all later data.

A decision at row t may use X rows <= t (features observed before y_t) and Y rows < t; training on
the block before row start may use no row >= start (the look-ahead windows of the task loss stay
inside the block). Corrupting everything those rules exclude must change nothing, bit for bit.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from e2edro.enums import LayerType
from e2edro.models.e2e import E2EModel, ModelConfig
from e2edro.training.losses import LossConfig
from e2edro.training.trainer import TrainConfig, predict, train
from e2edro.training.windows import SeriesData, decision_rows

LOSS = LossConfig(horizon=4)


def corrupt(data: SeriesData, x_from: int, y_from: int, seed: int = 0) -> SeriesData:
    """Replace X rows >= x_from and Y rows >= y_from with noise."""
    g = torch.Generator().manual_seed(seed)
    X, Y = data.X.clone(), data.Y.clone()
    X[x_from:] = torch.randn(X[x_from:].shape, generator=g, dtype=torch.float64)
    Y[y_from:] = torch.randn(Y[y_from:].shape, generator=g, dtype=torch.float64)
    return dataclasses.replace(data, X=X, Y=Y)


@pytest.mark.parametrize("layer", [LayerType.BASE, LayerType.NOMINAL, LayerType.HELLINGER])
def test_training_and_decisions_ignore_future_data(
    small_data: SeriesData, layer: LayerType
) -> None:
    config = ModelConfig(layer, n_obs=20, seed=3)
    start = 120
    rows = decision_rows(0, start, config.n_obs, LOSS.horizon)
    models = []
    for data in (small_data, corrupt(small_data, start, start)):
        model = E2EModel(config, data.n_features, data.n_assets)
        model.initialize(data.X[:start], data.Y[:start])
        train(model, data, rows, TrainConfig(lr=0.02, epochs=2, loss=LOSS))
        models.append(model)
    for a, b in zip(models[0].parameters(), models[1].parameters(), strict=True):
        assert torch.equal(a, b)

    model = models[0]
    for t in (start, start + 7, start + 19):
        row = torch.tensor([t])
        z, y_hat = predict(model, small_data, row)
        z_future, y_hat_future = predict(model, corrupt(small_data, t + 1, t, seed=t), row)
        assert torch.equal(z, z_future) and torch.equal(y_hat, y_hat_future)
