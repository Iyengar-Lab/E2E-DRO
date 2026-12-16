"""End-to-end model: initialization, reset, projection, batched forward pass."""

from __future__ import annotations

import pytest
import torch

from e2edro import profiling
from e2edro.enums import LayerType, PredictorType
from e2edro.models.e2e import E2EModel, ModelConfig
from e2edro.models.predictors import LinearPredictor, build_predictor
from e2edro.runner import SystemSpec, _bound_warnings
from e2edro.training.windows import SeriesData


def test_initial_parameters_match_original_code() -> None:
    """Seed 1000 gives the paper's gamma = 0.046 and delta = 0.312 (Table 3)."""
    model = E2EModel(ModelConfig(LayerType.HELLINGER, seed=1000), 8, 20)
    assert float(model.gamma) == pytest.approx(0.045515, abs=1e-6)
    assert float(model.delta) == pytest.approx(0.311553, abs=1e-6)


def test_learnable_flags_and_reset(small_data: SeriesData) -> None:
    config = ModelConfig(LayerType.HELLINGER, n_obs=20, learn_theta=False, learn_delta=False)
    model = E2EModel(config, small_data.n_features, small_data.n_assets)
    assert model.gamma.requires_grad and not model.delta.requires_grad
    assert not any(p.requires_grad for p in model.predictor.parameters())
    gamma0 = float(model.gamma)
    with torch.no_grad():
        model.gamma.fill_(-1.0)
    model.project()
    assert float(model.gamma) == pytest.approx(config.param_floor)
    model.reset()
    assert float(model.gamma) == pytest.approx(gamma0)


def test_ols_initialization(small_data: SeriesData) -> None:
    model = E2EModel(
        ModelConfig(LayerType.NOMINAL, n_obs=20), small_data.n_features, small_data.n_assets
    )
    X, Y = small_data.X[:100], small_data.Y[:100]
    model.initialize(X, Y)
    design = torch.cat([torch.ones(100, 1, dtype=torch.float64), X], dim=1)
    coef = torch.linalg.lstsq(design, Y).solution
    assert torch.allclose(model.predictor.bias, coef[0], atol=1e-10)
    no_ols = E2EModel(
        ModelConfig(LayerType.NOMINAL, n_obs=20, ols_init=False),
        small_data.n_features,
        small_data.n_assets,
    )
    before = no_ols.predictor.weight.detach().clone()
    no_ols.initialize(X, Y)
    assert torch.equal(no_ols.predictor.weight, before)


def test_batched_forward_equals_one_by_one(small_data: SeriesData) -> None:
    model = E2EModel(
        ModelConfig(LayerType.TV, n_obs=20), small_data.n_features, small_data.n_assets
    )
    rows = torch.tensor([20, 57, 90])
    with torch.no_grad():
        z_batch, y_batch = model(small_data.X, small_data.Y, rows)
        for i, t in enumerate(rows):
            z_one, y_one = model(small_data.X, small_data.Y, t.reshape(1))
            assert torch.allclose(z_batch[i], z_one[0], atol=1e-7)
            assert torch.allclose(y_batch[i], y_one[0])
    with pytest.raises(ValueError):
        model(small_data.X, small_data.Y, torch.tensor([5]))


def test_predictor_shapes() -> None:
    for kind in PredictorType:
        net = build_predictor(kind, 5, 10)
        assert net(torch.zeros(3, 5, dtype=torch.float64)).shape == (3, 10)
    assert isinstance(build_predictor("linear", 5, 10), LinearPredictor)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        ModelConfig(n_obs=1)
    with pytest.raises(ValueError):
        ModelConfig(gamma_range=(0.1, 0.05))


def test_delta_bounds_and_projection_counters() -> None:
    config = ModelConfig(LayerType.HELLINGER, n_obs=104)
    model = E2EModel(config, 8, 20)
    lo, hi = config.delta_bounds
    assert lo == config.param_floor
    assert hi == pytest.approx(0.95 * model.decision.delta_max(104))
    with profiling.capture() as timer:
        model.project()  # inside the bounds: nothing clamped
        with torch.no_grad():
            model.delta.fill_(10.0)
        model.project()
        with torch.no_grad():
            model.delta.fill_(-1.0)
            model.gamma.fill_(-1.0)
        model.project()
    assert float(model.delta) == pytest.approx(lo) and float(model.gamma) == pytest.approx(lo)
    assert timer.counters == {
        "param.updates": 3,
        "param.delta_cap": 1,
        "param.delta_floor": 1,
        "param.gamma_floor": 1,
    }
    uncapped = ModelConfig(LayerType.HELLINGER, delta_cap=None)
    assert uncapped.delta_bounds == (uncapped.param_floor, float("inf"))


def test_delta_cap_validation() -> None:
    with pytest.raises(ValueError, match="delta_cap"):
        ModelConfig(LayerType.HELLINGER, delta_cap=1.0)
    with pytest.raises(ValueError, match="outside its bounds"):
        E2EModel(ModelConfig(LayerType.HELLINGER, delta_init=1.79), 8, 20)


def test_bound_warnings_split_cv_and_backtest() -> None:
    system = SystemSpec("DR", ModelConfig(LayerType.HELLINGER))
    timer = profiling.StageTimer(
        counters={
            "cv/fold/train/step/param.updates": 100,
            "cv/fold/train/step/param.delta_cap": 7,
            "rolling/window/train/step/param.updates": 40,
        }
    )
    (line,) = _bound_warnings(system, timer)
    assert "delta at its cap (0.95 delta_max = 1.714)" in line
    assert "7 of 100 updates in cross-validation and 0 of 40 updates in the backtest" in line
    assert _bound_warnings(system, profiling.StageTimer()) == []
