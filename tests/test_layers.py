"""Optimization layers: formulations, duality, backends, registry, and the original code."""

from __future__ import annotations

import dataclasses
import logging

import cvxpy as cp
import numpy as np
import pytest
import torch

from e2edro.enums import LayerType, RiskMeasure
from e2edro.layers import (
    HellingerLayer,
    OptimizationLayer,
    SolverConfig,
    TVLayer,
    build_layer,
    layer_class,
    register_layer,
    registered_layers,
)
from e2edro.layers.core import Params, ProblemSpec, Solution
from e2edro.layers.hellinger_solver import HellingerProblem
from e2edro.layers.robust import error_scale
from e2edro.models.e2e import E2EModel, ModelConfig

T, N = 30, 5
GENERIC_EXACT = SolverConfig(backend="cvxpylayers", mode="dense")


def random_inputs(
    seed: int, T: int = T, n: int = N, batch: int = 3, scale: float = 0.02, delta: float = 0.2
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random errors with a common factor, predictions, gamma and delta (all requiring grad)."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0, scale, (batch, T, 1))
    errors = torch.tensor(common + rng.normal(0, scale, (batch, T, n)), requires_grad=True)
    y_hat = torch.tensor(rng.normal(0.002, 0.004, (batch, n)), requires_grad=True)
    gamma = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
    delta = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
    return errors, y_hat, gamma, delta


def compare_backends(
    name: str, risk: RiskMeasure, seed: int, T: int = T, n: int = N, delta: float = 0.2
) -> None:
    """Portfolios and gradients of the implicit backend match the generic backend (dense mode)."""
    inputs = random_inputs(seed, T, n, delta=delta)
    weights = torch.tensor(np.random.default_rng(seed + 1).normal(size=(3, n)))
    results = []
    for solver in (SolverConfig(), GENERIC_EXACT):
        layer = build_layer(name, n, T, risk, solver)
        for x in inputs:
            x.grad = None
        z = layer(*inputs)
        (weights * z).sum().backward()
        grads = [x.grad.clone() if x.grad is not None else torch.zeros_like(x) for x in inputs]
        results.append((z.detach(), grads))
    (z_imp, g_imp), (z_gen, g_gen) = results
    # The generic path (diffcp turns the quadratic into a second-order cone) is accurate to
    # about 1e-4 in the weights at this scale; the implicit path is exact for its active set
    # (exactness itself is checked by gradcheck and test_nominal_variance_layer_is_mean_variance_qp).
    assert (z_imp - z_gen).abs().max() < 3e-4
    for got, expected in zip(g_imp, g_gen, strict=True):
        assert (got - expected).norm() <= 1e-3 * expected.norm() + 1e-8


# ------------------------------------------------------------------------ formulations
def test_registry_and_delta_max() -> None:
    assert {"base", "nominal", "hellinger", "tv"} <= set(registered_layers())
    assert layer_class(LayerType.HELLINGER) is HellingerLayer
    assert HellingerLayer.delta_max(104) == pytest.approx(2 * (1 - 1 / np.sqrt(104)))
    assert TVLayer.delta_max(104) == pytest.approx(2 * (1 - 1 / 104))
    with pytest.raises(KeyError):
        layer_class("unknown")
    with pytest.raises(KeyError):
        ModelConfig(layer="unknown")


@pytest.mark.parametrize("name", ["base", "nominal", "hellinger", "tv"])
@pytest.mark.parametrize("risk", list(RiskMeasure))
def test_layers_build_dpp_problems(name: str, risk: RiskMeasure) -> None:
    layer = build_layer(name, N, T, risk)
    assert layer.problem.is_dpp()
    assert layer.has_implicit == (name != "base" and risk == "variance")


def test_base_layer_picks_best_prediction() -> None:
    _, y_hat, _, _ = random_inputs(0)
    with torch.no_grad():
        z = build_layer("base", N, T)(None, y_hat)
    assert (z.argmax(dim=1) == y_hat.argmax(dim=1)).all()
    assert torch.allclose(z.max(dim=1).values, torch.ones(3, dtype=torch.float64), atol=1e-6)


def test_nominal_variance_layer_is_mean_variance_qp() -> None:
    errors, y_hat, gamma, _ = random_inputs(1)
    with torch.no_grad():
        z = build_layer("nominal", N, T)(errors, y_hat, gamma)
    for b in range(3):
        sigma = np.cov(errors[b].detach().numpy(), rowvar=False, bias=True)  # Corollary A.1
        w = cp.Variable(N, nonneg=True)
        objective = cp.quad_form(w, sigma) - 0.05 * y_hat[b].detach().numpy() @ w
        problem = cp.Problem(cp.Minimize(objective), [cp.sum(w) == 1])
        problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
        assert np.abs(z[b].numpy() - w.value).max() < 1e-5


@pytest.mark.parametrize("name", ["hellinger", "tv"])
@pytest.mark.parametrize("risk", list(RiskMeasure))
def test_robust_dual_matches_worst_case(name: str, risk: RiskMeasure) -> None:
    """At the layer's optimum the dual objective equals the primal worst case (Appendix 3)."""
    errors, y_hat, gamma, delta = (x.detach() for x in random_inputs(2, batch=1))
    layer = build_layer(name, N, T, risk)
    with torch.no_grad():
        z = layer(errors, y_hat, gamma, delta)[0].numpy()
    port = errors[0].numpy() @ z
    p, q = cp.Variable(T, nonneg=True), np.full(T, 1 / T)
    if name == "hellinger":
        distance = 2 - 2 * cp.sum(cp.sqrt(cp.multiply(p, q)))
    else:
        distance = cp.norm1(p - q)
    values = []  # min over c of the max over p (Sion), scanning c on a fine grid
    for c0 in np.linspace(port.min(), port.max(), 401):
        r = (port - c0) ** 2 if risk is RiskMeasure.VARIANCE else np.abs(port - c0)
        worst = cp.Problem(cp.Maximize(r @ p), [cp.sum(p) == 1, distance <= float(delta)])
        values.append(worst.solve())
    primal = min(values) - float(gamma) * float(y_hat[0].numpy() @ z)
    for parameter, value in zip(
        layer._cvx_parameters, layer.parameters_from(errors, y_hat, gamma, delta), strict=True
    ):
        parameter.value = value[0].numpy()
    layer.problem.solve(solver=cp.CLARABEL)
    # The layer solves in units where the errors have unit RMS (objective scaled by s^k).
    power = 2 if risk is RiskMeasure.VARIANCE else 1
    scaled = float(error_scale(errors)[0]) ** power
    assert primal == pytest.approx(layer.problem.value / scaled, rel=2e-3, abs=1e-7)


# ---------------------------------------------------------------------------- backends
@pytest.mark.parametrize("seed", [10, 11, 12])
def test_nominal_implicit_matches_generic(seed: int) -> None:
    compare_backends("nominal", RiskMeasure.VARIANCE, seed)


@pytest.mark.parametrize("seed", [20, 21, 22])
def test_hellinger_implicit_matches_generic(seed: int) -> None:
    compare_backends("hellinger", RiskMeasure.VARIANCE, seed)


# delta * T / 2 an integer is a kink of the TV layer in delta (tested separately); the other TV
# tests use delta = 0.25 (T = 30) and 0.23 (T = 104).
@pytest.mark.parametrize("seed", [70, 72])
def test_tv_implicit_matches_generic(seed: int) -> None:
    compare_backends("tv", RiskMeasure.VARIANCE, seed, delta=0.25)


def test_implicit_matches_generic_at_paper_size() -> None:
    compare_backends("nominal", RiskMeasure.VARIANCE, 30, T=104, n=20)
    compare_backends("hellinger", RiskMeasure.VARIANCE, 31, T=104, n=20)


@pytest.mark.parametrize(
    ("seed", "n_obs", "n", "delta_value"), [(71, 30, 5, 0.25), (32, 104, 20, 0.23)]
)
def test_tv_implicit_gradients_match_finite_differences(
    seed: int, n_obs: int, n: int, delta_value: float
) -> None:
    """TV gradients against central differences of the exact (active-set refined) solution.

    cvxpylayers is not a reliable reference here: in dense mode it is off by orders of magnitude
    for one sample of seed 71, and by about 40% (relative norm) at paper size (seed 32).
    """
    inputs = random_inputs(seed, n_obs, n, delta=delta_value)
    errors, y_hat, gamma, delta = (x.detach() for x in inputs)
    layer = build_layer("tv", n, n_obs)
    weights = torch.tensor(np.random.default_rng(seed + 1).normal(size=(3, n)))

    def objective(e: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        params = layer.parameters_from(e, y, gamma, delta)
        z, valid = layer.implicit_solution(params, layer.solve(params))
        assert bool(valid.all())
        return (weights * z).sum(dim=1)

    e, y = errors.clone().requires_grad_(True), y_hat.clone().requires_grad_(True)
    objective(e, y).sum().backward()
    e_grad, y_grad = e.grad, y.grad
    assert e_grad is not None and y_grad is not None
    with torch.no_grad():
        z_generic = build_layer("tv", n, n_obs, solver=GENERIC_EXACT)(errors, y_hat, gamma, delta)
        params = layer.parameters_from(errors, y_hat, gamma, delta)
        z_implicit, _ = layer.implicit_solution(params, layer.solve(params))
    assert (z_implicit - z_generic).abs().max() < 3e-4

    rng, h = np.random.default_rng(seed), 1e-7
    entries: list[tuple[str, int, int, int]] = [("y", b, 0, i) for b in range(3) for i in range(n)]
    entries += [
        ("e", b, int(rng.integers(n_obs)), int(rng.integers(n))) for b in range(3) for _ in range(4)
    ]
    with torch.no_grad():
        for kind, b, t, i in entries:
            de, dy = torch.zeros_like(errors), torch.zeros_like(y_hat)
            if kind == "y":
                dy[b, i], analytic = h, y_grad[b, i]
            else:
                de[b, t, i], analytic = h, e_grad[b, t, i]
            numerical = (objective(errors + de, y_hat + dy) - objective(errors - de, y_hat - dy))[b]
            numerical = numerical / (2 * h)
            assert abs(float(analytic - numerical)) <= 1e-6 + 1e-5 * abs(float(numerical))


def test_tv_lattice_delta_gives_right_derivative() -> None:
    """delta * T / 2 = 3: no scenario is partly removed, so z has a kink in delta. The implicit
    form stays valid: exact gradients in the other inputs, the right-derivative in delta."""
    errors, y_hat, gamma, delta = (x.detach() for x in random_inputs(70))
    layer = build_layer("tv", N, T)
    weights = torch.tensor(np.random.default_rng(71).normal(size=(3, N)))

    def objective(y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        params = layer.parameters_from(errors, y, gamma, d)
        z, valid = layer.implicit_solution(params, layer.solve(params))
        assert bool(valid.all())
        return (weights * z).sum()

    y, d = y_hat.clone().requires_grad_(True), delta.clone().requires_grad_(True)
    objective(y, d).backward()
    h = 1e-6
    with torch.no_grad():
        base = objective(y_hat, delta)
        right = (objective(y_hat, delta + h) - base) / h
        left = (base - objective(y_hat, delta - h)) / h
        for b, i in [(0, 0), (1, 2), (2, 4)]:
            dy = torch.zeros_like(y_hat)
            dy[b, i] = h
            numerical = (objective(y_hat + dy, delta) - objective(y_hat - dy, delta)) / (2 * h)
            assert float(y.grad[b, i]) == pytest.approx(float(numerical), rel=1e-5, abs=1e-6)
    assert float(d.grad) == pytest.approx(float(right), rel=1e-4)
    assert abs(float(right - left)) > 1e-2  # a genuine kink


@pytest.mark.parametrize("name", ["nominal", "hellinger", "tv"])
def test_implicit_gradcheck(name: str) -> None:
    errors, y_hat, gamma, delta = random_inputs(40, batch=1, delta=0.25)
    layer = build_layer(name, N, T)

    def f(y_hat: torch.Tensor, gamma: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return layer(errors.detach(), y_hat, gamma, delta)

    assert torch.autograd.gradcheck(f, (y_hat, gamma, delta), eps=1e-6, atol=1e-5, rtol=1e-3)


def test_fallback_to_generic(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    inputs = random_inputs(50)
    layer = build_layer("hellinger", N, T)
    original = HellingerLayer.implicit_solution

    def half_invalid(
        self: HellingerLayer, params: Params, solution: Solution
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z, valid = original(self, params, solution)
        return z, valid & torch.tensor([True, False, True])

    monkeypatch.setattr(HellingerLayer, "implicit_solution", half_invalid)
    with caplog.at_level(logging.DEBUG, logger="e2edro.layers.core"):
        z = layer(*inputs)
    assert "1 of 3 samples" in caplog.text
    z.sum().backward()
    assert inputs[1].grad is not None and torch.isfinite(inputs[1].grad).all()
    reference = build_layer("hellinger", N, T, solver=GENERIC_EXACT)(*inputs)
    assert (z - reference).abs().max() < 1e-4


def test_custom_layer_works_with_generic_backward() -> None:
    """A new layer needs only build_problem and parameters_from to be trainable."""

    @register_layer
    class RidgeTilt(OptimizationLayer):
        name = "test_ridge_tilt"

        def build_problem(self) -> ProblemSpec:
            z = cp.Variable(self.n_assets, nonneg=True, name="z")
            y_hat = cp.Parameter(self.n_assets, name="y_hat")
            gamma = cp.Parameter(nonneg=True, name="gamma")
            mu = cp.Variable(name="mu")
            objective = cp.sum_squares(z) - gamma * mu
            problem = cp.Problem(cp.Minimize(objective), [cp.sum(z) == 1, mu == y_hat @ z])
            return problem, [y_hat, gamma], [z]

        def parameters_from(
            self,
            errors: torch.Tensor | None,
            y_hat: torch.Tensor,
            gamma: torch.Tensor | None,
            delta: torch.Tensor | None,
        ) -> Params:
            return [y_hat, gamma.expand(y_hat.shape[0])]

    config = ModelConfig(layer="test_ridge_tilt", n_obs=T)
    model = E2EModel(config, 3, N)
    assert not model.decision.has_implicit
    X = torch.randn(40, 3, dtype=torch.float64)
    Y = 0.01 * torch.randn(40, N, dtype=torch.float64)
    z, _ = model(X, Y, torch.tensor([T, T + 1]))
    z.sum().backward()
    assert model.gamma.grad is not None


# ------------------------------------------------------------------ the original code
def test_layers_match_legacy_reference(reference: np.lib.npyio.NpzFile) -> None:
    """Same portfolios as the original code on the reference windows (OLS weights, seed 1000)."""
    for layer, key in [("base", "base_mod"), ("nominal", "nominal"), ("hellinger", "hellinger"),
                       ("tv", "tv")]:  # fmt: skip
        model = E2EModel(ModelConfig(layer=layer), 8, 20)
        with torch.no_grad():
            model.predictor.weight.copy_(torch.tensor(reference[f"{key}/theta_weight"]))
            model.predictor.bias.copy_(torch.tensor(reference[f"{key}/theta_bias"]))
        for w in (0, 140, 281, 422, 562):
            x = torch.tensor(reference[f"data/w{w}/x"])
            y = torch.tensor(reference[f"data/w{w}/y"])
            Y = torch.cat([y, torch.zeros(1, 20, dtype=torch.float64)])
            with torch.no_grad():
                z, _ = model(x, Y, torch.tensor([104]))
            assert np.abs(z[0].numpy() - reference[f"{key}/w{w}/z"]).max() < 5e-4, (layer, w)


@pytest.mark.parametrize("backend", ["implicit", "cvxpylayers"])
def test_nominal_gradients_match_legacy_reference(
    reference: np.lib.npyio.NpzFile, backend: str
) -> None:
    """Gradients of the original task loss w.r.t. the predictor match the original code."""
    solver = dataclasses.replace(SolverConfig(), backend=backend)
    model = E2EModel(ModelConfig(layer="nominal", solver=solver), 8, 20)
    for w in (0, 281, 562):
        with torch.no_grad():
            model.predictor.weight.copy_(torch.tensor(reference["nominal/theta_weight"]))
            model.predictor.bias.copy_(torch.tensor(reference["nominal/theta_bias"]))
        x = torch.tensor(reference[f"data/w{w}/x"])
        y = torch.tensor(reference[f"data/w{w}/y"])
        y_perf = torch.tensor(reference[f"data/w{w}/y_perf"])  # 14 rows in the original code
        model.zero_grad()
        z, y_hat = model(x, torch.cat([y, y_perf[:1]]), torch.tensor([104]))
        rets = y_perf @ z[0]
        loss = -rets.mean() / rets.std() + (0.5 / 20) * ((y_hat[0] - y_perf[0]) ** 2).mean()
        loss.backward()
        expected = reference[f"nominal/w{w}/grad_weight"]
        got = model.predictor.weight.grad.numpy()
        # The original code (ECOS capped at 120 iterations, LSQR) is accurate to about 2e-3.
        assert np.linalg.norm(got - expected) <= 5e-3 * np.linalg.norm(expected)


@pytest.mark.parametrize("seed", [60, 61])
def test_nominal_active_set_forward_is_exact(seed: int) -> None:
    """The batched active-set solve matches a high-precision QP solve at paper size."""
    errors, y_hat, gamma, _ = (x.detach() for x in random_inputs(seed, T=104, n=20, batch=4))
    with torch.no_grad():
        z = build_layer("nominal", 20, 104)(errors, y_hat, gamma)
    for b in range(4):
        sigma = np.cov(errors[b].numpy(), rowvar=False, bias=True)
        w = cp.Variable(20, nonneg=True)
        objective = cp.quad_form(w, sigma) - float(gamma) * y_hat[b].numpy() @ w
        problem = cp.Problem(cp.Minimize(objective), [cp.sum(w) == 1])
        problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-14, tol_gap_rel=1e-14, tol_feas=1e-14)
        assert np.abs(z[b].numpy() - w.value).max() < 2e-5
        # the active-set solution is at least as good as the solver's
        assert (
            z[b].numpy() @ sigma @ z[b].numpy() - float(gamma) * y_hat[b].numpy() @ z[b].numpy()
            <= problem.value + 1e-12
        )


def test_nominal_active_set_falls_back_to_cvxpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Samples that the active-set iterations do not settle are seeded from the CVXPY solve."""
    from e2edro.layers import NominalLayer

    inputs = [x.detach() for x in random_inputs(62)]
    reference = build_layer("nominal", N, T)(*inputs[:3])
    original = NominalLayer._active_set_method
    calls = []

    def capped(
        self: NominalLayer,
        sigma: torch.Tensor,
        y_hat: torch.Tensor,
        gamma: torch.Tensor,
        active: torch.Tensor,
        max_iter: int = 50,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(1)
        return original(self, sigma, y_hat, gamma, active, max_iter=1 if len(calls) == 1 else 50)

    monkeypatch.setattr(NominalLayer, "_active_set_method", capped)
    with torch.no_grad():
        z = build_layer("nominal", N, T)(*inputs[:3])
    assert len(calls) == 2
    assert (z - reference).abs().max() < 1e-10


@pytest.mark.parametrize("risk", list(RiskMeasure))
@pytest.mark.parametrize("name", ["hellinger", "tv"])
def test_robust_layers_are_invariant_to_error_units(name: str, risk: RiskMeasure) -> None:
    """Portfolios do not depend on the units of returns (the layers rescale internally)."""
    errors, y_hat, gamma, delta = (x.detach() for x in random_inputs(80, delta=0.25))
    layer = build_layer(name, N, T, risk)
    with torch.no_grad():
        z = layer(errors, y_hat, gamma, delta)
        power = 2 if risk is RiskMeasure.VARIANCE else 1
        z_percent = layer(100 * errors, 100**power * y_hat, gamma, delta)
    assert (z - z_percent).abs().max() < 1e-5  # the solver's accuracy (no-gradient path)


def test_hellinger_failed_refinement_falls_back_without_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sample whose point leaves the smooth domain, or whose KKT matrix is singular, is flagged
    invalid without an exception, and no inf/nan reaches the gradients."""
    inputs = random_inputs(90, delta=0.25)
    layer = build_layer("hellinger", N, T)
    params = layer.parameters_from(*inputs)
    solution = layer.solve(params)
    solution["lam"][1] = -1e148  # a diverged iterate, as seen in a real run
    z, valid = layer.implicit_solution(params, solution)
    assert valid.tolist() == [True, False, True]
    z.sum().backward()
    assert all(torch.isfinite(x.grad).all() for x in inputs if x.grad is not None)

    solution = layer.solve(params)  # before the patch: only the backward step is affected
    monkeypatch.setattr(
        HellingerProblem, "hessian", lambda self, x: 0.0 * x[:, :, None] * x[:, None]
    )
    _, valid = layer.implicit_solution(params, solution)
    assert not bool(valid.any())
