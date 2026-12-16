"""Native Hellinger solver: derivatives, barrier method, active-set polish, fallbacks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from e2edro import profiling
from e2edro.layers import SolverConfig, build_layer
from e2edro.layers import hellinger_solver as hs
from e2edro.layers.core import active_weights
from e2edro.layers.robust import HellingerLayer


def scaled_inputs(
    seed: int, batch: int = 6, T: int = 30, n: int = 5, delta: float | torch.Tensor = 0.3
) -> list:
    """Problem parameters as the layer passes them to its solvers (errors with unit RMS)."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 0.02, (batch, T, 1))
    errors = torch.tensor(common + rng.normal(0, 0.02, (batch, T, n)))
    y_hat = torch.tensor(rng.normal(0.002, 0.004, (batch, n)))
    layer = build_layer("hellinger", n, T)
    gamma = torch.tensor(0.05, dtype=torch.float64)
    return layer.parameters_from(errors, y_hat, gamma, torch.as_tensor(delta, dtype=torch.float64))


def exact_reference(params: list) -> torch.Tensor:
    """Clarabel's solution refined to the exact optimum of its active set: (B, n + 3)."""
    n = params[1].shape[1]
    layer = HellingerLayer(n, params[0].shape[1], solver=SolverConfig(forward="cvxpy"))
    solution = layer.solve(params)
    x = torch.cat([solution[k].reshape(len(solution["z"]), -1) for k in ("z", "c", "xi", "lam")], 1)
    refined = hs.refine_active_set(hs.HellingerProblem(*params), x, active_weights(solution, 1e-8))
    assert bool(refined.converged.all())
    return refined.x


def native_optimum(params: list) -> hs.RefineResult:
    problem = hs.HellingerProblem(*params)
    barrier = hs.barrier_solve(problem)
    n = problem.n
    return hs.refine_active_set(problem, barrier.x, barrier.x[:, :n] > barrier.z_dual)


# ---------------------------------------------------------------------------- derivatives
def test_derivatives_match_autodiff() -> None:
    params = scaled_inputs(1)
    problem = hs.HellingerProblem(*params)
    g = torch.Generator().manual_seed(1)
    z = torch.rand(6, 5, generator=g, dtype=torch.float64)
    x = hs.initial_point(problem)
    x[:, :5] = z / z.sum(dim=1, keepdim=True)
    x[:, 7] = 0.4  # lam
    r, _ = problem.slack(x)
    x[:, 6] = (r**2).amax(dim=1) - 0.4 + 0.3  # xi: every slack >= 0.3
    assert bool(problem.in_domain(x).all())

    def value(xi: torch.Tensor, i: int) -> torch.Tensor:
        return problem.subset(torch.tensor([i])).value(xi[None])[0]

    gradient = torch.stack([torch.func.grad(value)(x[i], i) for i in range(6)])
    hessian = torch.stack([torch.func.hessian(value)(x[i], i) for i in range(6)])
    got_gradient, got_hessian = problem.derivatives(x)
    assert torch.allclose(got_gradient, gradient, rtol=1e-12, atol=1e-12)
    assert torch.allclose(got_hessian, hessian, rtol=1e-10, atol=1e-10)


# ------------------------------------------------------------------- barrier + polish
@pytest.mark.parametrize(
    ("seed", "T", "n", "delta"),
    [(2, 30, 5, 0.3), (3, 30, 5, 1.0), (4, 104, 20, 0.3), (5, 30, 5, 1e-3)],
)
def test_barrier_and_polish_reach_the_exact_optimum(
    seed: int, T: int, n: int, delta: float
) -> None:
    params = scaled_inputs(seed, T=T, n=n, delta=delta)
    problem = hs.HellingerProblem(*params)
    barrier = hs.barrier_solve(problem)
    assert bool(barrier.converged.all())
    assert bool((barrier.x[:, :n] > 0).all()) and bool(problem.in_domain(barrier.x).all())
    refined = hs.refine_active_set(problem, barrier.x, barrier.x[:, :n] > barrier.z_dual)
    assert bool(refined.converged.all())
    reference = exact_reference(params)
    assert (refined.x - reference).abs().max() < 1e-10 * (1 + reference.abs().max())
    assert bool((refined.multiplier >= -1e-10).all())  # KKT: inactive multipliers >= 0
    assert torch.allclose(problem.value(refined.x), problem.value(reference), rtol=1e-13)


def test_refinement_repairs_a_wrong_active_set() -> None:
    params = scaled_inputs(8)
    optimum = native_optimum(params)
    problem = hs.HellingerProblem(*params)
    assert bool((~optimum.active).any(dim=1).all())  # every sample has a zero weight
    all_weights = torch.ones_like(optimum.active)  # zero weights must leave the set
    one_missing = optimum.active.clone()  # a positive weight must join the set
    one_missing[torch.arange(len(one_missing)), one_missing.int().argmax(dim=1)] = False
    for wrong in (all_weights, one_missing):
        refined = hs.refine_active_set(problem, optimum.x, wrong)
        assert bool(refined.converged.all())
        assert torch.equal(refined.active, optimum.active)
        assert (refined.x - optimum.x).abs().max() < 1e-12


def test_truncated_refinement_does_not_report_convergence() -> None:
    params = scaled_inputs(9)
    optimum = native_optimum(params)
    wrong = optimum.active.clone()
    wrong[torch.arange(len(wrong)), wrong.int().argmax(dim=1)] = False
    refined = hs.refine_active_set(hs.HellingerProblem(*params), optimum.x, wrong, max_iter=1)
    assert not bool(refined.converged.any())


def test_non_finite_sample_is_isolated() -> None:
    params = scaled_inputs(10)
    params[0] = params[0].clone()
    params[0][2, 0, 0] = float("nan")
    barrier = hs.barrier_solve(hs.HellingerProblem(*params))
    assert barrier.converged.tolist() == [True, True, False, True, True, True]


# ------------------------------------------------------------------------- layer level
def test_native_and_cvxpy_forward_agree_with_gradients() -> None:
    rng = np.random.default_rng(5)
    errors = torch.tensor(rng.normal(0, 0.02, (4, 30, 5)), requires_grad=True)
    y_hat = torch.tensor(rng.normal(0.002, 0.004, (4, 5)), requires_grad=True)
    gamma = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
    delta = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    weights = torch.tensor(rng.normal(size=(4, 5)))
    results = []
    for forward in ("native", "cvxpy"):
        layer = build_layer("hellinger", 5, 30, solver=SolverConfig(forward=forward))
        inputs = (errors, y_hat, gamma, delta)
        for v in inputs:
            v.grad = None
        z = layer(*inputs)
        (weights * z).sum().backward()
        results.append((z.detach(), [v.grad.clone() for v in inputs]))
    (z_native, g_native), (z_cvxpy, g_cvxpy) = results
    assert (z_native - z_cvxpy).abs().max() < 1e-12  # both are refined to the exact optimum
    for a, b in zip(g_native, g_cvxpy, strict=True):
        assert torch.allclose(a, b, rtol=1e-8, atol=1e-10)


def test_failed_native_samples_fall_back_to_clarabel(monkeypatch: pytest.MonkeyPatch) -> None:
    params = scaled_inputs(6)
    original = hs.barrier_solve

    def some_fail(problem: hs.HellingerProblem) -> hs.BarrierResult:
        result = original(problem)
        result.converged[[1, 4]] = False
        return result

    monkeypatch.setattr("e2edro.layers.robust.barrier_solve", some_fail)
    with profiling.capture() as timer:
        solution = build_layer("hellinger", 5, 30).solve(params)
    assert timer.counters["layer.native_fallbacks"] == 2
    assert timer.counters["layer.native_samples"] == 6 and timer.counters["layer.solves"] == 2
    clarabel = build_layer("hellinger", 5, 30, solver=SolverConfig(forward="cvxpy")).solve(params)
    native = native_optimum(params)
    # Separate layers can take slightly different Clarabel paths: compare at its accuracy.
    for key in ("z", "c", "xi", "lam", "z_dual"):
        assert torch.allclose(solution[key][[1, 4]], clarabel[key][[1, 4]], rtol=0, atol=1e-6)
    kept = [0, 2, 3, 5]
    stacked = torch.cat([solution[k][kept].reshape(4, -1) for k in ("z", "c", "xi", "lam")], 1)
    assert torch.equal(stacked, native.x[kept])


def test_slack_radius_samples_go_to_clarabel_in_a_mixed_batch() -> None:
    """delta near its maximum gives lam* = 0, which the native method hands to Clarabel; the
    other samples of the batch stay native."""
    large = 0.98 * HellingerLayer.delta_max(30)
    delta = torch.tensor([0.3, large, 0.3, large])
    params = scaled_inputs(7, batch=4, delta=delta)
    with profiling.capture() as timer:
        solution = build_layer("hellinger", 5, 30).solve(params)
    assert timer.counters["layer.native_fallbacks"] == 2
    clarabel = build_layer("hellinger", 5, 30, solver=SolverConfig(forward="cvxpy")).solve(params)
    assert torch.allclose(solution["z"][[1, 3]], clarabel["z"][[1, 3]], rtol=0, atol=1e-6)
    assert (solution["z"][[0, 2]] - clarabel["z"][[0, 2]]).abs().max() < 1e-5


def test_float32_inputs_are_solved_in_float64() -> None:
    params = scaled_inputs(11)
    solution = build_layer("hellinger", 5, 30).solve([p.float() for p in params])
    reference = native_optimum(params)
    assert solution["z"].dtype == torch.float32
    assert (solution["z"].double() - reference.x[:, :5]).abs().max() < 1e-6


def test_nominal_forward_option() -> None:
    rng = np.random.default_rng(12)
    errors = torch.tensor(rng.normal(0, 0.02, (4, 30, 5)))
    y_hat = torch.tensor(rng.normal(0.002, 0.004, (4, 5)))
    gamma = torch.tensor(0.05, dtype=torch.float64)
    with profiling.capture() as timer:
        z = build_layer("nominal", 5, 30, solver=SolverConfig(forward="cvxpy"))(
            errors, y_hat, gamma
        )
    assert timer.counters["layer.solve/layer.solves"] == 4  # Clarabel, not the active-set method
    assert (z - build_layer("nominal", 5, 30)(errors, y_hat, gamma)).abs().max() < 1e-5
