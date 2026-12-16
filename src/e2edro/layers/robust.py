"""Distributionally robust layers (paper, eq. 4-5 and Appendix 4).

With r = E z - c the centered portfolio errors and R the deviation function,

    hellinger  min  xi + (delta - 1) lam + (1/T) sum_j beta_j - gamma * mu
               s.t. xi + lam >= R(r_j) + tau_j,  beta_j tau_j >= lam^2,  beta, tau, lam >= 0
    tv         min  xi + delta lam + (1/T) sum_j beta_j - gamma * mu
               s.t. beta_j >= -lam,  beta_j >= R(r_j) - xi,  lam >= R(r_j) - xi,  lam >= 0

with mu = y_hat' z and z in the simplex.

Hellinger layer with the variance (the paper's DR system): eliminating beta and tau gives the
smooth convex problem in x = (z, c, xi, lam), n + 3 variables,

    g(x) = xi + (delta - 1) lam + (1/T) sum_j lam^2 / (lam + xi - r_j^2) - gamma * y_hat' z,

defined where lam + xi > r_j^2 for all j. Both passes work on it (module hellinger_solver):
the forward pass solves it for the whole batch with a barrier method and an active-set
refinement (Clarabel only for samples where that fails), and the backward pass takes one
differentiable Newton step at the optimum, x_hat = x* - J^{-1} F(x*), whose value is x* and whose
Jacobian, with J held fixed, is the implicit-function-theorem derivative -J^{-1} dF/dtheta. If
lam* is (close to) zero, g is not smooth at x* and the sample uses the generic backward pass.

Exact backward pass for the TV layer with the variance: the layer is the saddle point of
min_{z, c} max_{p in P} sum_j p_j r_j^2 - gamma * y_hat' z over the TV ball P. With u_j = r_j^2 - xi,
each scenario is in one of four states: nominal weight (|u_j| < lam, p_j = 1/T), removed
(u_j < -lam, p_j = 0), at the cap (u_j = lam, p_j > 1/T) or at the floor (u_j = -lam,
0 <= p_j <= 1/T). For given states and active weights, the optimality conditions in
w = (z, c, xi, lam, nu, p) form a square nonlinear system F(w) = 0 (kkt_residual). Ties are
typical at the optimum (the minimax equalizes several scenarios at the cap and at the floor), and
the interior-point solver resolves them only loosely, so a dual active-set loop of Newton steps
identifies the states exactly; one differentiable Newton step then gives the
implicit-function-theorem derivative.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import torch

from e2edro import profiling
from e2edro.enums import RiskMeasure
from e2edro.layers.core import (
    OptimizationLayer,
    Params,
    ProblemSpec,
    Solution,
    active_weights,
    as_batch,
    hellinger_max,
    register_layer,
    required,
)
from e2edro.layers.hellinger_solver import (
    LAMBDA_TOL,
    HellingerProblem,
    barrier_solve,
    newton_step,
    refine_active_set,
)
from e2edro.models.risk import deviation


def error_scale(errors: torch.Tensor) -> torch.Tensor:
    """Per-sample factor 1 / RMS of the errors (detached; 1 for all-zero errors), shape (B,)."""
    rms = errors.detach().pow(2).mean(dim=(1, 2)).sqrt()
    return torch.where(rms > 0, 1.0 / rms.clamp_min(1e-300), torch.ones_like(rms))


class RobustLayer(OptimizationLayer):
    """Shared parameters and variables of the phi-divergence robust layers."""

    is_robust = True

    def _common(
        self,
    ) -> tuple[dict[str, cp.Variable], dict[str, cp.Parameter], cp.Expression, list[cp.Constraint]]:
        """Variables, parameters, deviations R(r_j) and constraints shared by the robust layers."""
        n, T = self.n_assets, self.n_obs
        v = {
            "z": cp.Variable(n, name="z"),
            "c": cp.Variable(name="c"),
            "mu": cp.Variable(name="mu"),
            "lam": cp.Variable(nonneg=True, name="lam"),
            "xi": cp.Variable(name="xi"),
            "beta": cp.Variable(T, name="beta"),
        }
        p = {
            "errors": cp.Parameter((T, n), name="errors"),
            "y_hat": cp.Parameter(n, name="y_hat"),
            "gamma": cp.Parameter(nonneg=True, name="gamma"),
            "delta": cp.Parameter(nonneg=True, name="delta"),
        }
        dev = deviation(p["errors"] @ v["z"] - v["c"], self.risk)
        self.dual_constraints["z_dual"] = nonneg = v["z"] >= 0
        constraints = [nonneg, cp.sum(v["z"]) == 1, v["mu"] == p["y_hat"] @ v["z"]]
        return v, p, dev, constraints

    def parameters_from(
        self,
        errors: torch.Tensor | None,
        y_hat: torch.Tensor,
        gamma: torch.Tensor | None,
        delta: torch.Tensor | None,
    ) -> Params:
        batch = y_hat.shape[0]
        errors = required(errors, "errors", self.name)
        # Solve in per-sample units where the errors have unit RMS: at weekly-return scale the
        # objective is ~1e-4 and Clarabel misses its tolerances on most problems (60-70% end
        # "inaccurate"); rescaled, ~1% do, the weights are 10-30x more accurate and solves ~15%
        # faster. Scaling E by s and y_hat by s^k (k = 2 for the variance, 1 for MAD) multiplies the
        # objective by s^k and leaves z unchanged; s is detached, which is exact because z does
        # not depend on it.
        scale = error_scale(errors)
        power = 2 if self.risk is RiskMeasure.VARIANCE else 1
        return [
            errors * scale[:, None, None],
            y_hat * scale[:, None] ** power,
            as_batch(required(gamma, "gamma", self.name), batch),
            as_batch(required(delta, "delta", self.name), batch),
        ]


@register_layer
class HellingerLayer(RobustLayer):
    """Robust layer with a Hellinger-distance ambiguity set (the paper's DR layer)."""

    name = "hellinger"
    solution_variables = ("z", "c", "xi", "lam")
    solution_duals = ("z_dual",)

    @classmethod
    def delta_max(cls, n_obs: int) -> float:
        return hellinger_max(n_obs)

    @property
    def has_implicit(self) -> bool:
        return self.risk is RiskMeasure.VARIANCE

    def build_problem(self) -> ProblemSpec:
        v, p, dev, constraints = self._common()
        T = self.n_obs
        tau = cp.Variable(T, nonneg=True, name="tau")
        lam, xi, beta = v["lam"], v["xi"], v["beta"]
        constraints += [
            beta >= 0,
            xi + lam >= dev + tau,
            # beta_j * tau_j >= lam^2 as a rotated second-order cone, one column per scenario
            cp.SOC(beta + tau, cp.vstack([2 * lam * np.ones(T), beta - tau]), axis=0),
        ]
        objective = xi + (p["delta"] - 1) * lam + cp.sum(beta) / T - p["gamma"] * v["mu"]
        params = [p["errors"], p["y_hat"], p["gamma"], p["delta"]]
        return cp.Problem(cp.Minimize(objective), constraints), params, [v["z"], v["c"], xi, lam]

    def solve(self, params: Params) -> Solution:
        """Forward solve of a batch.

        With the variance and SolverConfig.forward = "native" (the default): the batched barrier
        method on the reduced problem in (z, c, xi, lam), then the active-set refinement, which
        makes the weights that should be zero exactly zero (see hellinger_solver); both run in
        float64. Samples where either phase does not converge are solved by Clarabel instead.
        Profile counters: layer.native_samples, layer.native_fallbacks, layer.native_iterations.
        Otherwise: Clarabel via CVXPY.
        """
        if self.risk is not RiskMeasure.VARIANCE or self.solver.forward != "native":
            return super().solve(params)
        problem = HellingerProblem(*(p.detach().to(torch.float64) for p in params))
        with profiling.stage("layer.barrier"):
            barrier = barrier_solve(problem)
        with profiling.stage("layer.refine"):
            active = barrier.x[:, : self.n_assets] > barrier.z_dual
            refined = refine_active_set(problem, barrier.x, active)
        z, c, xi, lam = problem.split(refined.x)
        solution = {"z": z, "c": c, "xi": xi, "lam": lam, "z_dual": refined.multiplier.clamp(0)}

        good = barrier.converged & refined.converged
        profiling.count("layer.native_samples", len(good))
        profiling.count("layer.native_iterations", int(barrier.iterations.sum()))
        if not bool(good.all()):
            bad = (~good).nonzero().squeeze(1)
            profiling.count("layer.native_fallbacks", len(bad))
            backup = super().solve([p[bad] for p in params])
            solution = {
                k: v.index_copy(0, bad, backup[k].to(torch.float64)) for k, v in solution.items()
            }
        dtype = params[0].dtype
        return {k: v.to(dtype) for k, v in solution.items()}

    def implicit_solution(
        self, params: Params, solution: Solution, max_refine: int = 20
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact backward pass: one differentiable Newton step at the refined optimum.

        1. Refine the solution's active set (no autograd). After the native forward this is a
           single confirming iteration; after Clarabel it removes the interior-point residue.
        2. For the samples whose refinement converged, one Newton step on the optimality
           conditions of the active set, with the gradient carrying autograd history and the
           Hessian held fixed. At the optimum the right-hand side gradient_F + nu a vanishes,
           so the step is zero and its value is the optimum; its Jacobian is -J^{-1} dF/dtheta,
           the implicit-function-theorem derivative. The other samples never enter the
           autograd graph, so they cannot put inf or nan into the gradients.
        3. KKT check: active weights >= 0 and multipliers of inactive weights >= 0 (kkt_tol).
        """
        problem = HellingerProblem(*params)
        n = self.n_assets
        x = torch.cat(
            [solution[k].reshape(len(solution["z"]), -1) for k in ("z", "c", "xi", "lam")], dim=1
        )
        with torch.no_grad():
            active = active_weights(solution, self.solver.active_tol)
            refined = refine_active_set(problem.detach(), x, active, max_refine)

        z = solution["z"].clone()
        valid = torch.zeros_like(refined.converged)
        idx = refined.converged.nonzero().squeeze(1)
        if len(idx) == 0:
            return z, valid
        sub = problem.subset(idx)
        x_sub, active_sub = refined.x[idx], refined.active[idx]
        hessian = sub.detach().hessian(x_sub)
        dx, _, solvable = newton_step(n, x_sub, sub.gradient(x_sub), hessian, active_sub)
        z_sub = x_sub[:, :n] + dx[:, :n]

        with torch.no_grad():
            tol = self.solver.kkt_tol
            primal_ok = torch.where(active_sub, z_sub >= -tol, True).all(dim=1)
            dual_ok = torch.where(active_sub, True, refined.multiplier[idx] >= -tol).all(dim=1)
            valid[idx] = solvable & torch.isfinite(z_sub).all(dim=1) & primal_ok & dual_ok
        return z.index_put((idx,), z_sub), valid


@register_layer
class TVLayer(RobustLayer):
    """Robust layer with a total-variation (variational) distance ambiguity set."""

    name = "tv"
    solution_variables = ("z", "c", "xi", "lam")
    solution_duals = ("z_dual", "mid_dual", "cap_dual")

    @classmethod
    def delta_max(cls, n_obs: int) -> float:
        return 2.0 * (1.0 - 1.0 / n_obs)

    @property
    def has_implicit(self) -> bool:
        return self.risk is RiskMeasure.VARIANCE

    def build_problem(self) -> ProblemSpec:
        v, p, dev, constraints = self._common()
        lam, xi, beta = v["lam"], v["xi"], v["beta"]
        # The duals of the last two constraints add up to the worst-case probabilities p.
        self.dual_constraints["mid_dual"] = mid = beta >= dev - xi
        self.dual_constraints["cap_dual"] = cap = lam >= dev - xi
        constraints += [beta >= -lam, mid, cap]
        objective = xi + p["delta"] * lam + cp.sum(beta) / self.n_obs - p["gamma"] * v["mu"]
        params = [p["errors"], p["y_hat"], p["gamma"], p["delta"]]
        return cp.Problem(cp.Minimize(objective), constraints), params, [v["z"], v["c"], xi, lam]

    def kkt_residual(
        self,
        w: torch.Tensor,
        errors: torch.Tensor,
        y_hat: torch.Tensor,
        gamma: torch.Tensor,
        delta: torch.Tensor,
        active: torch.Tensor,
        states: torch.Tensor,
    ) -> torch.Tensor:
        """Saddle-point optimality conditions F(w) on given active sets (batched).

        Args:
            w: (z, c, xi, lam, nu, p), shape (B, n + 4 + T); nu is the budget multiplier and p
                the worst-case probabilities.
            errors, y_hat, gamma, delta: Parameters, shapes (B, T, n), (B, n), (B,), (B,).
            active: Active weights as 0/1, shape (B, n).
            states: One-hot scenario states, shape (B, 4, T): MID, LOW, CAP, FLOOR.

        Returns:
            F(w), shape (B, n + 4 + T).
        """
        T = self.n_obs
        z, c, xi, lam, nu, p = self._split(w)
        mid, low, cap, floor = states.unbind(1)
        r = (errors @ z.unsqueeze(-1)).squeeze(-1) - c
        u = r**2 - xi
        grad_z = 2 * torch.einsum("btn,bt->bn", errors, p * r) - gamma[:, None] * y_hat + nu
        return torch.cat(
            [
                active * grad_z + (1 - active) * z,
                -2 * (p * r).sum(1, keepdim=True),
                z.sum(1, keepdim=True) - 1,
                p.sum(1, keepdim=True) - 1,
                ((cap - low - floor) * (p - 1 / T)).sum(1, keepdim=True) - delta[:, None],
                mid * (p - 1 / T) + low * p + cap * (u - lam) + floor * (u + lam),
            ],
            dim=1,
        )

    def kkt_jacobian(
        self, w: torch.Tensor, errors: torch.Tensor, active: torch.Tensor, states: torch.Tensor
    ) -> torch.Tensor:
        """Jacobian dF/dw of kkt_residual (batched, analytic), shape (B, m, m)."""
        n = self.n_assets
        z, c, xi, lam, nu, p = self._split(w)
        mid, low, cap, floor = states.unbind(1)
        batch, m = w.shape
        r = (errors @ z.unsqueeze(-1)).squeeze(-1) - c
        tied = cap + floor
        ep = torch.einsum("btn,bt->bn", errors, p)
        C, XI, LAM, NU, P = n, n + 1, n + 2, n + 3, slice(n + 4, m)
        jac = torch.zeros(batch, m, m, dtype=w.dtype)
        hess = 2 * torch.einsum("bti,bt,btj->bij", errors, p, errors)
        jac[:, :n, :n] = active[:, :, None] * hess + torch.diag_embed(1 - active)
        jac[:, :n, C] = -2 * active * ep
        jac[:, :n, NU] = active
        jac[:, :n, P] = 2 * active[:, :, None] * (errors * r[:, :, None]).transpose(1, 2)
        jac[:, n, :n] = -2 * ep
        jac[:, n, C] = 2 * p.sum(1)
        jac[:, n, P] = -2 * r
        jac[:, n + 1, :n] = 1
        jac[:, n + 2, P] = 1
        jac[:, n + 3, P] = cap - low - floor
        jac[:, P, :n] = 2 * (tied * r)[:, :, None] * errors
        jac[:, P, C] = -2 * r * tied
        jac[:, P, XI] = -tied
        jac[:, P, LAM] = floor - cap
        jac[:, P, P] = torch.diag_embed(mid + low)
        return jac

    def _split(self, w: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The blocks (z, c, xi, lam, nu, p) of w; scalars as (B, 1) columns."""
        n = self.n_assets
        return (
            w[:, :n], w[:, n : n + 1], w[:, n + 1 : n + 2], w[:, n + 2 : n + 3],
            w[:, n + 3 : n + 4], w[:, n + 4 :],
        )  # fmt: skip

    def implicit_solution(
        self, params: Params, solution: Solution, max_iter: int = 60
    ) -> tuple[torch.Tensor, torch.Tensor]:
        errors, y_hat, gamma, delta = params
        n, T = self.n_assets, self.n_obs
        tol = self.solver.kkt_tol
        detached = (errors.detach(), y_hat.detach(), gamma.detach(), delta.detach())
        E = detached[0]

        # Starting point and sets from the solver: weights from the dual of z >= 0, scenario
        # states from the worst-case probabilities rho = T p (1 = nominal weight). The solver
        # identifies ties only loosely (it is accurate to ~1e-3 in rho on near-ties); the
        # active-set loop below corrects the sets.
        active = active_weights(solution, self.solver.active_tol)
        rho = T * (solution["mid_dual"] + solution["cap_dual"])
        state = torch.full_like(rho, MID, dtype=torch.long)
        state[rho >= 1.01] = CAP
        state[rho <= 0.01] = LOW
        state[(rho > 0.01) & (rho < 0.99)] = FLOOR
        with torch.no_grad():
            z = torch.where(active, solution["z"], 0.0)
            c, xi, lam = solution["c"], solution["xi"], solution["lam"]
            r = (E @ z.unsqueeze(-1)).squeeze(-1) - c
            grad_z = (
                2 * torch.einsum("btn,bt->bn", E, rho / T * r) - detached[2][:, None] * detached[1]
            )
            nu = -(grad_z * active).sum(1, keepdim=True) / active.sum(1, keepdim=True)
            w = torch.cat([z, c, xi, lam, nu, rho / T], dim=1)
            # The cap and the floor must each hold a scenario, else (xi, lam) are not determined
            # and J is singular. The floor is empty when delta * T / 2 is an integer (all removed
            # mass comes from whole scenarios); the lowest nominal scenario then joins it at
            # p = 1/T, which gives the right-derivative in delta (exact in all other parameters).
            u = r**2 - xi
            mid = state == MID
            for k, pick in ((FLOOR, torch.where(mid, u, torch.inf).argmin(1)),
                            (CAP, torch.where(mid, u, -torch.inf).argmax(1))):  # fmt: skip
                empty = ~(state == k).any(dim=1) & mid.any(dim=1)
                state[empty, pick[empty]] = k

        # 1. Dual active-set loop (no autograd). Each iteration takes a Newton step on the
        #    current sets; if the step's point violates a sign condition, the most violated
        #    membership changes and the point stays (several wrong memberships distort all
        #    multipliers, so changing one at a time is what converges); otherwise the step is
        #    accepted. The cap and floor sets are kept non-empty (else the system is singular).
        with torch.no_grad():
            for _ in range(max_iter):
                sets = (active.to(w.dtype), self._one_hot(state))
                step, solvable = self._newton(
                    self.kkt_jacobian(w, E, *sets), self.kkt_residual(w, *detached, *sets)
                )
                candidate = w - step
                amount, target = self._violations(candidate, detached, active, state)
                worst, index = amount.max(dim=1)
                change = solvable & (worst > tol)
                for b in change.nonzero().squeeze(1).tolist():
                    self._apply_change(b, int(index[b]), candidate, detached, active, state, target)
                w = torch.where((solvable & ~change)[:, None], candidate, w)
                done = ~change & (step.abs().amax(dim=1) < 1e-13)
                if bool((done | ~solvable).all()):
                    break

        # Validity: lam > 0, every sign condition holds at the point, J nonsingular.
        with torch.no_grad():
            amount, _ = self._violations(w, detached, active, state)
            sets = (active.to(w.dtype), self._one_hot(state))
            _, solvable = self._newton(self.kkt_jacobian(w, E, *sets), torch.zeros_like(w))
            valid = (
                solvable
                & torch.isfinite(w).all(dim=1)
                & (w[:, n + 2] > LAMBDA_TOL)
                & (amount.amax(dim=1) <= tol)
            )

        # 2. One differentiable Newton step at the refined point (value w, Jacobian -J^-1 dF/dθ),
        #    built only for valid samples so that a failed one cannot put inf or nan into the
        #    autograd graph.
        z = solution["z"].clone()
        idx = valid.nonzero().squeeze(1)
        if len(idx) == 0:
            return z, valid
        e_sub, y_sub, g_sub, d_sub = (p[idx] for p in params)
        sets = (active[idx].to(w.dtype), self._one_hot(state[idx]))
        step, solvable = self._newton(
            self.kkt_jacobian(w[idx], E[idx], *sets),
            self.kkt_residual(w[idx], e_sub, y_sub, g_sub, d_sub, *sets),
        )
        z_sub = w[idx, :n] - step[:, :n]
        with torch.no_grad():
            valid[idx] = solvable & torch.isfinite(z_sub).all(dim=1)
        return z.index_put((idx,), z_sub), valid

    @staticmethod
    def _one_hot(state: torch.Tensor) -> torch.Tensor:
        """One-hot scenario states, shape (B, 4, T), from integer states (B, T)."""
        return torch.nn.functional.one_hot(state, 4).to(torch.float64).transpose(1, 2)

    @staticmethod
    def _newton(jac: torch.Tensor, res: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Newton steps J^-1 F (batched); singular systems get a zero step and are flagged."""
        lu, pivots, info = torch.linalg.lu_factor_ex(jac.detach())
        solvable = info == 0
        if not bool(solvable.all()):
            eye = torch.eye(jac.shape[-1], dtype=jac.dtype).expand_as(jac)
            lu, pivots, _ = torch.linalg.lu_factor_ex(
                torch.where(solvable[:, None, None], jac, eye)
            )
            res = torch.where(solvable[:, None], res, 0.0)
        step = torch.linalg.lu_solve(lu, pivots, res.unsqueeze(-1)).squeeze(-1)
        return step, solvable & torch.isfinite(step).all(dim=1)

    def _violations(
        self,
        w: torch.Tensor,
        detached: tuple[torch.Tensor, ...],
        active: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Violated sign conditions at w: amounts (B, n + T), > 0 if violated, and the target
        scenario states. Weights: active ones must be >= 0, the multipliers of inactive ones
        >= 0 (relative to lam). Scenarios: |u| <= lam (MID), u <= -lam (LOW), rho >= 1 (CAP),
        0 <= rho <= 1 (FLOOR), with u relative to lam."""
        errors, y_hat, gamma, _ = detached
        z, c, xi, lam, nu, p = self._split(w)
        r = (errors @ z.unsqueeze(-1)).squeeze(-1) - c
        u = (r**2 - xi) / lam
        rho = self.n_obs * p
        multiplier = 2 * torch.einsum("btn,bt->bn", errors, p * r) - gamma[:, None] * y_hat + nu
        weights = torch.where(active, -z, -multiplier / lam)
        mid, low, cap, floor = (state == k for k in (MID, LOW, CAP, FLOOR))
        scenarios = torch.zeros_like(u)
        scenarios = torch.where(mid, torch.maximum(u - 1, -1 - u), scenarios)
        scenarios = torch.where(low, u + 1, scenarios)
        scenarios = torch.where(cap, 1 - rho, scenarios)
        scenarios = torch.where(floor, torch.maximum(rho - 1, -rho), scenarios)
        target = state.clone()
        target[mid & (u > 1)] = CAP
        target[mid & (u < -1)] = FLOOR
        target[low] = FLOOR
        target[cap] = MID
        target[floor & (rho > 1)] = MID
        target[floor & (rho <= 1)] = LOW
        return torch.cat([weights, scenarios], dim=1), target

    def _apply_change(
        self,
        b: int,
        index: int,
        w: torch.Tensor,
        detached: tuple[torch.Tensor, ...],
        active: torch.Tensor,
        state: torch.Tensor,
        target: torch.Tensor,
    ) -> None:
        """Change one membership of sample b in place, keeping the cap and floor sets non-empty."""
        n = self.n_assets
        if index < n:
            active[b, index] = ~active[b, index]
            return
        j = index - n
        old, new = int(state[b, j]), int(target[b, j])
        state[b, j] = new
        if old in (CAP, FLOOR) and not bool((state[b] == old).any()):
            z, c, xi = w[b, :n], w[b, n], w[b, n + 1]
            u = (detached[0][b] @ z - c) ** 2 - xi
            if old == CAP:
                pool = state[b] == MID  # the next highest scenario joins the cap
                pick = torch.where(pool, u, -torch.inf).argmax()
            elif new == LOW:
                pool = state[b] == MID  # the lowest remaining scenario reaches the floor
                pick = torch.where(pool, u, torch.inf).argmin()
            else:
                pool = state[b] == LOW  # the highest removed scenario comes back to the floor
                pick = torch.where(pool, u, -torch.inf).argmax()
            if bool(pool.any()):
                state[b, pick] = old


# Scenario states of the TV layer's worst case: nominal weight (|u| <= lam), removed (u < -lam),
# at the cap (u = lam, extra weight), and at the floor (u = -lam, partly removed).
MID, LOW, CAP, FLOOR = range(4)
