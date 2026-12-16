"""The base and nominal layers (paper, systems (iii) and (iv), eq. 2).

    base     max  y_hat' z                                    s.t. z in the simplex
    nominal  min  (1/T) sum_j R(eps_j' z - c) - gamma * mu,   mu = y_hat' z,  z in the simplex

For the variance (R(x) = x^2) the nominal objective equals z' Sigma z - gamma * y_hat' z, with
Sigma the covariance of the errors around their mean (1/T normalization; paper, Corollary A.1).
The layer is then parametrized by the n x n Cholesky factor of Sigma instead of the T x n errors,
which makes the solver's problem about five times smaller, and it has an exact implicit backward
pass: on the active set A = {i : z_i > 0} the optimality conditions are the linear system

    [2 Sigma_AA  1] [z_A]   [gamma * y_hat_A]
    [1'          0] [nu ] = [1              ],

re-solved in torch so that autograd yields the implicit-function-theorem gradients. The same
system drives the forward pass: a batched primal-dual active-set method finds the exact optimum
without calling a conic solver (the CVXPY problem remains as a fallback and as the definition
used by the generic backend).
"""

from __future__ import annotations

import cvxpy as cp
import torch

from e2edro.enums import RiskMeasure
from e2edro.layers.core import (
    OptimizationLayer,
    Params,
    ProblemSpec,
    Solution,
    active_weights,
    as_batch,
    register_layer,
    required,
)
from e2edro.models.risk import deviation


@register_layer
class BaseLayer(OptimizationLayer):
    """max y_hat' z over the long-only simplex (no risk term; generic backward pass)."""

    name = "base"
    uses_risk = False

    def build_problem(self) -> ProblemSpec:
        z = cp.Variable(self.n_assets, nonneg=True, name="z")
        y_hat = cp.Parameter(self.n_assets, name="y_hat")
        problem = cp.Problem(cp.Minimize(-y_hat @ z), [cp.sum(z) == 1])
        return problem, [y_hat], [z]

    def parameters_from(
        self,
        errors: torch.Tensor | None,
        y_hat: torch.Tensor,
        gamma: torch.Tensor | None,
        delta: torch.Tensor | None,
    ) -> Params:
        return [y_hat]


def covariance_factor(errors: torch.Tensor, jitter: float = 1e-12) -> torch.Tensor:
    """Upper Cholesky factor U with U'U = Sigma + jitter * mean(diag Sigma) * I.

    Args:
        errors: Prediction errors, shape (B, T, n).
        jitter: Relative ridge that keeps the factorization defined for singular Sigma.

    Returns:
        Tensor of shape (B, n, n).
    """
    centered = errors - errors.mean(dim=1, keepdim=True)
    sigma = centered.transpose(1, 2) @ centered / errors.shape[1]
    scale = sigma.diagonal(dim1=1, dim2=2).mean(dim=1)
    eye = torch.eye(sigma.shape[-1], dtype=sigma.dtype)
    sigma = sigma + (jitter * scale)[:, None, None] * eye
    factor: torch.Tensor = torch.linalg.cholesky(sigma).transpose(1, 2)
    return factor


@register_layer
class NominalLayer(OptimizationLayer):
    """Nominal layer: deviation risk of the errors under uniform weights minus gamma * return."""

    name = "nominal"
    solution_duals = ("z_dual",)

    @property
    def has_implicit(self) -> bool:
        return self.risk is RiskMeasure.VARIANCE

    def build_problem(self) -> ProblemSpec:
        n = self.n_assets
        z = cp.Variable(n, name="z")
        mu = cp.Variable(name="mu")
        y_hat = cp.Parameter(n, name="y_hat")
        gamma = cp.Parameter(nonneg=True, name="gamma")
        self.dual_constraints["z_dual"] = nonneg = z >= 0
        constraints = [nonneg, cp.sum(z) == 1, mu == y_hat @ z]
        if self.risk is RiskMeasure.VARIANCE:
            factor = cp.Parameter((n, n), name="factor")
            objective = cp.sum_squares(factor @ z) - gamma * mu
            return cp.Problem(cp.Minimize(objective), constraints), [factor, y_hat, gamma], [z]
        errors = cp.Parameter((self.n_obs, n), name="errors")
        c = cp.Variable(name="c")
        objective = cp.sum(deviation(errors @ z - c, self.risk)) / self.n_obs - gamma * mu
        return cp.Problem(cp.Minimize(objective), constraints), [errors, y_hat, gamma], [z]

    def parameters_from(
        self,
        errors: torch.Tensor | None,
        y_hat: torch.Tensor,
        gamma: torch.Tensor | None,
        delta: torch.Tensor | None,
    ) -> Params:
        batch = y_hat.shape[0]
        errors = required(errors, "errors", self.name)
        first = covariance_factor(errors) if self.risk is RiskMeasure.VARIANCE else errors
        return [first, y_hat, as_batch(required(gamma, "gamma", self.name), batch)]

    @staticmethod
    def _active_set_kkt(
        sigma: torch.Tensor, y_hat: torch.Tensor, gamma: torch.Tensor, active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve the optimality conditions on a given active set (batched).

        Returns:
            (z, nu, s): weights (inactive pinned to zero), budget multiplier, and the
            multipliers s = 2 Sigma z - gamma y_hat + nu of the constraints z >= 0.
        """
        batch, n = active.shape
        a = active.to(sigma.dtype)
        eye = torch.eye(n, dtype=sigma.dtype)
        # Active rows/columns hold 2 Sigma; inactive weights are pinned to zero by identity rows.
        kkt = torch.zeros(batch, n + 1, n + 1, dtype=sigma.dtype)
        kkt[:, :n, :n] = 2 * sigma * a[:, :, None] * a[:, None, :] + eye * (1 - a)[:, None, :]
        kkt[:, :n, n] = a
        kkt[:, n, :n] = a
        rhs = torch.cat([gamma[:, None] * y_hat * a, torch.ones(batch, 1, dtype=sigma.dtype)], 1)
        out = torch.linalg.solve(kkt, rhs)
        z, nu = out[:, :n], out[:, n]
        s = 2 * (sigma @ z.unsqueeze(-1)).squeeze(-1) - gamma[:, None] * y_hat + nu[:, None]
        return z, nu, s

    def _kkt_ok(self, z: torch.Tensor, s: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """Samples whose active set satisfies the KKT conditions (within kkt_tol)."""
        tol = self.solver.kkt_tol
        primal = torch.where(active, z >= -tol, True).all(dim=1)
        dual = torch.where(active, True, s >= -tol).all(dim=1)
        return torch.isfinite(z).all(dim=1) & primal & dual

    @torch.no_grad()
    def _active_set_method(
        self,
        sigma: torch.Tensor,
        y_hat: torch.Tensor,
        gamma: torch.Tensor,
        active: torch.Tensor,
        max_iter: int = 50,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Primal-dual active-set iterations from a starting active set (batched).

        Each iteration solves the optimality conditions on the current active set, then drops
        active weights that came out negative and adds inactive weights whose multiplier is
        negative. A sample stops when its active set satisfies the KKT conditions.

        Returns:
            (active, converged): final active sets and a mask of converged samples.
        """
        converged = torch.zeros(active.shape[0], dtype=torch.bool)
        for _ in range(max_iter):
            z, _, s = self._active_set_kkt(sigma, y_hat, gamma, active)
            converged = self._kkt_ok(z, s, active)
            if bool(converged.all()):
                break
            update = torch.where(active, z > 0, s < 0)
            active = torch.where(converged[:, None], active, update)
        return active, converged

    def solve(self, params: Params) -> Solution:
        """Exact batched solve for the variance: a primal-dual active-set method in torch.

        Samples that do not converge are solved with the CVXPY problem, whose solution then
        starts a second round of active-set iterations (interior-point solutions leave weights
        that should be zero at about 1e-5, so their active set is refined rather than trusted).
        """
        if self.risk is not RiskMeasure.VARIANCE or self.solver.forward != "native":
            return super().solve(params)
        factor, y_hat, gamma = (p.detach() for p in params)
        sigma = factor.transpose(1, 2) @ factor
        active, converged = self._active_set_method(
            sigma, y_hat, gamma, torch.ones_like(y_hat, dtype=torch.bool)
        )
        if not bool(converged.all()):
            idx = (~converged).nonzero().squeeze(1)
            fallback = super().solve([p[idx] for p in (factor, y_hat, gamma)])
            start = active_weights(fallback, self.solver.active_tol)
            active[idx], _ = self._active_set_method(sigma[idx], y_hat[idx], gamma[idx], start)
        with torch.no_grad():
            z, _, s = self._active_set_kkt(sigma, y_hat, gamma, active)
        z = torch.where(active, z, torch.zeros_like(z))
        dual = torch.where(active, torch.zeros_like(s), s)
        return {"z": z, "z_dual": dual}

    def implicit_solution(
        self, params: Params, solution: Solution
    ) -> tuple[torch.Tensor, torch.Tensor]:
        factor, y_hat, gamma = params
        sigma = factor.transpose(1, 2) @ factor
        active = active_weights(solution, self.solver.active_tol)
        z, _, s = self._active_set_kkt(sigma, y_hat, gamma, active)
        with torch.no_grad():
            valid = self._kkt_ok(z.detach(), s.detach(), active)
        return z, valid
