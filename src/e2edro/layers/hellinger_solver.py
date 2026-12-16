"""Native batched solver for the Hellinger DR layer with the variance (the paper's DR system).

The layer's conic problem (robust.HellingerLayer.build_problem) carries, per scenario j, three
auxiliary variables and two cones. At the optimum they equal closed-form functions of
x = (z, c, xi, lam) (Appendix 4 of the paper: beta_j = lam^2 / s_j), and minimizing them out
leaves the smooth convex problem in n + 3 variables

    minimize    g(x) = xi + (delta - 1) lam + (1/T) sum_j lam^2 / s_j - gamma * y_hat' z
    subject to  z >= 0,  1' z = 1,  lam >= 0,
    where       r_j = eps_j' z - c   and   s_j = lam + xi - r_j^2 > 0  for every scenario j.

g is convex: each lam^2 / s_j is a quadratic-over-linear function, decreasing in s_j, of the
concave s_j (partial minimization of the convex conic problem gives the same conclusion). With
w_j = lam / s_j, the worst-case probabilities are p_j = w_j^2 / T. For lam > 0 the terms grow
without bound as any s_j approaches 0, so s_j > 0 never binds. For large delta, however, the
optimum can have lam* = 0: the minimax equalizes enough scenarios at the top that the ambiguity
set contains their uniform distribution and the radius constraint goes slack; lam and the top
slacks then vanish together, g is not smooth there, and those samples are left to Clarabel.
(delta must be positive: as delta -> 0, lam* grows without bound.)

The module solves a batch of these problems at once, in torch (float64), in two phases:

1. barrier_solve: a primal-dual log-barrier (interior-point) method. The inequalities z >= 0
   and lam >= 0 are handled by the barrier -mu * (sum_i log z_i + log lam) and their multipliers
   y. Each iteration takes one damped Newton step on the barrier problem's optimality conditions
   (with the budget 1'z = 1 as an equality), shortened by a backtracking line search that keeps
   every iterate strictly inside the domain. mu is lowered only once the current barrier problem
   is approximately solved (the monotone strategy of IPOPT), which keeps the iterates centered.
   About 15-30 iterations reach a complementarity gap of 1e-10.
2. refine_active_set: a primal active-set method. Newton steps with the weights that should be
   zero held at zero, shortened when a free weight would turn negative (that weight then
   leaves the set) and adding a held weight once its multiplier turns negative. It turns the
   barrier's near-zero weights (about gap / multiplier) into exact zeros and the optimum of the
   final active set, to machine precision.

The same derivatives and Newton step serve the exact backward pass
(robust.HellingerLayer.implicit_solution).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch

LAMBDA_TOL = 1e-8  # lam below this is treated as zero: g is then not smooth at the solution


# --------------------------------------------------------------------------------- problem
@dataclass(frozen=True)
class HellingerProblem:
    """A batch of reduced problems: g, its derivatives and its domain.

    Args:
        errors: Prediction errors eps_j, shape (B, T, n).
        y_hat: Predicted returns, shape (B, n).
        gamma: Risk appetite, shape (B,).
        delta: Ambiguity size, shape (B,).

    The tensors may carry autograd history: the gradient is then differentiable in them, which
    the exact backward pass uses. Points x have shape (B, n + 3), ordered (z, c, xi, lam).
    """

    errors: torch.Tensor
    y_hat: torch.Tensor
    gamma: torch.Tensor
    delta: torch.Tensor

    @property
    def n(self) -> int:
        """Number of assets."""
        return self.errors.shape[-1]

    @cached_property
    def rows(self) -> torch.Tensor:
        """(eps_j, -1) per scenario, shape (B, T, n + 1): the gradient of r_j in (z, c)."""
        return torch.cat([self.errors, -torch.ones_like(self.errors[..., :1])], dim=-1)

    def detach(self) -> HellingerProblem:
        """The same problem without autograd history."""
        return HellingerProblem(
            self.errors.detach(), self.y_hat.detach(), self.gamma.detach(), self.delta.detach()
        )

    def subset(self, idx: torch.Tensor) -> HellingerProblem:
        """The problems of the samples idx."""
        return HellingerProblem(self.errors[idx], self.y_hat[idx], self.gamma[idx], self.delta[idx])

    def split(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(z, c, xi, lam) with shapes (B, n), (B, 1), (B, 1), (B, 1)."""
        n = self.n
        return x[:, :n], x[:, n : n + 1], x[:, n + 1 : n + 2], x[:, n + 2 : n + 3]

    def slack(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(r, s): portfolio errors r_j = eps_j' z - c and slacks s_j = lam + xi - r_j^2, (B, T)."""
        z, c, xi, lam = self.split(x)
        r = torch.einsum("btn,bn->bt", self.errors, z) - c
        return r, lam + xi - r**2

    def in_domain(self, x: torch.Tensor, lam_min: float = 0.0) -> torch.Tensor:
        """Samples where g is finite and smooth: finite x, lam > lam_min, every s_j > 0."""
        _, s = self.slack(x)
        lam = x[:, self.n + 2]
        return torch.isfinite(x).all(dim=1) & (lam > lam_min) & (s > 0).all(dim=1)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        """g(x), shape (B,) (inf or nan outside the domain)."""
        return self._value(x, self.slack(x)[1])

    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        """Gradient of g, shape (B, n + 3) (differentiable in the problem data)."""
        return self._gradient(x, *self.slack(x))

    def hessian(self, x: torch.Tensor) -> torch.Tensor:
        """Hessian of g, shape (B, n + 3, n + 3)."""
        return self._hessian(x, *self.slack(x))

    def derivatives(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(gradient, Hessian) of g, sharing one evaluation of r and s."""
        r, s = self.slack(x)
        return self._gradient(x, r, s), self._hessian(x, r, s)

    def _value(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        z, _, xi, lam = self.split(x)
        risk = (lam**2 / s).mean(dim=1, keepdim=True)
        mean = (self.y_hat * z).sum(dim=1, keepdim=True)
        return (xi + (self.delta[:, None] - 1) * lam + risk - self.gamma[:, None] * mean)[:, 0]

    def _gradient(self, x: torch.Tensor, r: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """With w_j = lam / s_j:  dg/dz = (2/T) sum_j w_j^2 r_j eps_j - gamma y_hat,
        dg/dc = -(2/T) sum_j w_j^2 r_j,  dg/dxi = 1 - mean_j w_j^2,
        dg/dlam = (delta - 1) + mean_j (2 w_j - w_j^2)."""
        w = x[:, self.n + 2 : self.n + 3] / s
        T = s.shape[1]
        return torch.cat(
            [
                2 / T * torch.einsum("bt,btn->bn", w**2 * r, self.errors)
                - self.gamma[:, None] * self.y_hat,
                -2 / T * (w**2 * r).sum(dim=1, keepdim=True),
                1 - (w**2).mean(dim=1, keepdim=True),
                self.delta[:, None] - 1 + (2 * w - w**2).mean(dim=1, keepdim=True),
            ],
            dim=1,
        )

    def _hessian(self, x: torch.Tensor, r: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """Each term lam^2 / s_j adds two rank-one matrices (chain rule through s_j):
        kappa_j u_j u_j' with kappa_j = 2 / (T s_j), u_j = (rho_j eps_j, -rho_j, -w_j, 1 - w_j),
        rho_j = 2 w_j r_j; and tau_j v_j v_j' with tau_j = 2 w_j^2 / T, v_j = (eps_j, -1, 0, 0)
        (the curvature of -r_j^2). Summed over j, the (z, c) block is one weighted product
        e' diag(kappa rho^2 + tau) e with e_j = (eps_j, -1); the xi and lam rows are weighted
        sums."""
        w = x[:, self.n + 2 : self.n + 3] / s
        T = s.shape[1]
        kappa, rho = 2 / (T * s), 2 * w * r
        e = self.rows
        batch, m = x.shape
        hess = x.new_empty(batch, m, m)
        zc = torch.einsum("btm,bt,btk->bmk", e, kappa * rho**2 + 2 * w**2 / T, e)
        cross = torch.einsum(
            "btm,btk->bmk", e, torch.stack([-kappa * rho * w, kappa * rho * (1 - w)], -1)
        )
        hess[:, : m - 2, : m - 2] = zc
        hess[:, : m - 2, m - 2 :] = cross
        hess[:, m - 2 :, : m - 2] = cross.transpose(1, 2)
        hess[:, m - 2, m - 2] = (kappa * w**2).sum(dim=1)
        hess[:, m - 2, m - 1] = hess[:, m - 1, m - 2] = -(kappa * w * (1 - w)).sum(dim=1)
        hess[:, m - 1, m - 1] = (kappa * (1 - w) ** 2).sum(dim=1)
        return hess


# ---------------------------------------------------------------------------- Newton step
def newton_step(
    n: int,
    x: torch.Tensor,
    gradient: torch.Tensor,
    hessian: torch.Tensor,
    free: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Newton step for minimizing over x with the weights outside `free` held fixed and the
    budget sum(z) = 1, from the KKT (bordered) system

        [ H_FF   a ] [ dx_F ]     [ gradient_F   ]
        [ a'     0 ] [ nu   ] = - [ sum(z) - 1   ],    dx = 0 on the fixed weights,

    where F are the free coordinates (free weights and c, xi, lam), a selects the free weights,
    and nu is the budget's multiplier at the new point.

    Args:
        n: Number of assets (x is ordered z, c, xi, lam).
        x: Current points, shape (B, n + 3).
        gradient: Gradient at x (may carry autograd history: dx is then differentiable in it).
        hessian: Hessian at x (used without autograd).
        free: Free weights, boolean (B, n).

    Returns:
        (dx, nu, solvable): the step (B, n + 3), the multiplier (B,), and whether the KKT matrix
        was nonsingular (singular samples get dx = 0 instead of an exception).
    """
    batch, m = x.shape
    keep = torch.cat([free, free.new_ones(batch, m - n)], dim=1).to(x.dtype)
    budget = torch.cat([free.to(x.dtype), x.new_zeros(batch, m - n)], dim=1)
    kkt = x.new_zeros(batch, m + 1, m + 1)
    kkt[:, :m, :m] = hessian.detach() * keep[:, :, None] * keep[:, None, :]
    kkt[:, :m, :m] += torch.diag_embed(1 - keep)  # fixed weights: the row reads dx_i = 0
    kkt[:, :m, m] = budget
    kkt[:, m, :m] = budget
    rhs = -torch.cat([gradient * keep, (x[:, :n].sum(dim=1) - 1).unsqueeze(1)], dim=1)

    lu, pivots, info = torch.linalg.lu_factor_ex(kkt)
    solvable = (info == 0) & torch.isfinite(kkt).flatten(1).all(dim=1)
    if not bool(solvable.all()):
        eye = torch.eye(m + 1, dtype=x.dtype, device=x.device).expand_as(kkt)
        lu, pivots, _ = torch.linalg.lu_factor_ex(torch.where(solvable[:, None, None], kkt, eye))
        rhs = torch.where(solvable[:, None], rhs, 0.0)
    solution = torch.linalg.lu_solve(lu, pivots, rhs.unsqueeze(-1)).squeeze(-1)
    dx, nu = solution[:, :m], solution[:, m]
    return dx, nu, solvable & torch.isfinite(solution).all(dim=1)


# ------------------------------------------------------------------- phase 1: the barrier
@dataclass(frozen=True)
class BarrierSettings:
    """Settings of barrier_solve, in the units of the scaled problem (errors with unit RMS).

    Args:
        mu_start: First barrier weight; the starting multipliers are mu_start / x.
        mu_linear: When mu is lowered, it becomes min(mu_linear * mu, mu ** mu_power), and never
            less than gap_tol / 10.
        mu_power: Exponent of that rule (superlinear decrease near the end).
        centering: mu is lowered once the barrier problem for mu is solved to within
            centering * mu, in stationarity and in max_i |x_i y_i - mu|.
        dual_band: The multipliers are kept within [mu / (dual_band x_i), dual_band mu / x_i],
            IPOPT's safeguard against multipliers drifting far from the central path.
        gap_tol: Convergence needs a complementarity gap mean_i(x_i y_i) below this.
        residual_tol: Convergence also needs a stationarity residual
            max |dg/dx - y + nu a| below this (nu chosen to minimize it).
        max_iter: Most iterations; samples not converged by then fall back to Clarabel.
        armijo: Sufficient-decrease fraction of the line search.
        backtrack: Step shrink factor of the line search.
        max_backtracks: Most step shrinks before a sample is declared stuck.
        to_boundary: Fraction of the distance to the boundary (x_i = 0 or y_i = 0) a step may
            cover, for the primal and the dual variables.
        lam_exit: A sample whose lam falls below this stops and goes to Clarabel (the lam* = 0
            regime, see the module docstring). In the scaled units lam* is typically 0.01-1,
            and an early exit only costs a Clarabel solve, so the threshold is generous.
        lam_exit_ratio: A sample also stops once mu <= lam_exit_mu and the multiplier of lam
            exceeds lam_exit_ratio * lam: near the central path y_lam * lam = mu, and a
            multiplier growing past lam signals lam* = 0 well before lam reaches lam_exit.
        lam_exit_mu: See lam_exit_ratio.
    """

    mu_start: float = 1e-2
    mu_linear: float = 0.2
    mu_power: float = 1.5
    centering: float = 10.0
    dual_band: float = 1e10
    gap_tol: float = 1e-10
    residual_tol: float = 1e-8
    max_iter: int = 60
    armijo: float = 1e-4
    backtrack: float = 0.5
    max_backtracks: int = 50
    to_boundary: float = 0.99
    lam_exit: float = 1e-6
    lam_exit_ratio: float = 100.0
    lam_exit_mu: float = 1e-5


@dataclass
class BarrierResult:
    """Output of barrier_solve.

    Args:
        x: Points (B, n + 3), strictly inside the domain (all weights positive).
        z_dual: Multipliers y of z >= 0 (B, n): near zero for weights that stay positive,
            positive for weights that should be zero (whose value is about gap / y).
        converged: Samples that met both tolerances within max_iter.
        iterations: Newton steps taken per sample.
    """

    x: torch.Tensor
    z_dual: torch.Tensor
    converged: torch.Tensor
    iterations: torch.Tensor


def initial_point(problem: HellingerProblem) -> torch.Tensor:
    """A strictly feasible start: equal weights, c the mean portfolio error, and (xi, lam) with
    every slack s_j at least lam (xi = max_j r_j^2, lam = mean_j r_j^2)."""
    batch, n = problem.y_hat.shape
    z = problem.y_hat.new_full((batch, n), 1.0 / n)
    portfolio = torch.einsum("btn,bn->bt", problem.errors, z)
    c = portfolio.mean(dim=1, keepdim=True)
    r2 = (portfolio - c) ** 2
    lam = r2.mean(dim=1, keepdim=True).clamp_min(1e-4)
    xi = r2.amax(dim=1, keepdim=True)
    return torch.cat([z, c, xi, lam], dim=1)


def barrier_solve(
    problem: HellingerProblem, settings: BarrierSettings | None = None
) -> BarrierResult:
    """Minimize g over the simplex (and lam >= 0) with a primal-dual log-barrier method.

    Notation: xb = (z, lam), the variables that must stay positive, with multipliers y > 0. For a
    barrier weight mu, the barrier problem's optimality conditions are
        dg/dx - y + nu a = 0  (y on the xb coordinates),   xb * y = mu,   sum(z) = 1.
    Each iteration works on the samples still in play (the others keep their values):

      1. Measure the stationarity residual and the complementarity gap mean(xb * y). Samples
         within gap_tol and residual_tol have converged. Samples heading for lam* = 0 (see
         lam_exit and lam_exit_ratio) stop as failed. The remaining ones take a step.
      2. Lower mu (monotone strategy), only for samples whose barrier problem is solved to
         within centering * mu: mu becomes min(mu_linear * mu, mu ** mu_power).
      3. Newton direction on the conditions above. Eliminating the multiplier step leaves the
         KKT system of newton_step with the Hessian H + diag(y / xb) and the barrier gradient
         dg/dx - mu / xb; the multiplier step is dy = (mu - xb * y) / xb - (y / xb) * dxb.
      4. Damped step: the largest step keeping xb and y positive (to_boundary of the way),
         shortened by the line search until every slack s_j stays positive and the barrier
         objective decreases enough (line_search). The multipliers are then kept within
         dual_band of mu / xb.

    The derivatives are analytic (no autograd). A sample that does not converge within
    max_iter steps, hits a singular KKT matrix, finds no acceptable step or heads for lam* = 0
    is flagged (converged = False); its x is then not an optimum.
    """
    settings = settings if settings is not None else BarrierSettings()
    n = problem.n
    x = initial_point(problem)
    batch = x.shape[0]
    mu = x.new_full((batch,), settings.mu_start)
    y = mu[:, None] / _positive_part(x, n)
    converged = torch.zeros(batch, dtype=torch.bool, device=x.device)
    failed = ~problem.in_domain(x)  # only for non-finite data
    iterations = torch.zeros(batch, dtype=torch.long, device=x.device)

    for iteration in range(settings.max_iter + 1):
        # 1. measure the samples still in play
        live = (~converged & ~failed).nonzero().squeeze(1)
        if len(live) == 0:
            break
        sub, xs, ys, mus = problem.subset(live), x[live], y[live], mu[live]
        xb = _positive_part(xs, n)
        gradient, hessian = sub.derivatives(xs)
        stationarity = _stationarity(gradient, ys, n)
        gap = (xb * ys).mean(dim=1)
        done = (gap <= settings.gap_tol) & (stationarity <= settings.residual_tol)
        lam, y_lam = xs[:, n + 2], ys[:, n]
        lam_to_zero = (lam < settings.lam_exit) | (
            (mus <= settings.lam_exit_mu) & (y_lam > settings.lam_exit_ratio * lam)
        )
        out_of_steps = iteration == settings.max_iter
        converged[live] = done
        failed[live] = ~done & (lam_to_zero | out_of_steps)
        step = ~done & ~lam_to_zero
        if out_of_steps or not bool(step.any()):
            break
        # from here on, only the samples taking a step
        keep = step.nonzero().squeeze(1)
        live, sub = live[keep], sub.subset(keep)
        xs, ys, mus, xb = xs[keep], ys[keep], mus[keep], xb[keep]
        gradient, hessian, stationarity = gradient[keep], hessian[keep], stationarity[keep]

        # 2. lower mu once the barrier problem for the current mu is (approximately) solved
        centered = (stationarity <= settings.centering * mus) & (
            (xb * ys - mus[:, None]).abs().amax(dim=1) <= settings.centering * mus
        )
        lowered = torch.minimum(settings.mu_linear * mus, mus**settings.mu_power)
        mus = torch.where(centered, lowered.clamp(min=settings.gap_tol / 10), mus)

        # 3. Newton direction for the barrier problem's optimality conditions
        barrier_gradient = gradient - _embed(mus[:, None] / xb, xs, n)
        scaled_hessian = hessian + torch.diag_embed(_embed(ys / xb, xs, n))
        all_free = torch.ones_like(xs[:, :n], dtype=torch.bool)
        dx, _, solvable = newton_step(n, xs, barrier_gradient, scaled_hessian, all_free)
        dxb = _positive_part(dx, n)
        dy = (mus[:, None] - xb * ys) / xb - ys / xb * dxb

        # 4. damped step: stay inside the domain and decrease the barrier objective
        t = _to_boundary(xb, dxb, settings.to_boundary)
        t = line_search(sub, xs, dx, barrier_gradient, mus, t, settings)
        t = torch.where(solvable, t, 0.0)  # singular KKT matrix: no step
        t_dual = torch.where(t > 0, _to_boundary(ys, dy, settings.to_boundary), 0.0)
        xs = xs + t[:, None] * dx
        central = mus[:, None] / _positive_part(xs, n)  # keep y within dual_band of mu / xb
        ys = torch.minimum(
            torch.maximum(ys + t_dual[:, None] * dy, central / settings.dual_band),
            central * settings.dual_band,
        )
        x[live], y[live], mu[live] = xs, ys, mus
        failed[live] = t == 0  # singular matrix or no acceptable step: stuck
        iterations[live] += 1

    return BarrierResult(x=x, z_dual=y[:, :n], converged=converged, iterations=iterations)


def _positive_part(x: torch.Tensor, n: int) -> torch.Tensor:
    """The coordinates that must stay positive, (z, lam): shape (B, n + 1)."""
    return torch.cat([x[:, :n], x[:, n + 2 :]], dim=1)


def _embed(values: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    """Place values for (z, lam) into a vector shaped like x (zeros for c and xi)."""
    out = torch.zeros_like(x)
    out[:, :n] = values[:, :n]
    out[:, n + 2] = values[:, n]
    return out


def _stationarity(gradient: torch.Tensor, y: torch.Tensor, n: int) -> torch.Tensor:
    """max |dg/dx - y + nu a| per sample, with the budget multiplier nu that minimizes it.

    On the weights the residual is d_i + nu with d = dg/dz - y_z; the midrange
    nu = -(max d + min d) / 2 minimizes its largest absolute value.
    """
    d = gradient[:, :n] - y[:, :n]
    weights = (d.amax(dim=1) - d.amin(dim=1)) / 2
    others = torch.cat([gradient[:, n : n + 2], gradient[:, n + 2 :] - y[:, n:]], dim=1)
    return torch.maximum(weights, others.abs().amax(dim=1))


def _to_boundary(value: torch.Tensor, step: torch.Tensor, fraction: float) -> torch.Tensor:
    """Largest t <= 1 keeping value + t * step >= (1 - fraction) * value, per sample."""
    ratio = torch.where(step < 0, value / -step, torch.inf)
    return (fraction * ratio.amin(dim=1)).clamp(max=1.0)


def barrier_value(problem: HellingerProblem, x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """g(x) - mu * (sum_i log z_i + log lam), shape (B,); +inf outside the domain."""
    _, s = problem.slack(x)
    xb = _positive_part(x, problem.n)
    inside = torch.isfinite(x).all(dim=1) & (s > 0).all(dim=1) & (xb > 0).all(dim=1)
    value = problem._value(x, s) - mu * torch.log(xb).sum(dim=1)
    return torch.where(inside, value, torch.inf)


def line_search(
    problem: HellingerProblem,
    x: torch.Tensor,
    dx: torch.Tensor,
    gradient: torch.Tensor,
    mu: torch.Tensor,
    t: torch.Tensor,
    settings: BarrierSettings,
) -> torch.Tensor:
    """Backtracking line search on the barrier objective phi = g - mu * sum(log xb).

    Starting from the step sizes t (already short enough to keep z and lam positive), shrinks
    each sample's step until the Armijo condition holds:
        phi(x + t dx) <= phi(x) + armijo * t * gradient' dx,
    where phi is +inf outside the domain, so an accepted point always has every slack s_j > 0
    (and so does the whole segment: each s_j is concave along it). dx is a descent direction:
    its matrix H + diag(y / xb) is positive definite on the budget's tangent space. Samples that
    find no acceptable step get t = 0.
    """
    phi = barrier_value(problem, x, mu)
    slope = (gradient * dx).sum(dim=1)
    accepted = torch.zeros_like(t, dtype=torch.bool)
    for _ in range(settings.max_backtracks):
        candidate = barrier_value(problem, x + t[:, None] * dx, mu)
        accepted |= candidate <= phi + settings.armijo * t * slope
        if bool(accepted.all()):
            break
        t = torch.where(accepted, t, t * settings.backtrack)
    return torch.where(accepted, t, 0.0)


# ------------------------------------------------------------ phase 2: active-set polish
@dataclass
class RefineResult:
    """Output of refine_active_set.

    Args:
        x: Refined points (B, n + 3), weights outside the active set exactly zero.
        active: Final active (positive) weights (B, n).
        multiplier: Multipliers of z >= 0 at x (B, n): zero for active weights, >= 0 for the
            others at an optimum.
        converged: Samples whose active set settled (KKT conditions met to working precision)
            within max_iter, every step staying in the domain with a nonsingular KKT matrix.
    """

    x: torch.Tensor
    active: torch.Tensor
    multiplier: torch.Tensor
    converged: torch.Tensor


def refine_active_set(
    problem: HellingerProblem,
    x: torch.Tensor,
    active: torch.Tensor,
    max_iter: int = 20,
    add_tol: float = 1e-12,
) -> RefineResult:
    """Primal active-set method from a near-optimal point (no autograd needed).

    Each iteration:
      1. Newton step with the inactive weights held at zero (newton_step with free = active).
      2. Step length: the full step, unless a free weight would turn negative; the step then
         stops where the first such weight reaches zero (ratio test), and that weight leaves
         the active set. The step is halved further while the point would leave the domain
         (lam > LAMBDA_TOL, every s_j > 0).
      3. After a full step, held weights whose predicted multiplier, dg/dz_i + nu at the new
         point (from the local quadratic model: gradient + H dx), is below -add_tol join the
         active set.
    A sample has converged when a full step changes neither the set nor x (to 1e-12 relative).
    Starting points from barrier_solve or an interior-point solver need one to three
    iterations; a sample whose KKT matrix is singular, or that cannot stay in the domain, stops.
    """
    n = problem.n
    x = x.clone()
    x[:, :n] = torch.where(active, x[:, :n], 0.0)
    ok = problem.in_domain(x, LAMBDA_TOL)
    converged = torch.zeros_like(ok)
    nu = x.new_zeros(x.shape[0])
    for _ in range(max_iter):
        live = ok & ~converged
        if not bool(live.any()):
            break
        gradient, hessian = problem.derivatives(x)
        dx, nu_new, solvable = newton_step(n, x, gradient, hessian, active)

        # 2. ratio test on the free weights, then stay in the domain
        z, dz = x[:, :n], dx[:, :n]
        ratio = torch.where(active & (dz < 0), z / -dz, torch.inf)
        blocking = ratio.amin(dim=1)
        t = blocking.clamp(max=1.0)
        for _ in range(30):  # halve the steps that would leave the domain
            inside = problem.in_domain(x + t[:, None] * dx, LAMBDA_TOL)
            if bool((inside | ~live).all()):
                break
            t = torch.where(inside, t, t / 2)
        good = live & solvable & problem.in_domain(x + t[:, None] * dx, LAMBDA_TOL)
        candidate = x + t[:, None] * dx
        hits_zero = active & (ratio <= t[:, None]) & (t < 1)[:, None]  # the blocking weight(s)

        # 3. set update: drop weights that reached zero; after a full step, add negative ones
        full = t >= 1
        predicted = (gradient + (hessian @ dx.unsqueeze(-1)).squeeze(-1))[:, :n] + nu_new[:, None]
        updated = (active & ~hits_zero) | (~active & full[:, None] & (predicted < -add_tol))
        candidate[:, :n] = torch.where(updated, candidate[:, :n], 0.0)

        settled = (updated == active).all(dim=1) & full
        settled &= ((t[:, None] * dx).abs() <= 1e-12 * (1 + x.abs())).all(dim=1)
        ok &= good | ~live
        converged |= good & settled
        x = torch.where(good[:, None], candidate, x)
        active = torch.where(good[:, None], updated, active)
        nu = torch.where(good, nu_new, nu)

    gradient = problem.gradient(x)
    multiplier = torch.where(active, 0.0, gradient[:, :n] + nu[:, None])
    return RefineResult(x=x, active=active, multiplier=multiplier, converged=converged & ok)
