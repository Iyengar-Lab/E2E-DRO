"""Optimization layers: the base class, solver options and the layer registry.

A layer is a parametrized convex program mapping the past prediction errors E (T x n), the
prediction y_hat (n) and the scalars gamma and delta to an optimal portfolio z. Each layer class
defines its problem once, in CVXPY (build_problem), and how its inputs map to the problem's
parameters in torch (parameters_from). Two backends differentiate it:

- "cvxpylayers": generic. The batch is solved and differentiated by cvxpylayers/diffcp. Any DPP
  problem works, so a new layer can be prototyped by defining the two methods above.
- "implicit": exact and fast. The layer's solve() computes the forward solution without
  autograd: by default the DPP-compiled CVXPY problem per sample, unless the layer has its own
  batched solver (nominal and Hellinger layers with the variance; SolverConfig.forward). Then
  the layer's implicit_solution re-expresses the optimum as a differentiable torch function of
  the parameters (e.g. an active-set linear solve, or one Newton step on the optimality
  conditions). Its value equals the solution; autograd through it gives the
  implicit-function-theorem gradient. Layers without implicit_solution use the generic backend.

Samples whose implicit form is not valid (implicit_solution flags them, or its value disagrees
with the solver) fall back to the generic backend, with a logged warning.
"""

from __future__ import annotations

import logging
import math
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import cvxpy as cp
import numpy as np
import torch
from cvxpylayers.torch import CvxpyLayer
from torch import nn

from e2edro import profiling
from e2edro.enums import RiskMeasure

# Parameter values of a layer's problem (one tensor per parameter, leading batch dimension), the
# solver values by name, and what build_problem returns.
type Params = list[torch.Tensor]
type Solution = dict[str, torch.Tensor]
type ProblemSpec = tuple[cp.Problem, list[cp.Parameter], list[cp.Variable]]

logger = logging.getLogger(__name__)

BACKENDS = ("implicit", "cvxpylayers")
FORWARDS = ("native", "cvxpy")


class LayerSolveError(RuntimeError):
    """Raised when the solver fails on a sample of a layer."""


@dataclass(frozen=True)
class SolverConfig:
    """Solver and differentiation options of the optimization layers.

    Args:
        backend: "implicit" (exact gradients where the layer implements them, else generic) or
            "cvxpylayers" (always generic).
        solve_method: Conic solver (Clarabel by default; used by both backends).
        forward: Forward solve of the implicit backend. "native": a layer's own batched solver
            where it has one (nominal and Hellinger layers with the variance), with the conic
            solver as fallback; "cvxpy": always the conic solver via CVXPY (for comparisons).
        mode: diffcp differentiation mode of the generic backend: "lsqr" (iterative), "dense"
            (direct factorization), or "lpgd" / "lpgd_right" / "lpgd_left" (gradients from
            re-solves of a perturbed problem; set tau and rho in derivative_kwargs).
        n_jobs: Threads used by diffcp for a batch (-1 = all CPUs). The default 1 is fastest in
            practice (threads contend for the GIL); parallelism comes from processes instead.
        settings: Solver settings as (name, value) pairs. The defaults tighten Clarabel's
            tolerances to 1e-10: at weekly-return scale the objective is of order 1e-4, and the
            default tolerances leave portfolio weights accurate only to about 1e-4 (at no
            noticeable cost in solve time).
        derivative_kwargs: Extra arguments of the diffcp differentiation mode as (name, value)
            pairs, e.g. (("tau", 1e-5), ("rho", 0.0)) for LPGD.
        active_tol: Floor below which a weight is never treated as active. Above it, weight i is
            active when it exceeds the dual value of its constraint z_i >= 0 (at the optimum one
            of the two is zero; interior-point solutions leave inactive weights near 1e-6).
        kkt_tol: Tolerance of the implicit solution's KKT check: active weights must be at least
            -kkt_tol and the multipliers of inactive weights at least -kkt_tol (in objective
            units). Samples that fail fall back to the generic backend.
        check_tol: Sanity bound on the gap between the implicit solution and the solver's
            portfolio. The implicit solution is the exact optimum of its active set (verified by
            the layer's KKT check); the solver is accurate to about 1e-5 at this scale, and to
            about 2e-4 on TV problems with tied scenarios. The bound only catches breakdowns.
    """

    backend: str = "implicit"
    solve_method: str = "Clarabel"
    forward: str = "native"
    mode: str = "lsqr"
    n_jobs: int = 1
    settings: tuple[tuple[str, float], ...] = (
        ("tol_gap_abs", 1e-10),
        ("tol_gap_rel", 1e-10),
        ("tol_feas", 1e-10),
    )
    derivative_kwargs: tuple[tuple[str, float], ...] = ()
    active_tol: float = 1e-8
    kkt_tol: float = 1e-9
    check_tol: float = 1e-3

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {self.backend!r}.")
        if self.forward not in FORWARDS:
            raise ValueError(f"forward must be one of {FORWARDS}, got {self.forward!r}.")

    def layer_args(self, needs_grad: bool = True) -> dict:
        """Keyword arguments for a CvxpyLayer call (generic backend).

        Args:
            needs_grad: Whether the call will be differentiated. Without gradients diffcp only
                solves, and the differentiation options must be left out (it forwards unknown
                keywords to the solver).

        Returns:
            Dictionary of solver arguments.
        """
        args = {"solve_method": self.solve_method, "n_jobs_forward": self.n_jobs}
        if needs_grad:
            args |= {"mode": self.mode, "n_jobs_backward": self.n_jobs}
            if self.derivative_kwargs:
                args["derivative_kwargs"] = dict(self.derivative_kwargs)
        return args | dict(self.settings)

    def solve_args(self) -> dict:
        """Keyword arguments for cvxpy.Problem.solve (implicit backend)."""
        return {"solver": self.solve_method.upper(), **dict(self.settings)}


def as_batch(value: torch.Tensor, batch: int) -> torch.Tensor:
    """Expand a scalar tensor to shape (batch,); pass (batch,) tensors through."""
    return value.expand(batch) if value.dim() == 0 else value


def required(value: torch.Tensor | None, name: str, layer: str) -> torch.Tensor:
    """Return an input a layer needs, or raise a clear error if it is missing.

    Raises:
        ValueError: If value is None.
    """
    if value is None:
        raise ValueError(f"The {layer} layer needs {name}, got None.")
    return value


class OptimizationLayer(nn.Module, ABC):
    """Base class of the differentiable portfolio layers.

    Subclasses set the class attributes, implement build_problem and parameters_from, and may
    implement implicit_solution (exact backward pass). The values it needs from the solver are
    declared in solution_variables (variables by name) and solution_duals (dual values of the
    constraints that build_problem stores in self.dual_constraints, by name).

    Args:
        n_assets: Number of assets n.
        n_obs: Number of past prediction errors T per sample.
        risk: Deviation function R of the risk measure.
        solver: Solver and differentiation options.

    Raises:
        ValueError: If the layer's problem is not DPP.
    """

    name: ClassVar[str]
    uses_risk: ClassVar[bool] = True
    is_robust: ClassVar[bool] = False
    solution_variables: ClassVar[tuple[str, ...]] = ("z",)
    solution_duals: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        n_assets: int,
        n_obs: int,
        risk: RiskMeasure | str = RiskMeasure.VARIANCE,
        solver: SolverConfig | None = None,
    ) -> None:
        super().__init__()
        self.n_assets = n_assets
        self.n_obs = n_obs
        self.risk = RiskMeasure(risk)
        self.solver = solver if solver is not None else SolverConfig()
        self.dual_constraints: dict[str, cp.Constraint] = {}
        problem, parameters, variables = self.build_problem()
        if not problem.is_dpp():
            raise ValueError(f"The {self.name} problem is not DPP.")
        self.problem = problem
        self._cvx_parameters = parameters
        self._cvx_variables = {v.name(): v for v in variables}
        if "z" not in self._cvx_variables:
            raise ValueError("build_problem must return the portfolio variable named 'z'.")
        self._cvxpylayer: CvxpyLayer | None = None

    def extra_repr(self) -> str:
        return (
            f"n_assets={self.n_assets}, n_obs={self.n_obs}, risk={self.risk.value}, "
            f"backend={self.solver.backend}, implicit={self.has_implicit}"
        )

    # ------------------------------------------------------------------ to define
    @abstractmethod
    def build_problem(self) -> ProblemSpec:
        """The layer's DPP-compliant CVXPY problem.

        Returns:
            (problem, parameters, variables): parameters in the order of parameters_from; the
            variables must include the portfolio "z" and those in solution_variables. Constraints
            whose duals are needed are stored in self.dual_constraints.
        """

    @abstractmethod
    def parameters_from(
        self,
        errors: torch.Tensor | None,
        y_hat: torch.Tensor,
        gamma: torch.Tensor | None,
        delta: torch.Tensor | None,
    ) -> Params:
        """Map a batch of inputs to the problem's parameter values (differentiably, in torch).

        Args:
            errors: Past prediction errors, shape (B, T, n).
            y_hat: Predictions, shape (B, n).
            gamma: Risk appetite, scalar or shape (B,).
            delta: Ambiguity size, scalar or shape (B,).

        Returns:
            One tensor per problem parameter, each with a leading batch dimension B.
        """

    @classmethod
    def delta_max(cls, n_obs: int) -> float:
        """Largest distance between a PMF on n_obs points and the uniform PMF (robust layers).

        Raises:
            NotImplementedError: For layers without an ambiguity set.
        """
        raise NotImplementedError(f"The {cls.name} layer has no ambiguity set.")

    @property
    def has_implicit(self) -> bool:
        """True if the layer implements an exact implicit backward pass for its risk measure."""
        return type(self).implicit_solution is not OptimizationLayer.implicit_solution

    def implicit_solution(
        self, params: Params, solution: Solution
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable re-expression of the optimal portfolio (exact backward pass).

        Args:
            params: Parameter values from parameters_from (with autograd history).
            solution: Solver values per name in solution_variables and solution_duals, shape
                (B, ...), without autograd history.

        Returns:
            (z, valid): portfolios (B, n), the exact optimum for the active set identified from
            the solver's solution, whose gradients are the implicit-function-theorem gradients;
            and a boolean mask (B,) of the samples whose active set passes the KKT check.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------ machinery
    def solve(self, params: Params) -> Solution:
        """Solve the problem for each sample with the DPP-compiled CVXPY problem (no autograd).

        Args:
            params: Parameter values, each with a leading batch dimension.

        Returns:
            Values per name in solution_variables and solution_duals, stacked over the batch.

        Raises:
            LayerSolveError: If the solver does not reach an optimal solution.
        """
        arrays = [p.detach().numpy() for p in params]
        batch = arrays[0].shape[0]
        names = self.solution_variables
        duals = self.solution_duals
        out: dict[str, list[np.ndarray]] = {name: [] for name in (*names, *duals)}
        args = self.solver.solve_args()
        inaccurate = 0
        for i in range(batch):
            for parameter, array in zip(self._cvx_parameters, arrays, strict=True):
                parameter.value = array[i]
            with warnings.catch_warnings():  # counted below instead of one warning per process
                warnings.filterwarnings("ignore", "Solution may be inaccurate", UserWarning)
                self.problem.solve(**args)
            if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                raise LayerSolveError(f"{self.name}: solver status {self.problem.status}.")
            inaccurate += self.problem.status == cp.OPTIMAL_INACCURATE
            for name in names:
                out[name].append(np.atleast_1d(self._cvx_variables[name].value))
            for name in duals:
                out[name].append(np.atleast_1d(self.dual_constraints[name].dual_value))
        profiling.count("layer.solves", batch)
        profiling.count("layer.inaccurate_solves", inaccurate)
        return {name: torch.tensor(np.stack(values)) for name, values in out.items()}

    def _generic(self, params: Params) -> torch.Tensor:
        """Solve and differentiate with cvxpylayers (generic backend)."""
        if self._cvxpylayer is None:
            self._cvxpylayer = CvxpyLayer(
                self.problem, parameters=self._cvx_parameters, variables=[self._cvx_variables["z"]]
            )
        needs_grad = torch.is_grad_enabled() and any(p.requires_grad for p in params)
        solution: tuple[torch.Tensor, ...] = self._cvxpylayer(
            *params, solver_args=self.solver.layer_args(needs_grad)
        )
        return solution[0]

    def forward(
        self,
        errors: torch.Tensor | None,
        y_hat: torch.Tensor,
        gamma: torch.Tensor | None = None,
        delta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Optimal portfolios for a batch of samples.

        Args:
            errors: Past prediction errors, shape (B, T, n); unused by layers without risk.
            y_hat: Predictions, shape (B, n).
            gamma: Risk appetite, scalar or shape (B,).
            delta: Ambiguity size (robust layers), scalar or shape (B,).

        Returns:
            Portfolios, shape (B, n).
        """
        if y_hat.dim() != 2:
            raise ValueError(f"y_hat must have shape (B, n), got {tuple(y_hat.shape)}.")
        params = self.parameters_from(errors, y_hat, gamma, delta)
        if self.solver.backend == "cvxpylayers" or not self.has_implicit:
            with profiling.stage("layer.cvxpylayers"):
                return self._generic(params)

        with profiling.stage("layer.solve"):
            solution = self.solve(params)
        needs_grad = torch.is_grad_enabled() and any(p.requires_grad for p in params)
        if not needs_grad:
            return solution["z"]
        with profiling.stage("layer.implicit"):
            z, valid = self.implicit_solution(params, solution)
        gap = (z.detach() - solution["z"]).abs().amax(dim=1)
        valid = valid & (gap <= self.solver.check_tol)
        profiling.count("layer.implicit_samples", len(valid))
        if bool(valid.all()):
            return z
        bad = (~valid).nonzero().squeeze(1)
        logger.debug(  # rates are reported per system by the runner (profile counters)
            "%s: implicit backward not valid for %d of %d samples; using cvxpylayers for them.",
            self.name,
            len(bad),
            len(valid),
        )
        profiling.count("layer.fallback_samples", len(bad))
        with profiling.stage("layer.fallback"):
            z_bad = self._generic([p[bad] for p in params])
        return z.index_put((bad,), z_bad)


# ----------------------------------------------------------------------------- registry
_REGISTRY: dict[str, type[OptimizationLayer]] = {}


def register_layer(cls: type[OptimizationLayer]) -> type[OptimizationLayer]:
    """Class decorator: make a layer available by its name (e.g. in ModelConfig)."""
    if not getattr(cls, "name", ""):
        raise ValueError(f"{cls.__name__} must define a non-empty class attribute 'name'.")
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"A layer named {cls.name!r} is already registered.")
    _REGISTRY[cls.name] = cls
    return cls


def layer_class(name: str) -> type[OptimizationLayer]:
    """The layer class registered under name."""
    try:
        return _REGISTRY[str(name)]
    except KeyError as exc:
        raise KeyError(f"Unknown layer {name!r}; registered: {sorted(_REGISTRY)}.") from exc


def registered_layers() -> list[str]:
    """Names of the registered layers."""
    return sorted(_REGISTRY)


def build_layer(
    name: str,
    n_assets: int,
    n_obs: int,
    risk: RiskMeasure | str = RiskMeasure.VARIANCE,
    solver: SolverConfig | None = None,
) -> OptimizationLayer:
    """Instantiate a registered layer."""
    return layer_class(name)(n_assets, n_obs, risk, solver)


def hellinger_max(n_obs: int) -> float:
    """Largest Hellinger distance sum_j (sqrt(p_j) - sqrt(q_j))^2 from the uniform q: 2(1 - 1/sqrt(T))."""
    return 2.0 * (1.0 - 1.0 / math.sqrt(n_obs))


def active_weights(solution: Solution, active_tol: float) -> torch.Tensor:
    """Active weights of a solution with the dual "z_dual" of z >= 0: z_i > max(dual_i, tol)."""
    z, dual = solution["z"], solution["z_dual"]
    return z > torch.clamp(dual, min=active_tol)
