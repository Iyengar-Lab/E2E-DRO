"""The end-to-end model: prediction layer, decision layer, and the parameters gamma and delta.

For a decision date t, the model predicts y_hat_t = g_theta(x_t), forms the past prediction errors
eps_j = y_j - g_theta(x_j) for j = t - T, ..., t - 1, and solves the decision layer for z_t. Inputs
are whole time series (X, Y) plus a batch of decision indices; predictions are computed once for
the rows the batch needs and the error windows are gathered by indexing, so a batch of B dates
costs one predictor pass and one batched solve.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from e2edro import profiling
from e2edro.enums import LayerType, PredictorType, RiskMeasure
from e2edro.layers import OptimizationLayer, SolverConfig, layer_class
from e2edro.models.predictors import LinearPredictor, build_predictor


@dataclass(frozen=True)
class ModelConfig:
    """Configuration of an end-to-end model.

    Args:
        layer: Name of a registered optimization layer (e.g. LayerType.HELLINGER or "hellinger").
        risk: Deviation function R of the risk measure.
        predictor: Prediction layer architecture.
        n_obs: Number of past prediction errors T per decision (104 weeks in the paper).
        learn_theta: Whether the prediction layer is trained.
        learn_gamma: Whether gamma is trained (ignored by the base layer).
        learn_delta: Whether delta is trained (robust layers only).
        ols_init: Whether a linear predictor starts from the OLS fit on the training data
            (paper, Experiments 1-4); otherwise it keeps its random initial weights (Exp. 5).
        gamma_init: Initial gamma; None samples it uniformly from gamma_range.
        delta_init: Initial delta; None samples it uniformly from delta_range * delta_max.
        gamma_range: Sampling interval of gamma (paper, Appendix 5: [0.02, 0.10]).
        delta_range: Sampling interval of delta as fractions of delta_max ([0.05, 0.25]).
        param_floor: Lower bound applied to gamma and delta after every update.
        delta_cap: Upper bound applied to delta after every update, as a fraction of delta_max
            (robust layers). At delta_max the ambiguity set holds every distribution and the
            problem degenerates; None leaves delta unbounded above (the paper's setup).
        seed: Seed of the torch generator used for gamma, delta and the predictor's weights.
        solver: Solver options of the decision layer.
    """

    layer: str = LayerType.HELLINGER
    risk: RiskMeasure = RiskMeasure.VARIANCE
    predictor: PredictorType = PredictorType.LINEAR
    n_obs: int = 104
    learn_theta: bool = True
    learn_gamma: bool = True
    learn_delta: bool = True
    ols_init: bool = True
    gamma_init: float | None = None
    delta_init: float | None = None
    gamma_range: tuple[float, float] = (0.02, 0.10)
    delta_range: tuple[float, float] = (0.05, 0.25)
    param_floor: float = 1e-4
    delta_cap: float | None = 0.95
    seed: int = 1000
    solver: SolverConfig = field(default_factory=SolverConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "layer", layer_class(self.layer).name)  # validates the name
        object.__setattr__(self, "risk", RiskMeasure(self.risk))
        object.__setattr__(self, "predictor", PredictorType(self.predictor))
        if self.n_obs < 2:
            raise ValueError(f"n_obs must be >= 2, got {self.n_obs}.")
        for name in ("gamma_range", "delta_range"):
            lo, hi = getattr(self, name)
            if not 0 < lo <= hi:
                raise ValueError(f"{name} must satisfy 0 < low <= high, got {(lo, hi)}.")
        if self.param_floor <= 0:
            raise ValueError("param_floor must be positive.")
        if self.delta_cap is not None and not 0 < self.delta_cap < 1:
            raise ValueError(f"delta_cap must lie in (0, 1), got {self.delta_cap}.")

    @property
    def layer_class(self) -> type[OptimizationLayer]:
        """The registered layer class."""
        return layer_class(self.layer)

    @property
    def is_robust(self) -> bool:
        """True if the layer has an ambiguity-size parameter delta."""
        return self.layer_class.is_robust

    @property
    def delta_bounds(self) -> tuple[float, float]:
        """(lower, upper) bounds of delta: param_floor and delta_cap * delta_max.

        The upper bound is inf without a cap or for layers without delta.
        """
        if self.delta_cap is None or not self.is_robust:
            return self.param_floor, float("inf")
        return self.param_floor, self.delta_cap * self.layer_class.delta_max(self.n_obs)

    @property
    def uses_risk(self) -> bool:
        """True if the layer uses the prediction errors and gamma."""
        return self.layer_class.uses_risk


class E2EModel(nn.Module):
    """End-to-end portfolio model (paper, Figure 1 and Algorithm 1).

    Args:
        config: Model configuration.
        n_features: Number of features m.
        n_assets: Number of assets n.
    """

    def __init__(self, config: ModelConfig, n_features: int, n_assets: int) -> None:
        super().__init__()
        self.config = config
        self.n_features = n_features
        self.n_assets = n_assets

        # Same draw order as the original code: gamma, then delta, then the predictor weights.
        generator_state = torch.random.get_rng_state()
        torch.manual_seed(config.seed)
        gamma0 = torch.empty(1).uniform_(*config.gamma_range).item()
        if config.is_robust:
            d_max = config.layer_class.delta_max(config.n_obs)
            lo, hi = (frac * d_max for frac in config.delta_range)
            delta0 = torch.empty(1).uniform_(lo, hi).item()
        self.predictor = build_predictor(config.predictor, n_features, n_assets)
        torch.random.set_rng_state(generator_state)

        if config.gamma_init is not None:
            gamma0 = config.gamma_init
        self.gamma = nn.Parameter(
            torch.tensor(gamma0, dtype=torch.float64),
            requires_grad=config.learn_gamma and config.uses_risk,
        )
        if config.is_robust:
            if config.delta_init is not None:
                delta0 = config.delta_init
            lo, hi = config.delta_bounds
            if not lo <= delta0 <= hi:
                raise ValueError(f"Initial delta {delta0} lies outside its bounds [{lo}, {hi}].")
            self.delta: nn.Parameter | None = nn.Parameter(
                torch.tensor(delta0, dtype=torch.float64), requires_grad=config.learn_delta
            )
        else:
            self.delta = None
        self.predictor.requires_grad_(config.learn_theta)
        self.decision = config.layer_class(n_assets, config.n_obs, config.risk, config.solver)
        # Snapshot of the parameters only: the layer's buffers are fixed problem data.
        self._initial_state = {k: v.detach().clone() for k, v in self.named_parameters()}

    @property
    def is_trainable(self) -> bool:
        """True if any parameter is trained."""
        return any(p.requires_grad for p in self.parameters())

    @torch.no_grad()
    def reset(self) -> None:
        """Restore gamma, delta and the predictor to their initial values."""
        for name, param in self.named_parameters():
            param.copy_(self._initial_state[name])

    @torch.no_grad()
    def initialize(self, X: torch.Tensor, Y: torch.Tensor) -> None:
        """Reset the model and, if configured, set a linear predictor's weights to the OLS fit.

        This is the initialization used before every training run in the paper (Section 3.2).

        Args:
            X: Training features, shape (N_train, m), one row per training week.
            Y: Training targets, shape (N_train, n).
        """
        self.reset()
        if self.config.ols_init and isinstance(self.predictor, LinearPredictor):
            self.predictor.fit_ols(X, Y)

    @torch.no_grad()
    def project(self) -> None:
        """Clamp gamma to [param_floor, inf) and delta to delta_bounds (after each update).

        Each clamp that changes a value is counted in the profiler (param.gamma_floor,
        param.delta_floor, param.delta_cap; param.updates counts the calls), so the runner can
        warn when a bound was active.
        """
        profiling.count("param.updates")
        if float(self.gamma) < self.config.param_floor:
            profiling.count("param.gamma_floor")
            self.gamma.clamp_(min=self.config.param_floor)
        if self.delta is not None:
            lo, hi = self.config.delta_bounds
            if float(self.delta) < lo:
                profiling.count("param.delta_floor")
            elif float(self.delta) > hi:
                profiling.count("param.delta_cap")
            self.delta.clamp_(min=lo, max=hi)

    def forward(
        self, X: torch.Tensor, Y: torch.Tensor, index: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict and optimize for a batch of decision dates.

        Args:
            X: Features of the whole series, shape (N, m), with N the number of weeks in the
                series (not the window length T); row t is observed before y_t.
            Y: Realized returns of the whole series, shape (N, n).
            index: Decision rows t, shape (B,), each with t >= T.

        Returns:
            (z, y_hat): portfolios (B, n) and predictions (B, n).
        """
        T = self.config.n_obs
        lo = int(index.min()) - T
        if lo < 0:
            raise ValueError(f"Decision rows need {T} earlier rows; got min index {lo + T}.")
        hi = int(index.max()) + 1
        with profiling.stage("predictor"):
            y_hat_all = self.predictor(X[lo:hi])
            rows = (index - lo).unsqueeze(1) + torch.arange(-T, 0)
            errors = Y[lo:hi][rows] - y_hat_all[rows]
            y_hat = y_hat_all[index - lo]
        z = self.decision(errors, y_hat, self.gamma, self.delta)
        return z, y_hat
