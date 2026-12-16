"""Differentiable optimization layers and their registry.

Built-in layers: "base", "nominal", "hellinger", "tv". A new layer subclasses OptimizationLayer,
defines build_problem and parameters_from (enough to train it with the generic cvxpylayers
backward pass), optionally implicit_solution (exact, fast backward pass), and is registered with
@register_layer so that ModelConfig(layer="<name>") can use it.
"""

from e2edro.layers.core import (
    BACKENDS,
    LayerSolveError,
    OptimizationLayer,
    SolverConfig,
    build_layer,
    layer_class,
    register_layer,
    registered_layers,
)
from e2edro.layers.robust import HellingerLayer, RobustLayer, TVLayer
from e2edro.layers.standard import BaseLayer, NominalLayer, covariance_factor

__all__ = [
    "BACKENDS",
    "BaseLayer",
    "HellingerLayer",
    "LayerSolveError",
    "NominalLayer",
    "OptimizationLayer",
    "RobustLayer",
    "SolverConfig",
    "TVLayer",
    "build_layer",
    "covariance_factor",
    "layer_class",
    "register_layer",
    "registered_layers",
]
