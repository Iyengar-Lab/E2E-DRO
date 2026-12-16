"""Smoke tests: the package imports and the core numerical stack is available."""

import e2edro


def test_version() -> None:
    assert e2edro.__version__ == "2.0.0"


def test_numerical_stack_imports() -> None:
    import cvxpy
    import cvxpylayers.torch  # noqa: F401
    import torch

    assert "CLARABEL" in cvxpy.installed_solvers()
    assert torch.get_default_dtype() in (torch.float32, torch.float64)
