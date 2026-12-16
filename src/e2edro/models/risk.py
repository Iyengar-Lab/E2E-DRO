"""Per-scenario deviation functions R for the deviation risk measure (paper, Prop. 2.1).

The deviation risk measure of a portfolio z under scenario weights p is

    f(z, p) = min_c  sum_j p_j R(eps_j' z - c),

where eps_j are past prediction errors and c is a centering variable. The functions below return
the vector [R(r_1), ..., R(r_T)] as a CVXPY expression for a vector of centered portfolio errors r,
so every layer is built from one vectorized expression instead of T scalar constraints.
"""

from __future__ import annotations

import cvxpy as cp

from e2edro.enums import RiskMeasure


def deviation(residuals: cp.Expression, risk: RiskMeasure | str) -> cp.Expression:
    """Elementwise deviation R(r) of the centered portfolio errors.

    Args:
        residuals: CVXPY vector expression r = E z - c (one entry per scenario).
        risk: RiskMeasure.VARIANCE (R(x) = x^2) or RiskMeasure.MAD (R(x) = |x|).

    Returns:
        CVXPY vector expression of the same length as residuals.

    Raises:
        ValueError: If risk is not a known RiskMeasure.
    """
    risk = RiskMeasure(risk)
    values: cp.Expression = (
        cp.square(residuals) if risk is RiskMeasure.VARIANCE else cp.abs(residuals)
    )
    return values
