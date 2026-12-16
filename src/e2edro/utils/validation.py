"""Input validation helpers shared across the package.

All helpers raise informative exceptions instead of silently coercing inputs, so that
data or modelling errors surface at the point where they occur.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def check_index(name: str, expected: pd.Index, actual: pd.Index) -> None:
    """Raise ValueError if actual index does not match expected (order-insensitive).

    Args:
        name: Label used in the error message to identify the object being checked.
        expected: The expected index.
        actual: The actual index to validate.

    Raises:
        ValueError: If the two indices differ, reporting missing and extra elements.
    """
    if set(expected) == set(actual) and len(expected) == len(actual):
        return
    missing = set(expected) - set(actual)
    extra = set(actual) - set(expected)
    parts = []
    if missing:
        parts.append(f"missing: {sorted(map(str, missing))}")
    if extra:
        parts.append(f"extra: {sorted(map(str, extra))}")
    if not parts:
        parts.append("duplicate labels")
    raise ValueError(f"{name} index mismatch — {', '.join(parts)}")


def is_symmetric(matrix: np.ndarray, tol: float = 1e-10) -> bool:
    """Return True if a square matrix is symmetric within a relative tolerance.

    Args:
        matrix: Square matrix to check.
        tol: Tolerance relative to the largest absolute entry.

    Returns:
        True if max |A - A'| <= tol * max(1, max |A|).
    """
    scale = max(1.0, float(np.max(np.abs(matrix))))
    return bool(np.max(np.abs(matrix - matrix.T)) <= tol * scale)


def is_psd(matrix: np.ndarray, tol: float = 1e-10) -> bool:
    """Return True if a symmetric matrix is positive semi-definite within tolerance.

    Args:
        matrix: Square symmetric matrix to check.
        tol: Eigenvalue tolerance relative to the largest eigenvalue magnitude;
            eigenvalues above -tol * scale are treated as non-negative.

    Returns:
        True if all eigenvalues are >= -tol * max(1, |lambda_max|), False otherwise.
    """
    eigvals = np.linalg.eigvalsh(matrix)
    scale = max(1.0, float(np.max(np.abs(eigvals))))
    return bool(np.all(eigvals >= -tol * scale))


def check_finite(name: str, data: pd.DataFrame | pd.Series | np.ndarray) -> None:
    """Raise ValueError if the input contains NaN or infinite values.

    Args:
        name: Label used in the error message.
        data: Numeric data to validate.

    Raises:
        ValueError: If any entry is NaN or +/-inf.
    """
    values = np.asarray(data, dtype=float)
    bad = ~np.isfinite(values)
    if bad.any():
        raise ValueError(f"{name} contains {int(bad.sum())} non-finite value(s).")


def check_simplex(name: str, weights: pd.Series, tol: float = 1e-8) -> None:
    """Raise ValueError if weights are not a long-only, fully invested portfolio.

    Args:
        name: Label used in the error message.
        weights: Portfolio weights indexed by asset.
        tol: Tolerance on non-negativity and on the budget constraint.

    Raises:
        ValueError: If weights are non-finite, have entries below -tol, or do not sum
            to one within tol.
    """
    check_finite(name, weights)
    if (weights < -tol).any():
        raise ValueError(f"{name} has negative weights (min = {weights.min():.3e}).")
    total = float(weights.sum())
    if abs(total - 1.0) > tol:
        raise ValueError(f"{name} does not sum to one (sum = {total:.12f}).")


def check_datetime_index(name: str, index: pd.Index) -> None:
    """Raise ValueError unless index is a sorted, unique DatetimeIndex.

    Args:
        name: Label used in the error message.
        index: Index to validate.

    Raises:
        TypeError: If index is not a DatetimeIndex.
        ValueError: If index is unsorted or has duplicates.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(f"{name} must have a DatetimeIndex, got {type(index).__name__}.")
    if not index.is_monotonic_increasing:
        raise ValueError(f"{name} index is not sorted in increasing order.")
    if index.has_duplicates:
        raise ValueError(f"{name} index has duplicate timestamps.")
