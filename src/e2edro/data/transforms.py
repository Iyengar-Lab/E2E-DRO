"""Return transformations: daily-to-weekly compounding and feature/target lagging."""

from __future__ import annotations

import pandas as pd

WEEKLY_RULE = "W-FRI"


def to_weekly(daily: pd.DataFrame, rule: str = WEEKLY_RULE) -> pd.DataFrame:
    """Compound daily simple returns into calendar weeks ending on Friday.

    Same convention as the original code: ``daily.resample("W-FRI").agg(lambda x:
    (x + 1).prod() - 1)``. The week label is the Friday ending the week, even when Friday
    is a holiday.

    Args:
        daily: Daily simple returns (DatetimeIndex, no missing values).
        rule: pandas resampling rule; "W-FRI" by default.

    Returns:
        Weekly simple returns indexed by week-end date.

    Raises:
        ValueError: If daily has missing values or a week inside the sample has no
            observations (a gap in the data).
    """
    if not isinstance(daily.index, pd.DatetimeIndex):
        raise ValueError("daily must have a DatetimeIndex.")
    if daily.isna().any().any():
        bad = daily.columns[daily.isna().any()].tolist()
        raise ValueError(f"Daily returns contain missing values in columns {bad}.")
    resampled = (1.0 + daily).resample(rule)
    counts = resampled.count().iloc[:, 0]
    if (counts == 0).any():
        empty = counts.index[counts == 0]
        raise ValueError(f"{len(empty)} week(s) have no observations, e.g. {list(empty[:3])}.")
    weekly = resampled.prod() - 1.0
    weekly.index = pd.DatetimeIndex(weekly.index, name="date")
    return weekly


def lag_align(
    features: pd.DataFrame, targets: pd.DataFrame, lag: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pair features at t with targets at t + lag, as in the original code.

    The original loader returned ``X[:-1]`` and ``Y[1:]``: the features observed in week t
    predict the asset returns of week t + 1. Each output keeps its own dates.

    Args:
        features: Feature panel (e.g. factor returns).
        targets: Target panel (e.g. asset returns) with the same index as features.
        lag: Number of periods between a feature row and its target row.

    Returns:
        (features without the last lag rows, targets without the first lag rows).

    Raises:
        ValueError: If the indices differ or lag is not positive.
    """
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}.")
    if not features.index.equals(targets.index):
        raise ValueError("features and targets must share an identical index before lagging.")
    return features.iloc[:-lag], targets.iloc[lag:]
