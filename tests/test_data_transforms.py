"""Tests for weekly compounding and feature/target lagging."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from e2edro.data import lag_align, to_weekly


def _daily(values: list[float], start: str = "2000-01-03") -> pd.DataFrame:
    index = pd.bdate_range(start, periods=len(values), name="date")
    return pd.DataFrame({"A": values}, index=index)


def test_to_weekly_matches_legacy_resample() -> None:
    rng = np.random.default_rng(0)
    daily = pd.DataFrame(
        rng.normal(0, 0.01, (60, 3)),
        columns=list("ABC"),
        index=pd.bdate_range("2000-01-03", periods=60, name="date"),
    )
    legacy = daily.resample("W-FRI").agg(lambda x: (x + 1).prod() - 1)
    pd.testing.assert_frame_equal(to_weekly(daily), legacy, check_freq=False, check_names=False)


def test_to_weekly_labels_friday_and_compounds() -> None:
    weekly = to_weekly(_daily([0.1, 0.1, 0.0, 0.0, 0.0, -0.5]))
    assert list(weekly.index) == [pd.Timestamp("2000-01-07"), pd.Timestamp("2000-01-14")]
    assert weekly["A"].tolist() == pytest.approx([0.21, -0.5])


def test_to_weekly_rejects_gaps_and_nan() -> None:
    gap = pd.concat([_daily([0.01] * 5), _daily([0.01] * 5, start="2000-01-17")])
    with pytest.raises(ValueError, match="no observations"):
        to_weekly(gap)
    with pytest.raises(ValueError, match="missing"):
        to_weekly(_daily([0.01, np.nan]))


def test_lag_align_pairs_t_with_t_plus_one() -> None:
    index = pd.date_range("2000-01-07", periods=4, freq="W-FRI")
    X = pd.DataFrame({"f": [1.0, 2.0, 3.0, 4.0]}, index=index)
    Y = pd.DataFrame({"y": [10.0, 20.0, 30.0, 40.0]}, index=index)
    X_l, Y_l = lag_align(X, Y)
    assert X_l["f"].tolist() == [1.0, 2.0, 3.0]
    assert Y_l["y"].tolist() == [20.0, 30.0, 40.0]
    with pytest.raises(ValueError):
        lag_align(X, Y.iloc[1:])
    with pytest.raises(ValueError):
        lag_align(X, Y, lag=0)
