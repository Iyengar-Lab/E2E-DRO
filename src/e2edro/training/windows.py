"""Aligned time series and the decision rows used for training, validation and testing.

All splits refer to row positions in one pair of aligned series (X, Y): row t holds the features
x_t (observed at the end of week t - 1 in calendar terms) and the asset returns y_t they predict.
A decision at row t uses the T rows t - T, ..., t - 1 for the prediction errors and the rows
t, ..., t + h - 1 for the task loss (h = look-ahead horizon). Error windows may reach into earlier
data; look-ahead windows must stay inside the block, so no block ever uses later data.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import torch

from e2edro.utils.validation import check_datetime_index, check_finite


@dataclass(frozen=True)
class SeriesData:
    """Features and targets as aligned float64 tensors.

    Args:
        X: Features, shape (N, m), with N the number of weeks in the series (1,134 for the
            paper data); row t predicts row t of Y.
        Y: Asset returns, shape (N, n).
        dates: Dates of the target rows (the period each decision is held over).
        features: Feature names.
        assets: Asset names.
    """

    X: torch.Tensor
    Y: torch.Tensor
    dates: pd.DatetimeIndex
    features: tuple[str, ...]
    assets: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.X.shape[0] != self.Y.shape[0] or self.Y.shape[0] != len(self.dates):
            raise ValueError("X, Y and dates must have the same number of rows.")
        if self.X.dtype != torch.float64 or self.Y.dtype != torch.float64:
            raise TypeError("X and Y must be float64 tensors.")

    @classmethod
    def from_frames(cls, X: pd.DataFrame, Y: pd.DataFrame) -> SeriesData:
        """Build from lagged feature and target panels (e.g. e2edro.data.load_paper_data).

        Rows are paired by position: X.iloc[t] predicts Y.iloc[t].

        Args:
            X: Feature panel (N x m).
            Y: Target panel (N x n), indexed by the target dates.

        Returns:
            SeriesData.
        """
        if len(X) != len(Y):
            raise ValueError(f"X has {len(X)} rows but Y has {len(Y)}.")
        check_datetime_index("Y", Y.index)
        check_finite("X", X)
        check_finite("Y", Y)
        return cls(
            X=torch.tensor(X.to_numpy(dtype=float)),
            Y=torch.tensor(Y.to_numpy(dtype=float)),
            dates=pd.DatetimeIndex(Y.index),
            features=tuple(map(str, X.columns)),
            assets=tuple(map(str, Y.columns)),
        )

    @property
    def n_rows(self) -> int:
        """Number of rows N."""
        return self.Y.shape[0]

    @property
    def n_features(self) -> int:
        """Number of features m."""
        return self.X.shape[1]

    @property
    def n_assets(self) -> int:
        """Number of assets n."""
        return self.Y.shape[1]

    def lookahead(self, rows: torch.Tensor, horizon: int) -> torch.Tensor:
        """Realized returns of the h periods starting at each decision row.

        Args:
            rows: Decision rows, shape (B,).
            horizon: Number of periods h.

        Returns:
            Tensor of shape (B, h, n).
        """
        return self.Y[rows.unsqueeze(1) + torch.arange(horizon)]


def decision_rows(start: int, stop: int, n_obs: int, horizon: int) -> torch.Tensor:
    """Decision rows of a block [start, stop) whose look-ahead windows stay inside the block.

    Args:
        start: First row of the block.
        stop: One past the last row of the block.
        n_obs: Number of past rows T needed for the prediction errors.
        horizon: Look-ahead periods h used by the task loss (1 for out-of-sample tests).

    Returns:
        LongTensor of rows t with max(start, T) <= t <= stop - h.

    Raises:
        ValueError: If the block holds no decision row.
    """
    first = max(start, n_obs)
    last = stop - horizon
    if last < first:
        raise ValueError(
            f"Block [{start}, {stop}) has no decision rows for T={n_obs}, horizon={horizon}."
        )
    return torch.arange(first, last + 1)


def fraction_bounds(n_rows: int, fractions: tuple[float, ...]) -> list[int]:
    """Row boundaries of consecutive blocks given as fractions of n_rows.

    Uses the original code's rule: boundary k is round(n_rows * (f_1 + ... + f_k)).

    Args:
        n_rows: Number of rows.
        fractions: Block sizes as fractions (may sum to less than one).

    Returns:
        Cumulative boundaries, one per fraction.
    """
    bounds, total = [], 0.0
    for fraction in fractions:
        total += fraction
        bounds.append(round(n_rows * round(total, 10)))
    return bounds
