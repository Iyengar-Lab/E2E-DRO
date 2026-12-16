"""High-level data loaders: asset returns from Tiingo, factor returns from the French library.

Every loader reads the local parquet cache by default. It downloads data only when the cache
is missing or does not cover the requested dates, or when ``refresh=True`` forces a new
download (previous files are archived, never deleted).

The defaults reproduce the data of Costa & Iyengar (2023): 20 U.S. stocks and 8 daily
Fama-French factors, 2000-01-01 to 2021-09-30, compounded into weeks ending on Friday, with
features lagged one week (``DataLoad.AV`` in the v1.0 code). The original paper used AlphaVantage
adjusted closes; this module uses Tiingo adjusted closes (``adjClose``).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd

from e2edro.data.cache import FrenchCache
from e2edro.data.french import only_block, parse_french_csv, read_zip_text
from e2edro.data.tiingo import TiingoCache
from e2edro.data.transforms import lag_align, to_weekly

Frequency = Literal["daily", "weekly"]

PAPER_TICKERS: tuple[str, ...] = (
    "AAPL", "MSFT", "AMZN", "C", "JPM", "BAC", "XOM", "HAL", "MCD", "WMT",
    "COST", "CAT", "LMT", "JNJ", "PFE", "DIS", "VZ", "T", "ED", "NEM",
)  # fmt: skip
PAPER_FACTORS: tuple[str, ...] = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev", "LT_Rev")
PAPER_START = "2000-01-01"
PAPER_END = "2021-09-30"

# Lookback before `start` so the first daily return in the sample has a previous close.
_PRICE_LOOKBACK_DAYS = 14
_FACTOR_KEYS = ("ff5_daily", "mom_daily", "st_rev_daily", "lt_rev_daily")
_FACTOR_FRAME = "factors8_daily"


def load_asset_prices(
    tickers: Sequence[str] = PAPER_TICKERS,
    start: str | date = PAPER_START,
    end: str | date = PAPER_END,
    field: str = "adjClose",
    refresh: bool = False,
    data_dir: Path | str | None = None,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Daily prices from Tiingo, one column per ticker.

    Args:
        tickers: Ticker symbols; the column order of the result.
        start: First date (inclusive).
        end: Last date (inclusive).
        field: Tiingo column to return; "adjClose" (split- and dividend-adjusted) by default.
        refresh: If True, download again even when the cache covers the dates.
        data_dir: Data directory; defaults to <repo>/data or E2EDRO_DATA_DIR.
        max_workers: Tickers downloaded concurrently.

    Returns:
        DataFrame (date x tickers). Dates missing for some tickers are NaN.
    """
    cache = TiingoCache(root=data_dir, max_workers=max_workers)
    frames = cache.get(tickers, start, end, refresh=refresh)
    prices = pd.concat({t: f[field] for t, f in frames.items()}, axis=1)
    prices.columns = [t.upper() for t in tickers]
    return prices.sort_index()


_OHLCV_FIELDS = {
    True: ("adjOpen", "adjHigh", "adjLow", "adjClose", "adjVolume"),
    False: ("open", "high", "low", "close", "volume"),
}


def load_asset_ohlcv(
    tickers: Sequence[str] = PAPER_TICKERS,
    start: str | date = PAPER_START,
    end: str | date = PAPER_END,
    adjusted: bool = True,
    refresh: bool = False,
    data_dir: Path | str | None = None,
    max_workers: int = 8,
) -> dict[str, pd.DataFrame]:
    """Daily open, high, low, close and volume panels from Tiingo.

    Args:
        tickers: Ticker symbols; the column order of every panel.
        start: First date (inclusive).
        end: Last date (inclusive).
        adjusted: If True, split- and dividend-adjusted prices and split-adjusted volume.
        refresh: If True, download again even when the cache covers the dates.
        data_dir: Data directory; defaults to <repo>/data or E2EDRO_DATA_DIR.
        max_workers: Tickers downloaded concurrently.

    Returns:
        Mapping "open", "high", "low", "close", "volume" -> DataFrame (date x tickers).
    """
    cache = TiingoCache(root=data_dir, max_workers=max_workers)
    frames = cache.get(tickers, start, end, refresh=refresh)
    names = ("open", "high", "low", "close", "volume")
    columns = [t.upper() for t in tickers]
    panels = {}
    for name, source in zip(names, _OHLCV_FIELDS[adjusted], strict=True):
        panel = pd.concat({t: f[source] for t, f in frames.items()}, axis=1)
        panel.columns = columns
        panels[name] = panel.sort_index()
    return panels


def load_asset_returns(
    tickers: Sequence[str] = PAPER_TICKERS,
    start: str | date = PAPER_START,
    end: str | date = PAPER_END,
    frequency: Frequency = "weekly",
    refresh: bool = False,
    data_dir: Path | str | None = None,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Simple returns from Tiingo adjusted closes.

    Mirrors the original code: daily percentage changes of adjusted closes, restricted to
    [start, end], then compounded into weeks ending on Friday.

    Args:
        tickers: Ticker symbols.
        start: First return date (inclusive).
        end: Last return date (inclusive).
        frequency: "weekly" (default) or "daily".
        refresh: If True, download prices again.
        data_dir: Data directory; defaults to <repo>/data or E2EDRO_DATA_DIR.
        max_workers: Tickers downloaded concurrently.

    Returns:
        DataFrame (date x tickers) of simple returns in decimals.

    Raises:
        ValueError: If a ticker has missing prices inside the sample.
    """
    lookback = (pd.Timestamp(start) - pd.Timedelta(days=_PRICE_LOOKBACK_DAYS)).date()
    prices = load_asset_prices(
        tickers, lookback, end, refresh=refresh, data_dir=data_dir, max_workers=max_workers
    )
    daily = prices.pct_change(fill_method=None).loc[pd.Timestamp(start) : pd.Timestamp(end)]
    if daily.isna().any().any():
        bad = daily.columns[daily.isna().any()].tolist()
        raise ValueError(f"Missing prices inside the sample for {bad}.")
    return to_weekly(daily) if frequency == "weekly" else daily


def load_factor_returns(
    start: str | date = PAPER_START,
    end: str | date = PAPER_END,
    frequency: Frequency = "weekly",
    refresh: bool = False,
    data_dir: Path | str | None = None,
) -> pd.DataFrame:
    """The paper's 8 Fama-French factors from the French data library, in decimals.

    Columns: Mkt-RF, SMB, HML, RMW, CMA (5-factor 2x3 file), Mom, ST_Rev, LT_Rev. Daily
    files are combined and cached as parquet, then restricted to [start, end] and, for
    weekly data, compounded into weeks ending on Friday (as in the original code).

    Args:
        start: First date (inclusive).
        end: Last date (inclusive).
        frequency: "weekly" (default) or "daily".
        refresh: If True, download the French files again (old versions are archived).
        data_dir: Data directory; defaults to <repo>/data or E2EDRO_DATA_DIR.

    Returns:
        DataFrame (date x factors).

    Raises:
        ValueError: If the factor files lack expected columns or have missing values.
    """
    cache = FrenchCache(root=data_dir)
    raw = {key: cache.get_raw(key, refresh=refresh) for key in _FACTOR_KEYS}
    sources = {key: str((cache.raw_metadata(key) or {}).get("sha256", "")) for key in _FACTOR_KEYS}
    daily = cache.load_frame(_FACTOR_FRAME, sources)
    if daily is None:
        parts = []
        for key in _FACTOR_KEYS:
            block = only_block(parse_french_csv(read_zip_text(raw[key])))
            block.columns = [c.strip() for c in block.columns]
            parts.append(block)
        combined = pd.concat(parts, axis=1, join="inner")
        combined = combined.rename(columns={"MOM": "Mom", "ST_REV": "ST_Rev", "LT_REV": "LT_Rev"})
        missing = [c for c in PAPER_FACTORS if c not in combined.columns]
        if missing:
            raise ValueError(
                f"Factor files lack columns {missing}; found {list(combined.columns)}."
            )
        daily = combined[list(PAPER_FACTORS)]
        cache.save_frame(_FACTOR_FRAME, daily, sources)
    daily = daily.loc[pd.Timestamp(start) : pd.Timestamp(end)]
    if daily.isna().any().any():
        raise ValueError("Factor returns contain missing values inside the sample.")
    return to_weekly(daily) if frequency == "weekly" else daily


def load_paper_data(
    tickers: Sequence[str] = PAPER_TICKERS,
    start: str | date = PAPER_START,
    end: str | date = PAPER_END,
    refresh: bool = False,
    data_dir: Path | str | None = None,
    max_workers: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weekly features and targets as used in the paper's experiments.

    Features (factor returns) of week t are paired with asset returns of week t + 1,
    as in the original ``DataLoad.AV``: ``X[:-1]`` and ``Y[1:]``.

    Args:
        tickers: Ticker symbols.
        start: First date (inclusive).
        end: Last date (inclusive).
        refresh: If True, download all data again.
        data_dir: Data directory; defaults to <repo>/data or E2EDRO_DATA_DIR.
        max_workers: Tickers downloaded concurrently.

    Returns:
        (X, Y): weekly factor returns (date x 8) and lagged weekly asset returns
        (date x tickers), with equal numbers of rows.
    """
    X = load_factor_returns(start, end, "weekly", refresh=refresh, data_dir=data_dir)
    Y = load_asset_returns(
        tickers, start, end, "weekly", refresh=refresh, data_dir=data_dir, max_workers=max_workers
    )
    return lag_align(X, Y, lag=1)
