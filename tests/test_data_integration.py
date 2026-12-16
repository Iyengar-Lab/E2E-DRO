"""Checks on the real data (marked `data`).

They use the local cache in data/ and download what is missing, which needs network access and a
Tiingo token; without either they are skipped.
"""

from __future__ import annotations

import pandas as pd
import pytest
import requests

from e2edro.data import PAPER_FACTORS, PAPER_TICKERS, load_paper_data
from e2edro.data.cache import default_data_dir
from e2edro.data.tiingo import TiingoError

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def paper_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The paper's features and returns; skips when the data cannot be loaded or downloaded."""
    try:
        return load_paper_data()
    except (TiingoError, requests.RequestException) as error:
        pytest.skip(f"paper data unavailable: {error}")


def test_paper_data_matches_original_layout(
    paper_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    X, Y = paper_data
    assert X.shape == (1134, len(PAPER_FACTORS)) and Y.shape == (1134, len(PAPER_TICKERS))
    assert X.index[0] == pd.Timestamp("2000-01-07") and Y.index[-1] == pd.Timestamp("2021-10-01")
    assert (Y.index[1:] == X.index[1:] + pd.Timedelta(weeks=1)).all()


def test_assets_match_paper_cache_except_known_amzn_weeks(
    paper_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    legacy = default_data_dir() / "legacy_cache" / "asset_weekly.pkl"
    if not legacy.is_file():
        pytest.skip(
            "v1.0 data not available; extract it with "
            "git show v1.0:cache/asset_weekly.pkl > data/legacy_cache/asset_weekly.pkl"
        )
    old = pd.read_pickle(legacy)[1:]
    _, new = paper_data
    diff = new.to_numpy() - old.to_numpy()
    known = new.index.isin(pd.to_datetime(["2000-03-24", "2000-03-31"]))
    amzn = list(new.columns).index("AMZN")
    diff[known, amzn] = 0.0  # stale AMZN close on 2000-03-24 in the AlphaVantage data
    # VZ differs by 0.107 bp in the week of 2010-07-02 (Frontier spin-off adjustment rounding).
    assert abs(diff).max() < 2e-5
