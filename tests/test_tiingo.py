"""Tests for the Tiingo token lookup and parquet cache (no network: fetch_daily is mocked)."""

from __future__ import annotations

import threading
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from e2edro.data import tiingo
from e2edro.data.tiingo import TiingoCache, TiingoError, get_token, read_dotenv


class FakeTiingo:
    """Stands in for fetch_daily; records calls and returns a deterministic price path."""

    def __init__(self, fail: set[str] | None = None) -> None:
        self.calls: list[tuple[str, str, str]] = []
        self.fail = fail or set()
        self.lock = threading.Lock()

    def __call__(
        self, ticker: str, start: str | date, end: str | date, token: str, **_: object
    ) -> pd.DataFrame:
        with self.lock:
            self.calls.append((ticker, str(start), str(end)))
        if ticker in self.fail:
            raise TiingoError(f"{ticker}: boom")
        index = pd.bdate_range(start, end, name="date")
        price = pd.Series(range(1, len(index) + 1), index=index, dtype=float)
        return pd.DataFrame({"close": price * 20, "adjClose": price})


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeTiingo:
    stub = FakeTiingo()
    monkeypatch.setattr(tiingo, "fetch_daily", stub)
    return stub


def test_dotenv_and_token_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text('# comment\nexport OTHER=1\nTIINGO_API_KEY="abc123"\n', encoding="utf-8")
    assert read_dotenv(env) == {"OTHER": "1", "TIINGO_API_KEY": "abc123"}
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    assert get_token(env) == "abc123"
    monkeypatch.setenv("TIINGO_API_KEY", "from-env")
    assert get_token(env) == "from-env"
    monkeypatch.delenv("TIINGO_API_KEY")
    with pytest.raises(TiingoError):
        get_token(tmp_path / "missing.env")


def test_cache_hit_does_not_download(tmp_path: Path, fake: FakeTiingo) -> None:
    cache = TiingoCache(root=tmp_path, token="t")
    first = cache.get(["aapl", "MSFT"], "2020-01-01", "2020-03-31")
    assert sorted(c[0] for c in fake.calls) == ["AAPL", "MSFT"]
    assert (tmp_path / "tiingo" / "daily" / "AAPL.parquet").is_file()
    again = cache.get(["AAPL", "MSFT"], "2020-02-01", "2020-02-28")
    assert len(fake.calls) == 2  # served from cache
    pd.testing.assert_frame_equal(again["AAPL"], first["AAPL"].loc["2020-02-01":"2020-02-28"])


def test_cache_only_use_needs_no_token(
    tmp_path: Path, fake: FakeTiingo, monkeypatch: pytest.MonkeyPatch
) -> None:
    TiingoCache(root=tmp_path, token="t").get(["AAPL"], "2020-01-01", "2020-01-31")
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    monkeypatch.setattr(tiingo, "get_token", lambda: pytest.fail("token requested"))
    TiingoCache(root=tmp_path).get(["AAPL"], "2020-01-01", "2020-01-31")


def test_extension_downloads_union_and_archives(tmp_path: Path, fake: FakeTiingo) -> None:
    cache = TiingoCache(root=tmp_path, token="t")
    cache.get(["AAPL"], "2020-02-01", "2020-02-28")
    out = cache.get(["AAPL"], "2020-01-01", "2020-02-15")
    assert fake.calls[-1] == ("AAPL", "2020-01-01", "2020-02-28")
    assert cache.metadata("AAPL")["start"] == "2020-01-01"
    assert out["AAPL"].index[0] == pd.Timestamp("2020-01-01")
    archived = list((tmp_path / "tiingo" / "daily" / "archive").glob("AAPL_*.parquet"))
    assert len(archived) == 1


def test_refresh_forces_download(tmp_path: Path, fake: FakeTiingo) -> None:
    cache = TiingoCache(root=tmp_path, token="t")
    cache.get(["AAPL"], "2020-01-01", "2020-01-31")
    cache.get(["AAPL"], "2020-01-01", "2020-01-31", refresh=True)
    assert len(fake.calls) == 2


def test_failures_raise_but_successes_are_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = FakeTiingo(fail={"BAD"})
    monkeypatch.setattr(tiingo, "fetch_daily", stub)
    cache = TiingoCache(root=tmp_path, token="t", max_workers=4)
    with pytest.raises(TiingoError, match="1 of 3"):
        cache.get(["AAPL", "BAD", "MSFT"], "2020-01-01", "2020-01-31")
    assert cache.covers("AAPL", "2020-01-01", "2020-01-31")
    assert cache.covers("MSFT", "2020-01-01", "2020-01-31")
    assert not cache.covers("BAD", "2020-01-01", "2020-01-31")


def test_rejects_bad_requests(tmp_path: Path, fake: FakeTiingo) -> None:
    cache = TiingoCache(root=tmp_path, token="t")
    with pytest.raises(ValueError):
        cache.get(["AAPL", "aapl"], "2020-01-01", "2020-01-31")
    with pytest.raises(ValueError):
        cache.get(["AAPL"], "2020-02-01", "2020-01-01")
