"""Tiingo end-of-day prices: API client and per-ticker parquet cache.

Layout under the data directory (see e2edro.data.cache.default_data_dir):

    tiingo/daily/<TICKER>.parquet          daily prices (all Tiingo columns, incl. adjClose)
    tiingo/daily/<TICKER>.json             metadata: requested range, download time, rows, sha256
    tiingo/daily/archive/<TICKER>_<stamp>.* previous versions, kept when a download replaces them

The API token is read from the TIINGO_API_KEY environment variable, or from a git-ignored
`.env` file at the repository root. It is never logged or written anywhere else.

Guard rails: the cache never deletes files. A download that replaces a cached ticker first moves
the old files into the archive folder. Tiingo's adjusted prices are rescaled after every new
dividend or split, so a later download can change past adjusted levels (not returns).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import requests

from e2edro.data.cache import _find_repo_root, default_data_dir

TIINGO_DAILY_URL = "https://api.tiingo.com/tiingo/daily/{ticker}/prices"
TOKEN_ENV = "TIINGO_API_KEY"
DEFAULT_MAX_WORKERS = 8
_RETRY_STATUS = {500, 502, 503, 504}


class TiingoError(RuntimeError):
    """Raised when Tiingo returns an error or no data for a request."""


# ----------------------------------------------------------------------------- token
def read_dotenv(path: Path | str) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file (comments and blank lines ignored).

    Args:
        path: Path to the .env file.

    Returns:
        Mapping of variable names to values (surrounding quotes stripped).
    """
    values: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        values[key] = value.strip().strip("'\"")
    return values


def get_token(env_file: Path | str | None = None) -> str:
    """Return the Tiingo API token.

    Resolution order: the TIINGO_API_KEY environment variable, then TIINGO_API_KEY in
    env_file (default: <repo>/.env).

    Args:
        env_file: Optional path to a .env file.

    Returns:
        The token.

    Raises:
        TiingoError: If no token is found.
    """
    token = os.environ.get(TOKEN_ENV, "").strip()
    if token:
        return token
    if env_file is None:
        root = _find_repo_root(Path(__file__).resolve().parent)
        env_file = (root / ".env") if root is not None else Path.cwd() / ".env"
    env_file = Path(env_file)
    if env_file.is_file():
        token = read_dotenv(env_file).get(TOKEN_ENV, "").strip()
        if token:
            return token
    raise TiingoError(
        f"No Tiingo token found. Set the {TOKEN_ENV} environment variable or add "
        f"{TOKEN_ENV}=<token> to {env_file}."
    )


# ---------------------------------------------------------------------------- client
def fetch_daily(
    ticker: str,
    start: str | date,
    end: str | date,
    token: str,
    timeout: float = 30.0,
    retries: int = 2,
) -> pd.DataFrame:
    """Download daily end-of-day prices for one ticker.

    Args:
        ticker: Ticker symbol (e.g. "AAPL").
        start: First date (inclusive), "YYYY-MM-DD" or date.
        end: Last date (inclusive), "YYYY-MM-DD" or date.
        token: Tiingo API token.
        timeout: Request timeout in seconds.
        retries: Retries on server errors or dropped connections (with backoff). Rate-limit
            responses (HTTP 429) are not retried: the free tier allows 50 requests per hour.

    Returns:
        DataFrame indexed by date (tz-naive, name "date") with Tiingo's columns
        (open, high, low, close, volume, adjOpen, adjHigh, adjLow, adjClose, adjVolume,
        divCash, splitFactor).

    Raises:
        TiingoError: On an HTTP error, a rate limit, or an empty response.
    """
    url = TIINGO_DAILY_URL.format(ticker=ticker.lower())
    params = {"startDate": str(start), "endDate": str(end), "format": "json"}
    headers = {"Authorization": f"Token {token}", "Content-Type": "application/json"}
    for attempt in range(retries + 1):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == retries:
                raise TiingoError(f"{ticker}: request failed after {retries + 1} tries.") from exc
            time.sleep(2.0 * (attempt + 1))
            continue
        if response.status_code in _RETRY_STATUS and attempt < retries:
            time.sleep(2.0 * (attempt + 1))
            continue
        if response.status_code == 429:
            raise TiingoError(f"{ticker}: Tiingo rate limit reached (HTTP 429); try again later.")
        if response.status_code != 200:
            # The response body never contains the token; keep it short.
            raise TiingoError(f"{ticker}: HTTP {response.status_code}: {response.text[:200]}")
        records = response.json()
        if not isinstance(records, list) or not records:
            raise TiingoError(f"{ticker}: no data returned for {start} to {end}.")
        frame = pd.DataFrame.from_records(records)
        index = pd.to_datetime(frame.pop("date"), utc=True).dt.tz_localize(None).dt.normalize()
        frame.index = pd.DatetimeIndex(index, name="date")
        return frame.sort_index()
    raise TiingoError(f"{ticker}: request failed.")  # pragma: no cover


# ----------------------------------------------------------------------------- cache
def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TiingoCache:
    """Per-ticker parquet cache of Tiingo daily prices.

    Args:
        root: Data directory; defaults to default_data_dir(). Files go under
            <root>/tiingo/daily.
        token: Tiingo API token; resolved with get_token() when first needed.
        max_workers: Number of tickers downloaded concurrently.
    """

    def __init__(
        self,
        root: Path | str | None = None,
        token: str | None = None,
        max_workers: int = DEFAULT_MAX_WORKERS,
    ) -> None:
        base = Path(root).expanduser().resolve() if root is not None else default_data_dir()
        self.dir = base / "tiingo" / "daily"
        self.archive_dir = self.dir / "archive"
        self._token = token
        self.max_workers = max_workers

    def __repr__(self) -> str:
        return f"TiingoCache(dir={str(self.dir)!r}, max_workers={self.max_workers})"

    @property
    def token(self) -> str:
        """API token (resolved lazily, so cache-only use needs no token)."""
        if self._token is None:
            self._token = get_token()
        return self._token

    def path(self, ticker: str) -> Path:
        """Path of the cached parquet file for a ticker."""
        return self.dir / f"{ticker.upper()}.parquet"

    def metadata(self, ticker: str) -> dict | None:
        """Return the metadata recorded for a cached ticker, or None if absent."""
        meta_path = self.path(ticker).with_suffix(".json")
        if not meta_path.is_file():
            return None
        meta: dict = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta

    def covers(self, ticker: str, start: str | date, end: str | date) -> bool:
        """True if the cached download for ticker requested a range containing [start, end]."""
        meta = self.metadata(ticker)
        if meta is None or not self.path(ticker).is_file():
            return False
        return bool(meta["start"] <= str(start) and str(end) <= meta["end"])

    def _store(self, ticker: str, frame: pd.DataFrame, start: str, end: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.path(ticker)
        meta_path = path.with_suffix(".json")
        if path.is_file():
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            self.archive_dir.mkdir(parents=True, exist_ok=True)
            os.replace(path, self.archive_dir / f"{path.stem}_{stamp}.parquet")
            if meta_path.is_file():
                os.replace(meta_path, self.archive_dir / f"{path.stem}_{stamp}.json")
        tmp = path.with_name(path.name + ".tmp")
        frame.to_parquet(tmp)
        os.replace(tmp, path)
        meta = {
            "ticker": ticker.upper(),
            "source": "tiingo",
            "start": start,
            "end": end,
            "first_date": str(frame.index[0].date()),
            "last_date": str(frame.index[-1].date()),
            "rows": int(frame.shape[0]),
            "downloaded_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "sha256": _sha256_file(path),
        }
        tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
        tmp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_meta, meta_path)

    def _read(self, ticker: str) -> pd.DataFrame:
        frame = pd.read_parquet(self.path(ticker))
        frame.index = pd.DatetimeIndex(frame.index, name="date")
        return frame

    def get(
        self,
        tickers: Iterable[str],
        start: str | date,
        end: str | date,
        refresh: bool = False,
    ) -> dict[str, pd.DataFrame]:
        """Return daily prices for each ticker, downloading only what is needed.

        A ticker is downloaded when it is not cached, when its cached range does not cover
        [start, end], or when refresh is True. Downloads run concurrently (max_workers
        threads). A re-download covers the union of the cached and the requested range.

        Args:
            tickers: Ticker symbols.
            start: First date (inclusive), "YYYY-MM-DD" or date.
            end: Last date (inclusive), "YYYY-MM-DD" or date.
            refresh: If True, re-download every ticker (old files are archived).

        Returns:
            Mapping ticker -> DataFrame restricted to [start, end].

        Raises:
            TiingoError: If any download fails (successful downloads are still cached).
        """
        tickers = [t.upper() for t in tickers]
        if len(set(tickers)) != len(tickers):
            raise ValueError(f"Duplicate tickers in {tickers}.")
        start, end = str(start), str(end)
        if start > end:
            raise ValueError(f"start {start} is after end {end}.")

        to_fetch: dict[str, tuple[str, str]] = {}
        for ticker in tickers:
            if refresh or not self.covers(ticker, start, end):
                meta = self.metadata(ticker) if self.path(ticker).is_file() else None
                lo = min(start, meta["start"]) if meta else start
                hi = max(end, meta["end"]) if meta else end
                to_fetch[ticker] = (lo, hi)

        errors: dict[str, Exception] = {}
        if to_fetch:
            token = self.token
            workers = max(1, min(self.max_workers, len(to_fetch)))

            def task(item: tuple[str, tuple[str, str]]) -> tuple[str, pd.DataFrame | Exception]:
                ticker, (lo, hi) = item
                try:
                    return ticker, fetch_daily(ticker, lo, hi, token)
                except Exception as exc:  # collected and re-raised below
                    return ticker, exc

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for ticker, result in pool.map(task, to_fetch.items()):
                    if isinstance(result, Exception):
                        errors[ticker] = result
                    else:
                        self._store(ticker, result, *to_fetch[ticker])
        if errors:
            detail = "; ".join(f"{t}: {e}" for t, e in errors.items())
            raise TiingoError(f"{len(errors)} of {len(tickers)} downloads failed: {detail}")

        lo_ts, hi_ts = pd.Timestamp(start), pd.Timestamp(end)
        return {t: self._read(t).loc[lo_ts:hi_ts] for t in tickers}
