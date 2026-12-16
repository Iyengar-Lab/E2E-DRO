"""Download and parse files from Kenneth R. French's data library.

Ported from the DRRP project (drrp.data.french); only the dataset list differs.

The library distributes zipped CSV files whose layout is: free-text description lines,
then one or more data blocks. Each block has an optional title line (e.g.
"Average Value Weighted Returns -- Daily"), a header row starting with a comma, and
rows "YYYYMMDD, v1, v2, ..." in percent. Missing values are coded -99.99 or -999.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests

FRENCH_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
MISSING_CODES = (-99.99, -999.0)

_DATA_ROW = re.compile(r"^\s*(\d{8}|\d{6}|\d{4})\s*,")
_VINTAGE = re.compile(r"(\d{6})\s+CRSP database")


@dataclass(frozen=True)
class FrenchDataset:
    """A downloadable file in the French data library.

    Args:
        key: Short identifier used by the cache (e.g. "ff5_daily").
        zip_name: File name on the library's FTP page.
        description: Human-readable description.
    """

    key: str
    zip_name: str
    description: str

    @property
    def url(self) -> str:
        """Full download URL."""
        return FRENCH_BASE_URL + self.zip_name


DATASETS: dict[str, FrenchDataset] = {
    d.key: d
    for d in (
        FrenchDataset(
            "ff5_daily",
            "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
            "Fama-French 5 factors (2x3) + RF, daily",
        ),
        FrenchDataset("mom_daily", "F-F_Momentum_Factor_daily_CSV.zip", "Momentum factor, daily"),
        FrenchDataset(
            "st_rev_daily",
            "F-F_ST_Reversal_Factor_daily_CSV.zip",
            "Short-term reversal factor, daily",
        ),
        FrenchDataset(
            "lt_rev_daily",
            "F-F_LT_Reversal_Factor_daily_CSV.zip",
            "Long-term reversal factor, daily",
        ),
    )
}


def get_dataset(key: str) -> FrenchDataset:
    """Look up a dataset definition by key.

    Args:
        key: Dataset key, one of DATASETS.

    Returns:
        The matching FrenchDataset.

    Raises:
        KeyError: If the key is unknown.
    """
    try:
        return DATASETS[key]
    except KeyError as exc:
        raise KeyError(f"Unknown French dataset {key!r}; available: {sorted(DATASETS)}") from exc


def download_zip(dataset: FrenchDataset, timeout: float = 60.0) -> bytes:
    """Download a zip file from the French data library.

    Args:
        dataset: Dataset to download.
        timeout: Request timeout in seconds.

    Returns:
        Raw bytes of the zip file.

    Raises:
        requests.HTTPError: On a non-2xx response.
        ValueError: If the payload is not a valid zip archive.
    """
    response = requests.get(dataset.url, timeout=timeout)
    response.raise_for_status()
    payload = response.content
    if not zipfile.is_zipfile(io.BytesIO(payload)):
        raise ValueError(f"Download from {dataset.url} is not a zip archive.")
    return payload


def read_zip_text(payload: bytes) -> str:
    """Return the text of the single CSV member inside a French zip archive.

    Args:
        payload: Raw zip bytes.

    Returns:
        Decoded CSV text.

    Raises:
        ValueError: If the archive does not contain exactly one file.
    """
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = [m for m in archive.namelist() if not m.endswith("/")]
        if len(members) != 1:
            raise ValueError(f"Expected one file in archive, found {members}.")
        raw = archive.read(members[0])
    return raw.decode("latin-1")


def parse_vintage(text: str) -> str | None:
    """Extract the CRSP vintage (YYYYMM) from a French file header, if present.

    Args:
        text: Full CSV text.

    Returns:
        Vintage string such as "202609", or None if not found.
    """
    match = _VINTAGE.search(text[:2000])
    return match.group(1) if match else None


def _parse_dates(labels: list[str]) -> pd.DatetimeIndex:
    """Convert French date labels (YYYYMMDD, YYYYMM or YYYY) to a DatetimeIndex."""
    lengths = {len(s) for s in labels}
    if len(lengths) != 1:
        raise ValueError(f"Mixed date formats in block: lengths {sorted(lengths)}.")
    fmt = {8: "%Y%m%d", 6: "%Y%m", 4: "%Y"}[lengths.pop()]
    return pd.DatetimeIndex(pd.to_datetime(labels, format=fmt), name="date")


def parse_french_csv(text: str) -> dict[str, pd.DataFrame]:
    """Parse all data blocks of a French CSV file.

    Values are converted from percent to decimal returns, and missing-value codes
    (-99.99, -999) become NaN.

    Args:
        text: Full CSV text (CRLF or LF line endings).

    Returns:
        Mapping from block title to DataFrame (DatetimeIndex, columns from the header).
        A block without a title line directly above its header is keyed "main".

    Raises:
        ValueError: If no data block is found or a block is malformed.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: dict[str, pd.DataFrame] = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.startswith(","):
            i += 1
            continue
        previous = lines[i - 1].strip() if i > 0 else ""
        title = previous if previous and not _DATA_ROW.match(previous) else "main"
        columns = [c.strip() for c in line.split(",")[1:]]
        if columns and columns[-1] == "":
            columns = columns[:-1]
        labels: list[str] = []
        rows: list[list[float]] = []
        i += 1
        while i < len(lines) and _DATA_ROW.match(lines[i]):
            fields = [f.strip() for f in lines[i].split(",")]
            values = fields[1 : 1 + len(columns)]
            if len(values) != len(columns):
                raise ValueError(f"Row {i + 1} has {len(values)} values, expected {len(columns)}.")
            labels.append(fields[0])
            rows.append([float(v) for v in values])
            i += 1
        if not rows:
            continue
        frame = pd.DataFrame(np.array(rows), index=_parse_dates(labels), columns=columns)
        frame = frame.mask(frame.isin(MISSING_CODES)) / 100.0
        key = title
        suffix = 2
        while key in blocks:
            key = f"{title} ({suffix})"
            suffix += 1
        blocks[key] = frame
    if not blocks:
        raise ValueError("No data blocks found in French CSV text.")
    return blocks


def select_block(blocks: dict[str, pd.DataFrame], prefix: str) -> pd.DataFrame:
    """Return the unique block whose title starts with prefix.

    Args:
        blocks: Output of parse_french_csv.
        prefix: Title prefix, e.g. "Average Value Weighted Returns".

    Returns:
        The matching DataFrame.

    Raises:
        KeyError: If zero or several blocks match.
    """
    matches = [k for k in blocks if k.startswith(prefix)]
    if len(matches) != 1:
        raise KeyError(f"Expected one block starting with {prefix!r}, found {matches}.")
    return blocks[matches[0]]


def only_block(blocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the single data block of a file that holds exactly one.

    Factor files such as the momentum file put free text directly above the header row,
    so the block key is not predictable; this helper does not depend on it.

    Args:
        blocks: Output of parse_french_csv.

    Returns:
        The only DataFrame in blocks.

    Raises:
        ValueError: If blocks does not contain exactly one block.
    """
    if len(blocks) != 1:
        raise ValueError(f"Expected one data block, found {list(blocks)}.")
    return next(iter(blocks.values()))
