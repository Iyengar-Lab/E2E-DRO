"""Local, append-only cache for French data library downloads and processed data frames.

Ported from the DRRP project (drrp.data.cache); only the names and the data-dir variable differ.

Layout under the cache root (default: <repo>/data, overridable via E2EDRO_DATA_DIR):

    french/raw/<zip_name>          raw download, never modified in place
    french/raw/<zip_name>.json     metadata: url, download time, sha256, CRSP vintage
    french/raw/archive/<v>_<zip>   previous downloads, kept when a refresh changes the file
    french/processed/<name>.parquet processed frame
    french/processed/<name>.json   metadata: creation time, source checksums, shape

Guard rails: the cache never deletes files. A refresh that changes a raw file first
moves the old copy into raw/archive/. Processed frames are rebuilt automatically when
the checksum of any source file differs from the one recorded at creation time.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd

from e2edro.data.french import (
    FrenchDataset,
    download_zip,
    get_dataset,
    parse_vintage,
    read_zip_text,
)

FrameFormat = Literal["parquet", "csv"]


def _find_repo_root(start: Path) -> Path | None:
    """Return the first parent directory containing pyproject.toml, if any."""
    for parent in (start, *start.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    return None


def default_data_dir() -> Path:
    """Return the default cache directory.

    Resolution order: the E2EDRO_DATA_DIR environment variable, then <repo>/data (the
    repository containing this package), then ./data.

    Returns:
        Path to the cache root (not created by this function).
    """
    env = os.environ.get("E2EDRO_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    root = _find_repo_root(Path(__file__).resolve().parent)
    return (root / "data") if root is not None else (Path.cwd() / "data")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write bytes to path via a temporary file and an atomic rename."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, data: dict) -> None:
    _atomic_write_bytes(path, json.dumps(data, indent=2, sort_keys=True).encode("utf-8"))


class FrenchCache:
    """Append-only local cache for French data library files and processed frames.

    Args:
        root: Data directory; defaults to default_data_dir(). Files go under <root>/french.
        frame_format: Storage format for processed frames ("parquet" or "csv").
    """

    def __init__(
        self, root: Path | str | None = None, frame_format: FrameFormat = "parquet"
    ) -> None:
        if frame_format not in ("parquet", "csv"):
            raise ValueError(f"frame_format must be 'parquet' or 'csv', got {frame_format!r}.")
        base = Path(root).expanduser().resolve() if root is not None else default_data_dir()
        self.root = base / "french"
        self.frame_format = frame_format
        self.raw_dir = self.root / "raw"
        self.archive_dir = self.raw_dir / "archive"
        self.processed_dir = self.root / "processed"

    def __repr__(self) -> str:
        return f"FrenchCache(root={str(self.root)!r}, frame_format={self.frame_format!r})"

    # ------------------------------------------------------------------ raw files
    def raw_path(self, dataset: FrenchDataset) -> Path:
        """Path of the cached raw zip for a dataset."""
        return self.raw_dir / dataset.zip_name

    def raw_metadata(self, key: str) -> dict | None:
        """Return the metadata recorded for a cached raw file, or None if absent.

        Args:
            key: Dataset key (see e2edro.data.french.DATASETS).
        """
        meta_path = self.raw_path(get_dataset(key)).with_suffix(".zip.json")
        if not meta_path.is_file():
            return None
        meta: dict = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta

    def get_raw(self, key: str, refresh: bool = False) -> bytes:
        """Return the raw zip bytes for a dataset, downloading only when needed.

        Args:
            key: Dataset key (see e2edro.data.french.DATASETS).
            refresh: If True, re-download even when a cached copy exists. If the new
                file differs, the old one is archived (never deleted).

        Returns:
            Raw zip bytes.

        Raises:
            ValueError: If a cached file fails its recorded checksum.
        """
        dataset = get_dataset(key)
        path = self.raw_path(dataset)
        meta_path = path.with_suffix(".zip.json")

        if path.is_file() and not refresh:
            payload = path.read_bytes()
            meta = self.raw_metadata(key)
            if meta is not None and meta.get("sha256") != _sha256(payload):
                raise ValueError(
                    f"Cached file {path} does not match its recorded checksum; "
                    "inspect it manually or refresh the cache."
                )
            return payload

        payload = download_zip(dataset)
        digest = _sha256(payload)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        if path.is_file():
            old = path.read_bytes()
            if _sha256(old) == digest:
                return old
            old_meta = self.raw_metadata(key) or {}
            vintage = old_meta.get("crsp_vintage") or "unknown"
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            self.archive_dir.mkdir(parents=True, exist_ok=True)
            archived = self.archive_dir / f"{vintage}_{stamp}_{dataset.zip_name}"
            os.replace(path, archived)
            if meta_path.is_file():
                os.replace(meta_path, archived.with_suffix(".zip.json"))

        _atomic_write_bytes(path, payload)
        _atomic_write_json(
            meta_path,
            {
                "dataset": dataset.key,
                "url": dataset.url,
                "downloaded_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "sha256": digest,
                "bytes": len(payload),
                "crsp_vintage": parse_vintage(read_zip_text(payload)),
            },
        )
        return payload

    # ------------------------------------------------------------ processed frames
    def _frame_path(self, name: str) -> Path:
        return self.processed_dir / f"{name}.{self.frame_format}"

    def save_frame(self, name: str, frame: pd.DataFrame, sources: dict[str, str]) -> Path:
        """Save a processed frame together with the checksums of its sources.

        Args:
            name: Frame name (file stem).
            frame: DataFrame with a DatetimeIndex.
            sources: Mapping dataset key -> sha256 of the raw file used.

        Returns:
            Path of the written frame.
        """
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        path = self._frame_path(name)
        tmp = path.with_name(path.name + ".tmp")
        if self.frame_format == "parquet":
            frame.to_parquet(tmp)
        else:
            frame.to_csv(tmp, index_label="date", float_format="%.10g")
        os.replace(tmp, path)
        _atomic_write_json(
            path.with_suffix(".json"),
            {
                "name": name,
                "format": self.frame_format,
                "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "sources": sources,
                "rows": int(frame.shape[0]),
                "columns": list(map(str, frame.columns)),
                "start": str(frame.index[0].date()),
                "end": str(frame.index[-1].date()),
            },
        )
        return path

    def load_frame(self, name: str, sources: dict[str, str]) -> pd.DataFrame | None:
        """Load a processed frame if it exists and was built from the given sources.

        Args:
            name: Frame name (file stem).
            sources: Mapping dataset key -> sha256 expected for each source.

        Returns:
            The cached DataFrame, or None if missing or stale.
        """
        path = self._frame_path(name)
        meta_path = path.with_suffix(".json")
        if not (path.is_file() and meta_path.is_file()):
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("sources") != sources:
            return None
        if self.frame_format == "parquet":
            frame = pd.read_parquet(path)
        else:
            frame = pd.read_csv(path, index_col="date", parse_dates=["date"])
        frame.index = pd.DatetimeIndex(frame.index, name="date")
        return frame
