"""Tests for the French data library parser."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from e2edro.data.french import (
    only_block,
    parse_french_csv,
    parse_vintage,
    read_zip_text,
    select_block,
)

SAMPLE = (
    "This file was created by CMPT_IND_RETS using the 202609 CRSP database.\r\n"
    "Missing data are indicated by -99.99 or -999.\r\n"
    "\r\n"
    "  Average Value Weighted Returns -- Daily\r\n"
    ",Food ,Beer\r\n"
    "20000103,   1.00,  -2.00\r\n"
    "20000104,   0.50, -99.99\r\n"
    "\r\n"
    "  Average Equal Weighted Returns -- Daily\r\n"
    ",Food ,Beer\r\n"
    "20000103,   3.00,   4.00\r\n"
    "\r\n"
    "Copyright 2026 Eugene F. Fama and Kenneth R. French\r\n"
)

FACTORS = (
    "This file was created using the 202609 CRSP database.\n"
    "The Tbill return is ...\n"
    "\n"
    ",Mkt-RF,SMB,HML,RF\n"
    "20000107,    1.00,   -0.50,    0.25,    0.10\n"
    "20000114,   -1.00,    0.50,   -0.25,    0.10\n"
)


def test_parses_titled_blocks_and_converts_percent() -> None:
    blocks = parse_french_csv(SAMPLE)
    assert set(blocks) == {
        "Average Value Weighted Returns -- Daily",
        "Average Equal Weighted Returns -- Daily",
    }
    vw = select_block(blocks, "Average Value Weighted Returns")
    assert list(vw.columns) == ["Food", "Beer"]
    assert vw.index[0] == pd.Timestamp("2000-01-03")
    assert vw.loc["2000-01-03", "Food"] == pytest.approx(0.01)
    assert vw.loc["2000-01-03", "Beer"] == pytest.approx(-0.02)


def test_missing_codes_become_nan() -> None:
    vw = select_block(parse_french_csv(SAMPLE), "Average Value Weighted Returns")
    assert np.isnan(vw.loc["2000-01-04", "Beer"])


def test_untitled_block_is_main() -> None:
    blocks = parse_french_csv(FACTORS)
    assert list(blocks) == ["main"]
    assert blocks["main"]["RF"].tolist() == pytest.approx([0.001, 0.001])


def test_vintage_and_zip_roundtrip() -> None:
    assert parse_vintage(SAMPLE) == "202609"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("file.csv", SAMPLE)
    assert read_zip_text(buffer.getvalue()) == SAMPLE


def test_select_block_requires_unique_match() -> None:
    with pytest.raises(KeyError):
        select_block(parse_french_csv(SAMPLE), "Average")


def test_no_blocks_raises() -> None:
    with pytest.raises(ValueError):
        parse_french_csv("just text\nno data\n")


MOMENTUM = (
    "This file was created by using the 202610 CRSP database.  It\r\n"
    "contains a momentum factor.\r\n"
    "Missing data are indicated by -99.99 or -999.\r\n"
    ",Mom   \r\n"
    "20000103,   0.50\r\n"
    "20000104,  -0.25\r\n"
)


def test_only_block_ignores_unpredictable_title() -> None:
    block = only_block(parse_french_csv(MOMENTUM))
    assert [c.strip() for c in block.columns] == ["Mom"]
    assert block.iloc[:, 0].tolist() == pytest.approx([0.005, -0.0025])
    with pytest.raises(ValueError):
        only_block(parse_french_csv(SAMPLE))
