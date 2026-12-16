"""Shared fixtures: small synthetic problems that solve in milliseconds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from e2edro.data.synthetic import SyntheticConfig, generate_synthetic
from e2edro.training.windows import SeriesData

REFERENCE = Path(__file__).resolve().parents[1] / "data" / "reference" / "legacy_reference.npz"


@pytest.fixture(scope="session")
def reference() -> np.lib.npyio.NpzFile:
    """Reference outputs of the v1.0 code (not distributed); the equivalence tests skip without them."""
    if not REFERENCE.is_file():
        pytest.skip("v1.0 reference outputs not available")
    return np.load(REFERENCE)


@pytest.fixture(scope="session")
def small_data() -> SeriesData:
    """160 weeks, 4 assets, 2 features from the synthetic process."""
    X, Y = generate_synthetic(SyntheticConfig(n_assets=4, n_features=2, n_rows=160, seed=7))
    return SeriesData.from_frames(X, Y)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)
