"""Shared inputs for the tests: generated snapshot rows and a private data folder."""

import os
from collections.abc import Callable
from pathlib import Path

# One thread for the maths of NumPy and scikit-learn, which read this once, when they
# load. With several, work of about 10 seconds took over 75 while other programs used
# the processor.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest

from dashboard import pipeline
from data.generate_realistic import generate_realistic_data

QUIET_BARS = 40
TRENDING_BARS = 40


@pytest.fixture(scope="session")
def generated_rows(tmp_path_factory) -> pd.DataFrame:
    """The first 500 rows of one generated day, 5 seconds apart, 25 levels a side."""
    path = generate_realistic_data(n_days=1, output_dir=tmp_path_factory.mktemp("day"))[0]
    return pd.read_csv(path, nrows=500)


@pytest.fixture(scope="session")
def write_rows() -> Callable[..., Path]:
    """Return a function that saves rows under the file name the downloader would use."""

    def write(
        folder: Path,
        rows: pd.DataFrame,
        exchange: str = "bybit",
        data_type: str = "book_snapshot_25",
        day: str = "2025-02-01",
        symbol: str = "BTCUSDT",
    ) -> Path:
        path = folder / f"{exchange}_{data_type}_{day}_{symbol}.csv.gz"
        rows.to_csv(path, index=False)
        return path

    return write


@pytest.fixture
def raw_dir(tmp_path, monkeypatch) -> Path:
    """An empty folder that the pipeline reads in place of data/raw."""
    monkeypatch.setattr(pipeline, "DATA_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def alternating_regimes(monkeypatch) -> None:
    """Replace the decoded states with a fixed cycle: 40 Quiet bars, then 40 Trending bars.

    The model is still fitted. Fixing its states makes the bars on which a
    position is open the same on every platform and library version.
    """

    def predict_filtered(self, features):
        bar = np.arange(len(features))
        return np.where(bar % (QUIET_BARS + TRENDING_BARS) < QUIET_BARS, 0, 1)

    monkeypatch.setattr(pipeline.RegimeDetector, "predict_filtered", predict_filtered)
