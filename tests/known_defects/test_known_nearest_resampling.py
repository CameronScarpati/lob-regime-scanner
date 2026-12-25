"""Resampling snapshots to the closest one in time."""

import numpy as np
import pandas as pd
import pytest

from src.book_reconstructor import resample_snapshots

STEP_US = 1_000_000


def _resample(timestamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance from each grid point to the snapshot it was given, and to the closest one."""
    frame = pd.DataFrame({"timestamp": timestamps, "mid_price": timestamps.astype(float)})
    resampled = resample_snapshots(frame, STEP_US, "nearest")
    grid = resampled["timestamp"].to_numpy()
    given = np.abs(resampled["mid_price"].to_numpy() - grid)
    closest = np.abs(timestamps[:, None] - grid[None, :]).min(axis=0)
    return given, closest


def test_snapshots_on_the_grid_are_returned_as_they_are():
    given, closest = _resample(np.arange(60) * STEP_US)

    assert len(given) == 60
    np.testing.assert_array_equal(given, closest)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the nearest method returns the next snapshot at or after each grid point, "
    "even when the previous one is closer",
)
def test_every_grid_point_takes_the_closest_snapshot():
    timestamps = np.sort(np.random.default_rng(0).integers(0, 60 * STEP_US, 80))

    given, closest = _resample(timestamps)

    np.testing.assert_array_equal(given, closest)
