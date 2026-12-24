"""Returns across the boundary between two daily files."""

import numpy as np
import pandas as pd
import pytest

from dashboard import pipeline

ROWS_PER_FILE = 150


def _epoch_us(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").timestamp()) * 1_000_000


def _shift(rows: pd.DataFrame, offset_us: int) -> pd.DataFrame:
    return rows.assign(timestamp=rows["timestamp"] + offset_us)


@pytest.fixture
def backtest_returns(monkeypatch):
    """Run the pipeline; return its bar times and the returns handed to the backtest."""
    seen = []
    original = pipeline.run_backtest

    def recording(states, returns, *args, **kwargs):
        seen.append(np.asarray(returns))
        return original(states, returns, *args, **kwargs)

    monkeypatch.setattr(pipeline, "run_backtest", recording)

    def run() -> tuple[pd.DataFrame, np.ndarray]:
        result = pipeline.run_pipeline("BTCUSDT", sample_interval_us=1_000_000)
        return result["snapshots"], np.concatenate(seen)

    return run


def test_return_across_midnight_is_kept_when_the_files_are_contiguous(
    raw_dir, write_rows, generated_rows, backtest_returns
):
    midnight = _epoch_us("2024-02-01")
    rows = _shift(generated_rows, midnight - int(generated_rows["timestamp"][ROWS_PER_FILE]))
    write_rows(raw_dir, rows.iloc[:ROWS_PER_FILE], day="2024-01-31")
    write_rows(raw_dir, rows.iloc[ROWS_PER_FILE : 2 * ROWS_PER_FILE], day="2024-02-01")

    snapshots, returns = backtest_returns()

    mid = snapshots["mid_price"].to_numpy()
    assert len(returns) == 2 * ROWS_PER_FILE
    assert returns[ROWS_PER_FILE] == pytest.approx(
        np.log(mid[ROWS_PER_FILE] / mid[ROWS_PER_FILE - 1])
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="files for dates a month apart are joined as if contiguous, "
    "so the price change over the missing month becomes the return of one bar",
)
def test_no_price_change_is_booked_across_missing_dates(
    raw_dir, write_rows, generated_rows, backtest_returns
):
    generated_day = _epoch_us("2025-02-01")
    first = _shift(generated_rows.iloc[:ROWS_PER_FILE], _epoch_us("2024-01-01") - generated_day)
    second = _shift(
        generated_rows.iloc[ROWS_PER_FILE : 2 * ROWS_PER_FILE],
        _epoch_us("2024-02-01") - generated_day,
    )
    prices = [c for c in second.columns if c.endswith("].price")]
    second[prices] *= 1.08
    write_rows(raw_dir, first, day="2024-01-01")
    write_rows(raw_dir, second, day="2024-02-01")

    snapshots, returns = backtest_returns()

    first_bar_after_gap = int((snapshots["timestamp"] < pd.Timestamp("2024-02-01")).sum())
    assert abs(returns[first_bar_after_gap]) < 0.01
