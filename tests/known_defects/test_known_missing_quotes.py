"""Snapshots in which part of the book is empty."""

import numpy as np
import pytest

from dashboard.app import create_app, parse_args
from dashboard.pipeline import run_pipeline

N_ROWS = 300
# With the fixed 40/40 regime cycle and the split at row 210, the held-out
# segment is flat at row 255 and holds a position at row 290.
FLAT_ROW = 255
HOLDING_ROW = 290


@pytest.fixture
def run_with_empty_bids(raw_dir, write_rows, generated_rows, alternating_regimes):
    """Run the pipeline with the whole bid side blank in one row, or in none."""

    def run(row: int | None) -> dict:
        rows = generated_rows.head(N_ROWS).copy()
        if row is not None:
            rows.loc[row, [c for c in rows.columns if c.startswith("bids[")]] = np.nan
        write_rows(raw_dir, rows)
        return run_pipeline("BTCUSDT", sample_interval_us=1_000_000)

    return run


def _non_finite(result: dict) -> list[str]:
    """Names of the headline statistics that are NaN or infinite, plus the PnL curve."""
    stats = result["backtest_stats"]
    names = ["sharpe_ratio", "sharpe_ratio_gross", "max_drawdown", "hit_rate", "total_pnl"]
    bad = [name for name in names if not np.isfinite(stats[name])]
    if not np.isfinite(result["cumulative_pnl"]).all():
        bad.append("cumulative_pnl")
    return bad


def test_statistics_are_finite_and_a_position_is_open_with_a_full_book(run_with_empty_bids):
    result = run_with_empty_bids(None)

    assert _non_finite(result) == []
    # The PnL curve moves on the bar whose bids are blanked in the test below,
    # which happens only while a position is open.
    assert np.diff(result["cumulative_pnl"])[HOLDING_ROW - 1] != 0.0


def test_statistics_are_finite_when_the_empty_side_falls_on_a_flat_bar(run_with_empty_bids):
    assert _non_finite(run_with_empty_bids(FLAT_ROW)) == []


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="one snapshot with an empty bid side while a position is open "
    "turns the Sharpe ratio, total PnL and drawdown into NaN",
)
def test_statistics_are_finite_when_a_book_side_is_empty_during_a_trade(run_with_empty_bids):
    assert _non_finite(run_with_empty_bids(HOLDING_ROW)) == []


def test_dashboard_builds_when_every_level_is_present(raw_dir, write_rows, generated_rows):
    write_rows(raw_dir, generated_rows.head(N_ROWS))

    assert create_app(parse_args([])).layout is not None


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="one missing book level stops the dashboard from building, "
    "because the heatmap converts the missing price to an integer",
)
def test_dashboard_builds_when_one_level_is_missing(raw_dir, write_rows, generated_rows):
    rows = generated_rows.head(N_ROWS).copy()
    rows.loc[100, ["asks[9].price", "asks[9].amount"]] = np.nan
    write_rows(raw_dir, rows)

    assert create_app(parse_args([])).layout is not None
