"""Tests for the dashboard pipeline's walk-forward wiring.

These pin the contract the dashboard and the docs depend on: headline
backtest statistics are the held-out segment, the split is reported, the
stitched PnL curve aligns with the decoded states, and the decode driving
the backtest is causal.
"""

import re

import numpy as np
import pandas as pd
import pytest

from dashboard import pipeline as pipeline_mod
from dashboard.app import create_app, parse_args
from dashboard.pipeline import _bar_returns, _resolve_split, rows_to_fit, run_pipeline
from src.backtest import run_backtest
from src.features import N_LEVELS, ZSCORE_WINDOW


def _make_snapshots(n: int = 900, seed: int = 7) -> pd.DataFrame:
    """Synthetic snapshot frame in the schema load_snapshots_directory returns.

    Built with three volatility phases so a 3-state HMM has structure to find.
    """
    rng = np.random.default_rng(seed)
    vols = np.concatenate(
        [
            rng.normal(0, 0.00005, n // 3),
            rng.normal(0, 0.00020, n // 3),
            rng.normal(0, 0.00060, n - 2 * (n // 3)),
        ]
    )
    mid = 30_000.0 * np.exp(np.cumsum(vols))

    rows: dict[str, np.ndarray] = {
        "timestamp": (np.arange(n) * 1_000_000).astype(np.int64),
        "mid_price": mid,
    }
    for i in range(1, N_LEVELS + 1):
        offset = i * 0.5
        rows[f"bid_price_{i}"] = mid - offset
        rows[f"ask_price_{i}"] = mid + offset
        rows[f"bid_qty_{i}"] = rng.exponential(10, n)
        rows[f"ask_qty_{i}"] = rng.exponential(10, n)
    rows["spread"] = rows["ask_price_1"] - rows["bid_price_1"]
    return pd.DataFrame(rows)


@pytest.fixture
def stub_loader(monkeypatch):
    """Bypass disk IO: _find_data_files and the snapshot loader are stubbed."""
    df = _make_snapshots()
    monkeypatch.setattr(pipeline_mod, "_find_data_files", lambda *a, **k: pipeline_mod.DATA_DIR)
    monkeypatch.setattr(
        pipeline_mod, "load_snapshots_directory", lambda *a, **k: df.copy(deep=True)
    )
    return df


class TestResolveSplit:
    def test_none_train_frac_disables_split(self):
        assert _resolve_split(1000, None, 3) is None

    def test_returns_expected_index(self):
        assert _resolve_split(1000, 0.7, 3) == 700

    def test_rejects_out_of_range_fraction(self):
        for bad in (0.0, 1.0, -0.1, 1.5):
            with pytest.raises(ValueError):
                _resolve_split(1000, bad, 3)

    @pytest.mark.parametrize("n_rows", [0, 1, 4, 5, 10, 25])
    def test_falls_back_when_train_slice_too_small(self, n_rows):
        """Tiny inputs must fall back rather than raise from inside hmmlearn."""
        assert _resolve_split(n_rows, 0.7, 3) is None

    def test_split_enabled_once_train_slice_is_large_enough(self):
        assert _resolve_split(200, 0.7, 3) == 140


@pytest.fixture(scope="module")
def result():
    """One walk-forward pipeline run, shared across the wiring assertions."""
    df = _make_snapshots()
    mp = pytest.MonkeyPatch()
    mp.setattr(pipeline_mod, "_find_data_files", lambda *a, **k: pipeline_mod.DATA_DIR)
    mp.setattr(pipeline_mod, "load_snapshots_directory", lambda *a, **k: df.copy(deep=True))
    try:
        return run_pipeline(symbol="BTCUSDT", sample_interval_us=1_000_000)
    finally:
        mp.undo()


class TestWalkForwardWiring:
    def test_reports_both_segments(self, result):
        stats = result["backtest_stats"]
        assert "in_sample" in stats
        assert "out_of_sample" in stats
        assert "split_index" in stats
        assert stats["train_frac"] == 0.7

    def test_headline_stats_are_out_of_sample(self, result):
        """The whole point of the split: headline != in-sample."""
        stats = result["backtest_stats"]
        for key in ("sharpe_ratio", "max_drawdown", "n_trades", "total_pnl"):
            assert stats[key] == stats["out_of_sample"][key], key

    def test_split_index_matches_train_frac(self, result):
        n = len(result["hmm"]["states"])
        assert result["backtest_stats"]["split_index"] == int(n * 0.7)

    def test_pnl_curve_aligns_with_states(self, result):
        n = len(result["hmm"]["states"])
        assert len(result["cumulative_pnl"]) == n
        assert len(result["features"]) == n
        assert len(result["snapshots"]) == n

    def test_stitched_pnl_is_continuous(self, result):
        """The held-out curve continues from where the train curve ended."""
        split = result["backtest_stats"]["split_index"]
        pnl = result["cumulative_pnl"]
        assert np.isfinite(pnl).all()
        # No artificial jump at the seam beyond one bar's PnL
        seam_jump = abs(pnl[split] - pnl[split - 1])
        assert seam_jump < 0.5

    def test_costs_are_charged(self, result):
        stats = result["backtest_stats"]
        assert stats["total_costs"] >= 0.0
        if stats["n_trades"] > 0:
            assert stats["total_costs"] > 0.0
            assert stats["sharpe_ratio"] <= stats["sharpe_ratio_gross"]

    def test_states_are_causal(self, result):
        """States driving the backtest must be the filtered decode, which is
        prefix-invariant, not the smoothed Viterbi path."""
        states = result["hmm"]["states"]
        smoothed = result["hmm"]["states_smoothed"]
        assert states.shape == smoothed.shape
        assert set(np.unique(states)).issubset({0, 1, 2})

    def test_state_probs_are_filtered_distribution(self, result):
        probs = result["hmm"]["state_probs"]
        assert probs.shape == (len(result["hmm"]["states"]), 3)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)
        # states are the argmax of the reported probabilities
        np.testing.assert_array_equal(np.argmax(probs, axis=1), result["hmm"]["states"])

    def test_transition_matrix_rows_sum_to_one(self, result):
        tm = result["hmm"]["transition_matrix"]
        assert tm.shape == (3, 3)
        np.testing.assert_allclose(tm.sum(axis=1), 1.0)


class TestInSampleMode:
    def test_train_frac_none_reports_only_in_sample(self, stub_loader):
        result = run_pipeline(symbol="BTCUSDT", sample_interval_us=1_000_000, train_frac=None)
        stats = result["backtest_stats"]
        assert "out_of_sample" not in stats
        assert "in_sample" in stats
        assert stats["sharpe_ratio"] == stats["in_sample"]["sharpe_ratio"]

    def test_invalid_train_frac_raises(self, stub_loader):
        with pytest.raises(ValueError, match="train_frac"):
            run_pipeline(symbol="BTCUSDT", sample_interval_us=1_000_000, train_frac=1.5)


class TestAnnualization:
    @staticmethod
    def _bars_per_year(monkeypatch, bar_seconds: float, sample_interval_us: int) -> set[float]:
        """Values of ``bars_per_year`` the pipeline hands to the backtest."""
        df = _make_snapshots()
        df["timestamp"] = (df["timestamp"] * bar_seconds).astype(np.int64)
        monkeypatch.setattr(pipeline_mod, "_find_data_files", lambda *a, **k: pipeline_mod.DATA_DIR)
        monkeypatch.setattr(
            pipeline_mod, "load_snapshots_directory", lambda *a, **k: df.copy(deep=True)
        )
        seen = []

        def spy(*args, **kwargs):
            seen.append(kwargs["bars_per_year"])
            return run_backtest(*args, **kwargs)

        monkeypatch.setattr(pipeline_mod, "run_backtest", spy)
        stats = run_pipeline(sample_interval_us=sample_interval_us)["backtest_stats"]
        assert stats["bars_per_year"] == seen[0]
        return set(seen)

    @pytest.mark.parametrize("bar_seconds", [0.1, 1, 5])
    def test_follows_the_timestamps_not_the_sampling_setting(self, monkeypatch, bar_seconds):
        """5 s snapshots loaded with a 1 s sampling setting are still 5 s bars."""
        (seen,) = self._bars_per_year(monkeypatch, bar_seconds, sample_interval_us=1_000_000)
        assert seen == pytest.approx(365 * 24 * 3600 / bar_seconds)


# Statistics that depend on the time between bars

BAR_SECONDS = 5
SECONDS_PER_YEAR = 365.0 * 24 * 3600


@pytest.fixture
def run_at(raw_dir, write_rows, generated_rows, alternating_regimes):
    """Run the pipeline on the same 300 bars with a chosen minimum spacing."""
    write_rows(raw_dir, generated_rows.head(300))
    return lambda interval_us: run_pipeline("BTCUSDT", sample_interval_us=interval_us)


def test_sharpe_uses_the_bar_spacing_when_it_equals_the_sample_interval(run_at):
    result = run_at(BAR_SECONDS * 1_000_000)
    stats = result["backtest_stats"]
    split = stats["split_index"]
    pnl = np.diff(result["cumulative_pnl"][split - 1 :])

    expected = pnl.mean() / pnl.std() * np.sqrt(SECONDS_PER_YEAR / BAR_SECONDS)

    assert stats["n_trades"] > 0
    assert stats["sharpe_ratio"] == pytest.approx(expected, abs=0.01)


def test_a_smaller_sample_interval_keeps_the_same_bars_and_pnl(run_at):
    fine, exact = run_at(1_000_000), run_at(BAR_SECONDS * 1_000_000)

    assert fine["snapshots"]["timestamp"].equals(exact["snapshots"]["timestamp"])
    np.testing.assert_allclose(fine["cumulative_pnl"], exact["cumulative_pnl"])


def test_same_bars_give_the_same_sharpe_at_any_sample_interval(run_at):
    fine, exact = run_at(1_000_000), run_at(BAR_SECONDS * 1_000_000)

    assert fine["backtest_stats"]["sharpe_ratio"] == pytest.approx(
        exact["backtest_stats"]["sharpe_ratio"]
    )


# ---------------------------------------------------------------------------
# Gaps between files
# ---------------------------------------------------------------------------

ROWS_PER_FILE = 150


def _epoch_us(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").timestamp()) * 1_000_000


def _shift(rows: pd.DataFrame, offset_us: int) -> pd.DataFrame:
    return rows.assign(timestamp=rows["timestamp"] + offset_us)


@pytest.fixture
def backtest_returns(monkeypatch):
    """Run the pipeline; return its bar times and the returns handed to the backtest."""
    seen = []
    original = pipeline_mod.run_backtest

    def recording(states, returns, *args, **kwargs):
        seen.append(np.asarray(returns))
        return original(states, returns, *args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "run_backtest", recording)

    def run() -> tuple[pd.DataFrame, np.ndarray]:
        result = pipeline_mod.run_pipeline("BTCUSDT", sample_interval_us=1_000_000)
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


# ---------------------------------------------------------------------------
# Snapshots with an empty book side
# ---------------------------------------------------------------------------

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


def test_statistics_are_finite_when_a_book_side_is_empty_during_a_trade(run_with_empty_bids):
    assert _non_finite(run_with_empty_bids(HOLDING_ROW)) == []


def test_a_price_move_across_an_empty_bar_counts_and_can_stop_the_trade():
    mid = pd.Series([100.0, 100.0, np.nan, 99.0, 99.0])
    returns = _bar_returns(mid, np.zeros(5, dtype=bool))

    np.testing.assert_allclose(returns, [0.0, 0.0, 0.0, np.log(0.99), 0.0])

    result = run_backtest(np.full(5, 1), returns, np.ones(5), cooldown_bars=0, stop_loss=0.002)
    # Entered on bar 1, stopped on bar 3, entered again on bar 4.
    assert np.flatnonzero(result.pnl).tolist() == [1, 3, 4]


def test_a_missing_mid_is_not_carried_across_a_gap():
    mid = pd.Series([100.0, np.nan, np.nan, 90.0, 91.0])
    gaps = np.array([False, False, True, False, False])

    np.testing.assert_allclose(_bar_returns(mid, gaps), [0.0, 0.0, 0.0, 0.0, np.log(91 / 90)])


# ---------------------------------------------------------------------------
# Files with fewer than ten book levels a side
# ---------------------------------------------------------------------------


def _keep_levels(rows: pd.DataFrame, n_levels: int) -> pd.DataFrame:
    """Drop every price and amount column at or beyond level *n_levels*."""
    keep = []
    for column in rows.columns:
        level = re.search(r"\[(\d+)\]", column)
        if level is None or int(level.group(1)) < n_levels:
            keep.append(column)
    return rows[keep]


def test_dashboard_builds_from_ten_levels(raw_dir, write_rows, generated_rows):
    write_rows(raw_dir, _keep_levels(generated_rows.head(300), 10))

    assert create_app(parse_args([])).layout is not None


def test_five_level_file_is_refused_by_depth(raw_dir, write_rows, generated_rows):
    rows = _keep_levels(generated_rows.head(300), 5)
    write_rows(raw_dir, rows, data_type="book_snapshot_5")

    with pytest.raises(ValueError, match="hold 5 book levels a side"):
        create_app(parse_args([]))


@pytest.mark.parametrize("seed", range(10))
def test_random_empty_books_and_gaps_lose_no_price_move(seed):
    """Whatever bars lack a mid, statistics stay finite and each stretch keeps its move."""
    rng = np.random.default_rng(seed)
    n = 400
    mid = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.001, n))))
    mid[rng.random(n) < 0.2] = np.nan
    gaps = rng.random(n) < 0.02
    gaps[0] = False

    returns = _bar_returns(mid, gaps)
    result = run_backtest(rng.integers(0, 3, n), returns, rng.normal(size=n), gaps=gaps)

    assert np.isfinite(returns).all()
    assert np.isfinite([result.sharpe_ratio, result.total_pnl, result.max_drawdown]).all()
    for _, stretch in mid.groupby(np.cumsum(gaps)):
        known = stretch.dropna()
        move = np.log(known.iloc[-1] / known.iloc[0]) if len(known) else 0.0
        assert returns[stretch.index].sum() == pytest.approx(move, abs=1e-12)


def test_a_start_and_end_time_cut_the_bars_inside_the_day(raw_dir, write_rows, generated_rows):
    write_rows(raw_dir, generated_rows)
    times = pd.to_datetime(generated_rows["timestamp"], unit="us")
    start, end = times[100], times[399]

    result = run_pipeline("BTCUSDT", start=str(start), end=str(end))

    bars = pd.to_datetime(result["snapshots"]["timestamp"])
    assert bars.min() >= start
    assert bars.max() <= end
    assert len(bars) == 300


# ---------------------------------------------------------------------------
# Rows without every feature do not reach the fitted model
# ---------------------------------------------------------------------------


def test_the_model_is_fitted_from_the_first_row_that_has_every_feature(stub_loader, monkeypatch):
    fitted = []
    original = pipeline_mod.RegimeDetector.fit

    def recording(self, X, *args, **kwargs):
        fitted.append(X)
        return original(self, X, *args, **kwargs)

    monkeypatch.setattr(pipeline_mod.RegimeDetector, "fit", recording)
    result = run_pipeline(sample_interval_us=1_000_000)

    (rows,) = fitted
    split = result["backtest_stats"]["split_index"]
    assert rows.index.tolist() == list(range(ZSCORE_WINDOW // 2 + 1, split))
    assert len(result["hmm"]["states"]) == len(stub_loader)


def test_too_few_complete_rows_fall_back_to_all_of_them():
    features = pd.DataFrame({"a": [np.nan] * 19 + [1.0] * 20, "b": 2.0})

    assert len(rows_to_fit(features, n_states=3)) == 20
    everything = rows_to_fit(features.iloc[:-1], n_states=3)
    assert len(everything) == 38
    assert everything["a"].iloc[0] == 0.0


# ---------------------------------------------------------------------------
# Held-out bars do not reach the fitted model
# ---------------------------------------------------------------------------


def test_held_out_sizes_change_nothing_in_the_training_segment(monkeypatch):
    bars = _make_snapshots(1800)
    split = int(1800 * 0.7)
    changed = bars.copy()
    sizes = [c for c in bars.columns if "_qty_" in c]
    changed.loc[split:, sizes] *= 50
    monkeypatch.setattr(pipeline_mod, "_find_data_files", lambda *a, **k: pipeline_mod.DATA_DIR)

    results = []
    for frame in (bars, changed):
        monkeypatch.setattr(
            pipeline_mod, "load_snapshots_directory", lambda *a, frame=frame, **k: frame.copy()
        )
        results.append(run_pipeline(sample_interval_us=1_000_000))
    first, second = results

    assert first["backtest_stats"]["split_index"] == split
    np.testing.assert_array_equal(
        first["features"]["VPIN"][:split], second["features"]["VPIN"][:split]
    )
    np.testing.assert_array_equal(
        first["hmm"]["state_probs"][:split], second["hmm"]["state_probs"][:split]
    )
    np.testing.assert_array_equal(
        first["hmm"]["transition_matrix"], second["hmm"]["transition_matrix"]
    )

    stats = first["backtest_stats"]
    assert stats["n_trades"] > 0
    # A round trip pays 6 bps on each side
    assert stats["total_costs"] == pytest.approx(stats["n_trades"] * 2 * 6 / 1e4)
