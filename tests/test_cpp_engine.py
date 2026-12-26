"""Tests for the C++ LOB engine (pybind11 extension)."""

import math

import numpy as np
import pandas as pd
import pytest

from src.cpp import CPP_AVAILABLE

if not CPP_AVAILABLE:
    pytest.skip("C++ LOB engine not built", allow_module_level=True)

from src.book_reconstructor import reconstruct
from src.cpp._lob_cpp import LOBEngine, batch_reconstruct


class TestLOBEngine:
    def test_empty_book(self):
        e = LOBEngine()
        bp, bq = e.best_bid()
        ap, aq = e.best_ask()
        assert math.isnan(bp) and math.isnan(bq)
        assert math.isnan(ap) and math.isnan(aq)
        assert math.isnan(e.mid_price())
        assert math.isnan(e.spread())

    def test_update_and_best(self):
        e = LOBEngine()
        e.update("bid", 50000.0, 1.5)
        e.update("bid", 49999.0, 2.0)
        e.update("ask", 50001.0, 1.0)
        e.update("ask", 50002.0, 3.0)

        assert e.best_bid() == (50000.0, 1.5)
        assert e.best_ask() == (50001.0, 1.0)
        assert e.mid_price() == 50000.5
        assert e.spread() == 1.0

    def test_update_removes_zero_qty(self):
        e = LOBEngine()
        e.update("bid", 50000.0, 1.5)
        e.update("bid", 50000.0, 0.0)
        assert math.isnan(e.best_bid()[0])

    @pytest.mark.parametrize(
        "call",
        [
            lambda e: e.update("BID", 50000.0, 1.0),
            lambda e: e.apply_snapshot("BID", [(50000.0, 1.0)]),
            lambda e: e.top_n("BID", 1),
        ],
        ids=["update", "apply_snapshot", "top_n"],
    )
    def test_an_unknown_side_is_refused(self, call):
        e = LOBEngine()

        with pytest.raises(ValueError, match='must be "bid" or "ask", got "BID"'):
            call(e)

        assert math.isnan(e.best_bid()[0]) and math.isnan(e.best_ask()[0])

    def test_apply_snapshot_replaces(self):
        e = LOBEngine()
        e.update("bid", 50000.0, 1.0)
        e.update("bid", 49999.0, 2.0)
        e.apply_snapshot("bid", [(49998.0, 3.0), (49997.0, 4.0)])

        assert e.best_bid() == (49998.0, 3.0)

    def test_top_n_bids_descending(self):
        e = LOBEngine()
        e.update("bid", 50000.0, 1.0)
        e.update("bid", 49999.0, 2.0)
        e.update("bid", 49998.0, 3.0)

        levels = e.top_n("bid", 3)
        prices = [p for p, _ in levels]
        assert prices == [50000.0, 49999.0, 49998.0]

    def test_top_n_asks_ascending(self):
        e = LOBEngine()
        e.update("ask", 50001.0, 1.0)
        e.update("ask", 50002.0, 2.0)
        e.update("ask", 50003.0, 3.0)

        levels = e.top_n("ask", 3)
        prices = [p for p, _ in levels]
        assert prices == [50001.0, 50002.0, 50003.0]

    def test_top_n_pads_with_nan(self):
        e = LOBEngine()
        e.update("bid", 50000.0, 1.0)
        levels = e.top_n("bid", 3)
        assert len(levels) == 3
        assert levels[0] == (50000.0, 1.0)
        assert math.isnan(levels[1][0])
        assert math.isnan(levels[2][0])

    def test_snapshot_filters_zero_qty(self):
        e = LOBEngine()
        e.apply_snapshot("ask", [(100.0, 0.0), (101.0, 1.0)])
        assert e.best_ask() == (101.0, 1.0)
        levels = e.top_n("ask", 2)
        assert levels[0] == (101.0, 1.0)
        assert math.isnan(levels[1][0])

    def test_last_update_ts(self):
        e = LOBEngine()
        assert e.last_update_ts == 0
        e.last_update_ts = 123456
        assert e.last_update_ts == 123456


def _make_events(
    snapshot_bids=None,
    snapshot_asks=None,
    delta_updates=None,
    base_ts: int = 1_000_000_000_000,
) -> pd.DataFrame:
    """Helper to construct an events DataFrame for testing."""
    rows = []
    if snapshot_bids or snapshot_asks:
        for price, qty in snapshot_bids or []:
            rows.append((base_ts, "snapshot", "bid", price, qty, 1, 1))
        for price, qty in snapshot_asks or []:
            rows.append((base_ts, "snapshot", "ask", price, qty, 1, 1))
    if delta_updates:
        for i, (ts_offset, side, price, qty) in enumerate(delta_updates):
            rows.append((base_ts + ts_offset, "delta", side, price, qty, 2 + i, 2 + i))
    return pd.DataFrame(
        rows,
        columns=["timestamp_us", "type", "side", "price", "qty", "update_id", "seq"],
    )


def _assert_same_books(events: pd.DataFrame, n_levels: int) -> list[dict]:
    """Check that the Python and C++ paths give the same rows, and return them."""
    py_snaps = reconstruct(events, n_levels=n_levels, use_cpp=False)
    cpp_snaps = reconstruct(events, n_levels=n_levels, use_cpp=True)

    assert len(py_snaps) == len(cpp_snaps)
    for py_row, cpp_row in zip(py_snaps, cpp_snaps, strict=True):
        assert py_row.keys() == cpp_row.keys()
        for k in py_row:
            py_val = py_row[k]
            cpp_val = cpp_row[k]
            if isinstance(py_val, float) and math.isnan(py_val):
                assert math.isnan(cpp_val), f"Mismatch on {k}: py=NaN, cpp={cpp_val}"
            else:
                assert py_val == cpp_val, f"Mismatch on {k}: py={py_val}, cpp={cpp_val}"
    return py_snaps


class TestBatchReconstruct:
    def test_snapshot_only(self):
        events = _make_events(
            snapshot_bids=[(50000.0, 1.0), (49999.0, 2.0)],
            snapshot_asks=[(50001.0, 1.5), (50002.0, 3.0)],
        )
        snapshots = reconstruct(events, n_levels=2, use_cpp=True)

        assert len(snapshots) == 1
        snap = snapshots[0]
        assert snap["mid_price"] == 50000.5
        assert snap["bid_price_1"] == 50000.0
        assert snap["ask_price_1"] == 50001.0

    def test_snapshot_then_delta(self):
        events = _make_events(
            snapshot_bids=[(50000.0, 1.0)],
            snapshot_asks=[(50001.0, 1.5)],
            delta_updates=[
                (1000, "bid", 50000.0, 2.0),
            ],
        )
        snapshots = reconstruct(events, n_levels=2, use_cpp=True)
        assert len(snapshots) == 2
        assert snapshots[1]["bid_qty_1"] == 2.0

    def test_delta_removes_level(self):
        events = _make_events(
            snapshot_bids=[(50000.0, 1.0), (49999.0, 2.0)],
            snapshot_asks=[(50001.0, 1.5)],
            delta_updates=[
                (1000, "bid", 50000.0, 0.0),
            ],
        )
        snapshots = reconstruct(events, n_levels=2, use_cpp=True)
        assert len(snapshots) == 2
        assert snapshots[1]["bid_price_1"] == 49999.0

    @pytest.mark.parametrize("qty", [0.0, 5.0])
    @pytest.mark.parametrize("side", ["bid", "ask"])
    @pytest.mark.parametrize("dtype", ["float64", "Float64"])
    def test_an_event_without_a_price_changes_no_level(self, dtype, side, qty):
        events = _make_events(
            snapshot_bids=[(99.0, 1.0), (math.nan, 5.0), (98.0, 2.0)],
            snapshot_asks=[(101.0, 1.0), (math.nan, 5.0), (102.0, 2.0)],
            delta_updates=[(1, side, math.nan, qty)],
        )
        events["price"] = events["price"].astype(dtype)
        rows = _assert_same_books(events, n_levels=3)
        assert len(rows) == 2
        for row in rows:
            assert [row[f"bid_price_{i}"] for i in (1, 2)] == [99.0, 98.0]
            assert [row[f"ask_price_{i}"] for i in (1, 2)] == [101.0, 102.0]
            assert math.isnan(row["bid_qty_3"]) and math.isnan(row["ask_qty_3"])

    def test_empty_events(self):
        events = pd.DataFrame(
            columns=["timestamp_us", "type", "side", "price", "qty", "update_id", "seq"]
        )
        snapshots = reconstruct(events, n_levels=10, use_cpp=True)
        assert len(snapshots) == 0

    def test_row_reflects_only_updates_at_or_before_its_timestamp(self):
        """Snapshots at 1, 2, 3 s with best bids 100, 200, 300 give rows 100, 200, 300."""
        rows = []
        for i, bid in enumerate([100.0, 200.0, 300.0], start=1):
            ts = i * 1_000_000
            rows.append((ts, "snapshot", "bid", bid, 1.0, i, i))
            rows.append((ts, "snapshot", "ask", bid + 1.0, 1.0, i, i))
        events = pd.DataFrame(
            rows,
            columns=["timestamp_us", "type", "side", "price", "qty", "update_id", "seq"],
        )

        snapshots = reconstruct(events, n_levels=1, use_cpp=True)

        assert [s["timestamp"] for s in snapshots] == [1_000_000, 2_000_000, 3_000_000]
        assert [s["bid_price_1"] for s in snapshots] == [100.0, 200.0, 300.0]

    def test_first_row_ignores_later_delta(self):
        events = _make_events(
            snapshot_bids=[(50000.0, 1.0)],
            snapshot_asks=[(50001.0, 1.5)],
            delta_updates=[(1000, "bid", 50000.0, 2.0)],
        )

        snapshots = reconstruct(events, n_levels=1, use_cpp=True)

        assert snapshots[0]["bid_qty_1"] == 1.0
        assert snapshots[1]["bid_qty_1"] == 2.0

    def test_cpp_matches_python(self):
        """Verify C++ and Python produce identical results."""
        events = _make_events(
            snapshot_bids=[(50000.0, 1.0), (49999.0, 2.0), (49998.0, 0.5)],
            snapshot_asks=[(50001.0, 1.5), (50002.0, 3.0), (50003.0, 0.8)],
            delta_updates=[
                (1_000, "bid", 50000.0, 2.0),
                (2_000, "ask", 50001.0, 0.0),
                (3_000, "bid", 49997.0, 5.0),
                (3_000, "ask", 50004.0, 1.0),
                (4_000, "bid", 49999.0, 0.0),
            ],
        )

        assert len(_assert_same_books(events, n_levels=3)) == 5

    def test_cpp_matches_python_when_updates_share_one_timestamp(self):
        """A snapshot, a delta, a second snapshot and a delta, all stamped alike."""
        events = pd.DataFrame(
            [
                (1000, "snapshot", "bid", 50.0, 3.0, 1, 1),
                (1000, "snapshot", "ask", 51.0, 3.0, 1, 1),
                (1000, "delta", "bid", 50.0, 9.0, 2, 2),
                (1000, "snapshot", "bid", 49.0, 4.0, 3, 3),
                (1000, "delta", "bid", 49.0, 7.0, 4, 4),
                (1000, "delta", "ask", 51.0, 8.0, 4, 4),
            ],
            columns=["timestamp_us", "type", "side", "price", "qty", "update_id", "seq"],
        )

        (row,) = _assert_same_books(events, n_levels=2)

        assert (row["bid_price_1"], row["bid_qty_1"], row["ask_qty_1"]) == (49.0, 7.0, 8.0)

    @pytest.mark.parametrize("seed", range(10))
    def test_cpp_matches_python_on_random_updates(self, seed):
        """Few timestamps and few prices, so updates often share both."""
        rng = np.random.default_rng(seed)
        rows = []
        for update_id in range(60):
            kind = rng.choice(["snapshot", "delta"], p=[0.2, 0.8])
            timestamp = 1000 + int(rng.integers(0, 15))
            for _ in range(rng.integers(1, 6)):
                side = rng.choice(["bid", "ask"])
                price = float(rng.integers(95, 100) + (5 if side == "ask" else 0))
                qty = float(rng.integers(0, 4))
                rows.append((timestamp, kind, side, price, qty, update_id, update_id))
        events = pd.DataFrame(
            rows,
            columns=["timestamp_us", "type", "side", "price", "qty", "update_id", "seq"],
        )

        _assert_same_books(events, n_levels=5)


class TestBatchReconstructDirect:
    """Test the raw batch_reconstruct C function directly."""

    def test_basic(self):
        ts = np.array([1000, 1000, 1000, 1000], dtype=np.int64)
        types = np.array([0, 0, 0, 0], dtype=np.int32)  # all snapshot
        sides = np.array([0, 0, 1, 1], dtype=np.int32)  # bid, bid, ask, ask
        prices = np.array([100.0, 99.0, 101.0, 102.0])
        qtys = np.array([1.0, 2.0, 1.5, 3.0])
        uids = np.array([1, 1, 1, 1], dtype=np.int64)

        result = batch_reconstruct(ts, types, sides, prices, qtys, uids, 2)

        assert "timestamp" in result
        assert len(result["timestamp"]) == 1
        assert result["mid_price"][0] == 100.5
        assert result["spread"][0] == 1.0
        assert result["bid_price_1"][0] == 100.0
        assert result["ask_price_1"][0] == 101.0

    def test_rows_do_not_see_next_timestamp(self):
        ts = np.array([1, 1, 2, 2, 3, 3], dtype=np.int64)
        types = np.zeros(6, dtype=np.int32)
        sides = np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)
        prices = np.array([100.0, 101.0, 200.0, 201.0, 300.0, 301.0])
        qtys = np.ones(6)
        uids = np.array([1, 1, 2, 2, 3, 3], dtype=np.int64)

        result = batch_reconstruct(ts, types, sides, prices, qtys, uids, 1)

        assert list(result["timestamp"]) == [1.0, 2.0, 3.0]
        assert list(result["bid_price_1"]) == [100.0, 200.0, 300.0]

    @staticmethod
    def _events() -> list[np.ndarray]:
        """Three snapshots of one bid and one ask: times, types, sides, prices, sizes, ids."""
        times = np.repeat(np.array([1, 2, 3], dtype=np.int64), 2)
        sides = np.tile(np.array([0, 1], dtype=np.int32), 3)
        prices = np.array([100.0, 101.0, 200.0, 201.0, 300.0, 301.0])
        return [times, np.zeros(6, dtype=np.int32), sides, prices, np.arange(1.0, 7.0), times]

    def test_a_column_of_a_two_dimensional_array_equals_its_copy(self):
        events = self._events()
        expected = batch_reconstruct(*events, 1)

        columns = [np.column_stack([array, array * 0 - 1])[:, 0] for array in events]
        result = batch_reconstruct(*columns, 1)

        assert expected["bid_price_1"].tolist() == [100.0, 200.0, 300.0]
        for name, values in expected.items():
            np.testing.assert_array_equal(result[name], values)

    @pytest.mark.parametrize("short", range(6))
    def test_arrays_of_different_lengths_are_refused(self, short):
        events = self._events()
        events[short] = events[short][:-1]

        with pytest.raises(ValueError, match="The event arrays differ in length"):
            batch_reconstruct(*events, 1)

    @pytest.mark.parametrize("position", [1, 2])
    @pytest.mark.parametrize("value", [-1, 2])
    def test_an_unknown_type_or_side_number_is_refused(self, position, value):
        events = self._events()
        events[position][3] = value

        with pytest.raises(ValueError, match=f"got {value}"):
            batch_reconstruct(*events, 1)


@pytest.mark.parametrize(("column", "value"), [("type", "trade"), ("side", "BID"), ("side", None)])
def test_an_unknown_event_type_or_side_is_refused(column, value):
    events = _make_events(snapshot_bids=[(50.0, 1.0)], delta_updates=[(1, "ask", 51.0, 1.0)])
    events.loc[1, column] = value

    with pytest.raises(ValueError, match=f"The events hold the {column} "):
        reconstruct(events, 1, use_cpp=True)
