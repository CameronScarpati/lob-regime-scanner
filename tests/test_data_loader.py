"""Tests for Tardis book_snapshot data loader."""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.book_reconstructor import reconstruct
from src.data_loader import (
    GAP_SPACINGS,
    bar_spacing_us,
    find_files,
    gap_before,
    load,
    load_directory,
    load_snapshots,
    load_snapshots_directory,
    parse_file_name,
)


def _make_tardis_csv_gz(
    path: Path,
    n_levels: int = 3,
    n_rows: int = 2,
    base_ts_us: int = 1700000000000000,
    base_price: float = 50000.0,
) -> Path:
    """Helper: write a Tardis book_snapshot CSV file."""
    cols = ["timestamp", "local_timestamp"]
    for i in range(n_levels):
        cols.append(f"asks[{i}].price")
        cols.append(f"asks[{i}].amount")
    for i in range(n_levels):
        cols.append(f"bids[{i}].price")
        cols.append(f"bids[{i}].amount")

    rows = []
    for r in range(n_rows):
        ts = base_ts_us + r * 1_000_000  # 1s apart
        local_ts = ts + 500
        parts = [str(ts), str(local_ts)]
        for i in range(n_levels):
            parts.append(f"{base_price + 0.5 + i * 0.5:.2f}")  # ask prices
            parts.append(f"{1.0 + i * 0.5:.3f}")  # ask amounts
        for i in range(n_levels):
            parts.append(f"{base_price - 0.5 - i * 0.5:.2f}")  # bid prices
            parts.append(f"{1.5 - i * 0.3:.3f}")  # bid amounts
        rows.append(",".join(parts))

    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for row in rows:
            f.write(row + "\n")

    return path


class TestLoad:
    def test_loads_snapshot(self, tmp_path):
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        _make_tardis_csv_gz(path, n_levels=3, n_rows=2)

        df = load(path)

        # 2 rows x (3 ask + 3 bid) = 12 events
        assert len(df) == 12
        assert set(df["side"].unique()) == {"bid", "ask"}
        assert (df["type"] == "snapshot").all()
        assert df["price"].dtype == np.float64
        assert df["qty"].dtype == np.float64

    def test_max_rows_limits_parsing(self, tmp_path):
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        _make_tardis_csv_gz(path, n_levels=3, n_rows=5)

        df = load(path, max_rows=2)

        # Only 2 snapshot rows x 6 levels = 12
        assert len(df) == 12

    def test_empty_file_returns_empty_df(self, tmp_path):
        path = tmp_path / "book_snapshot_25_empty.csv.gz"
        _make_tardis_csv_gz(path, n_levels=3, n_rows=0)

        df = load(path)
        assert len(df) == 0
        assert "timestamp_us" in df.columns

    def test_timestamp_preserved_as_microseconds(self, tmp_path):
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        ts_us = 1700000000000000
        _make_tardis_csv_gz(path, n_levels=1, n_rows=1, base_ts_us=ts_us)

        df = load(path)
        assert (df["timestamp_us"] == ts_us).all()

    def test_millisecond_timestamps_converted(self, tmp_path):
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        # Use a timestamp that looks like milliseconds (< 1e15)
        ts_ms = 1700000000000  # 13 digits = milliseconds
        _make_tardis_csv_gz(path, n_levels=1, n_rows=1, base_ts_us=ts_ms)

        df = load(path)
        expected_us = ts_ms * 1000
        assert (df["timestamp_us"] == expected_us).all()

    def test_prices_parsed_correctly(self, tmp_path):
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        _make_tardis_csv_gz(path, n_levels=3, n_rows=1, base_price=50000.0)

        df = load(path)
        ask_prices = sorted(df[df["side"] == "ask"]["price"].tolist())
        assert ask_prices == [50000.50, 50001.00, 50001.50]

        bid_prices = sorted(df[df["side"] == "bid"]["price"].tolist(), reverse=True)
        assert bid_prices == [49999.50, 49999.00, 49998.50]

    def test_zero_qty_levels_excluded(self, tmp_path):
        """Levels with zero quantity should be filtered out."""
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        # Write a custom file with a zero-qty level
        cols = [
            "timestamp",
            "local_timestamp",
            "asks[0].price",
            "asks[0].amount",
            "bids[0].price",
            "bids[0].amount",
        ]
        with gzip.open(path, "wt") as f:
            f.write(",".join(cols) + "\n")
            f.write("1700000000000000,1700000000000500,50001.00,1.5,50000.00,0.0\n")

        df = load(path)
        # bid has qty=0, should be excluded
        assert len(df) == 1
        assert df.iloc[0]["side"] == "ask"


class TestLoadDirectory:
    def test_loads_multiple_files(self, tmp_path):
        _make_tardis_csv_gz(
            tmp_path / "bybit_book_snapshot_25_2024-01-01_BTCUSDT.csv.gz",
            n_levels=3,
            n_rows=2,
        )
        _make_tardis_csv_gz(
            tmp_path / "bybit_book_snapshot_25_2024-01-02_BTCUSDT.csv.gz",
            n_levels=3,
            n_rows=1,
            base_ts_us=1700100000000000,
        )

        df = load_directory(tmp_path)
        assert len(df) == 18  # (2+1) rows x 6 levels

    def test_filters_by_symbol(self, tmp_path):
        _make_tardis_csv_gz(
            tmp_path / "bybit_book_snapshot_25_2024-01-01_BTCUSDT.csv.gz",
            n_levels=3,
            n_rows=2,
        )
        _make_tardis_csv_gz(
            tmp_path / "bybit_book_snapshot_25_2024-01-01_ETHUSDT.csv.gz",
            n_levels=3,
            n_rows=1,
        )

        df = load_directory(tmp_path, symbol="BTCUSDT")
        assert len(df) == 12  # Only BTC: 2 rows x 6 levels

    def test_empty_directory(self, tmp_path):
        df = load_directory(tmp_path)
        assert len(df) == 0


# ---------------------------------------------------------------------------
# load_snapshots (direct Tardis → snapshots DataFrame)
# ---------------------------------------------------------------------------


class TestLoadSnapshots:
    def test_produces_snapshots_schema(self, tmp_path):
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        _make_tardis_csv_gz(path, n_levels=5, n_rows=3)

        df = load_snapshots(path, n_levels=3, sample_interval_us=0)

        assert len(df) == 3
        assert "timestamp" in df.columns
        assert "mid_price" in df.columns
        assert "spread" in df.columns
        assert "bid_price_1" in df.columns
        assert "ask_price_1" in df.columns
        assert "bid_qty_3" in df.columns
        assert "ask_qty_3" in df.columns

    def test_mid_price_and_spread(self, tmp_path):
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        _make_tardis_csv_gz(path, n_levels=1, n_rows=1, base_price=50000.0)

        df = load_snapshots(path, n_levels=1, sample_interval_us=0)

        # ask = 50000.50, bid = 49999.50
        assert df["mid_price"].iloc[0] == pytest.approx(50000.0)
        assert df["spread"].iloc[0] == pytest.approx(1.0)

    def test_subsampling(self, tmp_path):
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        # 10 rows, 1μs apart — with 5μs interval should keep ~2-3
        _make_tardis_csv_gz(path, n_levels=1, n_rows=10, base_ts_us=1700000000000000)

        # Rows are 1s apart (1_000_000 μs), interval=3s → ~4 rows
        df = load_snapshots(path, n_levels=1, sample_interval_us=3_000_000)
        assert len(df) == 4  # t=0, t=3, t=6, t=9

    def test_no_subsampling(self, tmp_path):
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        _make_tardis_csv_gz(path, n_levels=1, n_rows=5)

        df = load_snapshots(path, n_levels=1, sample_interval_us=0)
        assert len(df) == 5

    def test_n_levels_capped_to_available(self, tmp_path):
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        _make_tardis_csv_gz(path, n_levels=3, n_rows=1)

        # Request 10 levels, but only 3 available
        df = load_snapshots(path, n_levels=10, sample_interval_us=0)
        assert "bid_price_3" in df.columns
        assert "bid_price_4" not in df.columns

    def test_empty_file(self, tmp_path):
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        _make_tardis_csv_gz(path, n_levels=3, n_rows=0)

        df = load_snapshots(path, sample_interval_us=0)
        assert df.empty

    def test_max_rows(self, tmp_path):
        path = tmp_path / "book_snapshot_25_test.csv.gz"
        _make_tardis_csv_gz(path, n_levels=1, n_rows=10)

        df = load_snapshots(path, n_levels=1, max_rows=3, sample_interval_us=0)
        assert len(df) == 3


class TestLoadSnapshotsDirectory:
    def test_loads_multiple_files(self, tmp_path):
        _make_tardis_csv_gz(
            tmp_path / "bybit_book_snapshot_25_2024-01-01_BTCUSDT.csv.gz",
            n_levels=3,
            n_rows=2,
        )
        _make_tardis_csv_gz(
            tmp_path / "bybit_book_snapshot_25_2024-01-02_BTCUSDT.csv.gz",
            n_levels=3,
            n_rows=3,
            base_ts_us=1700100000000000,
        )

        df = load_snapshots_directory(tmp_path, n_levels=3, sample_interval_us=0)
        assert len(df) == 5

    def test_filters_by_symbol(self, tmp_path):
        _make_tardis_csv_gz(
            tmp_path / "bybit_book_snapshot_25_2024-01-01_BTCUSDT.csv.gz",
            n_levels=3,
            n_rows=2,
        )
        _make_tardis_csv_gz(
            tmp_path / "bybit_book_snapshot_25_2024-01-01_ETHUSDT.csv.gz",
            n_levels=3,
            n_rows=3,
        )

        df = load_snapshots_directory(tmp_path, symbol="BTCUSDT", n_levels=3, sample_interval_us=0)
        assert len(df) == 2

    def test_empty_directory(self, tmp_path):
        df = load_snapshots_directory(tmp_path)
        assert df.empty


class TestBarSpacing:
    def test_spacing_is_the_median(self):
        assert bar_spacing_us(np.array([0, 5, 10, 900]), default_us=1) == 5.0

    @pytest.mark.parametrize("timestamps", [[], [7], [7, 7, 7]])
    def test_default_is_used_when_no_spacing_can_be_measured(self, timestamps):
        assert bar_spacing_us(np.array(timestamps), default_us=3) == 3.0

    def test_only_a_gap_far_above_the_spacing_is_marked(self):
        steps = np.array([5, 5, 5 * GAP_SPACINGS, 5, 5 * GAP_SPACINGS + 1, 5])
        timestamps = np.concatenate([[0], np.cumsum(steps)])

        marked = gap_before(timestamps, spacing_us=5.0)

        assert np.flatnonzero(marked).tolist() == [5]

    def test_no_bars_give_no_gaps(self):
        assert gap_before(np.array([], dtype=np.int64), spacing_us=1.0).tolist() == []


# ---------------------------------------------------------------------------
# Which files are read for a symbol
# ---------------------------------------------------------------------------


def _scale_prices(rows: pd.DataFrame, factor: float = 1.0, offset: float = 0.0) -> pd.DataFrame:
    prices = [c for c in rows.columns if c.endswith("].price")]
    return rows.assign(**{c: rows[c] * factor + offset for c in prices})


@pytest.fixture
def five_rows(generated_rows) -> pd.DataFrame:
    return generated_rows.head(5)


def test_files_of_an_unrelated_symbol_are_left_out(tmp_path, write_rows, five_rows):
    write_rows(tmp_path, five_rows)
    write_rows(tmp_path, _scale_prices(five_rows, 0.03), symbol="ETHUSDT")

    frame = load_snapshots_directory(tmp_path, symbol="BTCUSDT")

    assert len(frame) == 5
    assert frame["mid_price"].min() > 90_000


def test_two_days_from_one_exchange_are_joined_in_time_order(tmp_path, write_rows, five_rows):
    next_day = five_rows.assign(timestamp=five_rows["timestamp"] + 86_400_000_000)
    write_rows(tmp_path, five_rows)
    write_rows(tmp_path, next_day, day="2025-02-02")

    frame = load_snapshots_directory(tmp_path, symbol="BTCUSDT")

    expected = [*five_rows["timestamp"], *next_day["timestamp"]]
    assert frame["timestamp"].tolist() == expected


def test_symbol_that_contains_the_requested_symbol_is_left_out(tmp_path, write_rows, five_rows):
    write_rows(tmp_path, five_rows)
    write_rows(tmp_path, _scale_prices(five_rows, 0.001), symbol="1000BTCUSDT")

    frame = load_snapshots_directory(tmp_path, symbol="BTCUSDT")

    assert len(frame) == 5


def test_two_exchanges_are_not_mixed_into_one_series(tmp_path, write_rows, five_rows):
    """Either a ValueError or the rows of a single exchange is accepted."""
    other = _scale_prices(five_rows, offset=25.0)
    other["timestamp"] += 2_000_000
    write_rows(tmp_path, five_rows)
    write_rows(tmp_path, other, exchange="binance-futures")

    try:
        frame = load_snapshots_directory(tmp_path, symbol="BTCUSDT")
    except ValueError:
        return

    single_exchange = [five_rows["timestamp"].tolist(), other["timestamp"].tolist()]
    assert frame["timestamp"].tolist() in single_exchange


@pytest.mark.parametrize(
    ("changed", "named"),
    [
        ({"exchange": "binance-futures"}, "binance-futures"),
        ({"data_type": "book_snapshot_5"}, "book_snapshot_5"),
    ],
)
def test_error_names_the_series_found(tmp_path, write_rows, five_rows, changed, named):
    write_rows(tmp_path, five_rows)
    write_rows(tmp_path, five_rows, **changed)

    for load_all in (load_directory, load_snapshots_directory):
        with pytest.raises(ValueError, match=f"more than one series.*{named}"):
            load_all(tmp_path, symbol="BTCUSDT")


def test_another_exchange_outside_the_dates_is_not_an_error(tmp_path, write_rows, five_rows):
    write_rows(tmp_path, five_rows)
    write_rows(tmp_path, five_rows, exchange="okex-swap", day="2025-03-01")

    assert len(load_snapshots_directory(tmp_path, symbol="BTCUSDT", end="2025-02-01")) == 5


@pytest.mark.parametrize(
    ("file_name", "parts"),
    [
        (
            "binance-futures_incremental_book_L2_2024-01-01_BTCUSDT.csv.gz",
            ("binance-futures", "incremental_book_L2", "2024-01-01", "BTCUSDT"),
        ),
        (
            "gate-io_book_snapshot_25_2024-01-01_BTC_USDT.csv",
            ("gate-io", "book_snapshot_25", "2024-01-01", "BTC_USDT"),
        ),
        ("BTCUSDT.csv.gz", None),
        ("bybit_book_snapshot_25_2024-01-01_BTCUSDT.csv.gz.part", None),
    ],
)
def test_file_names_are_split_into_their_parts(tmp_path, file_name, parts):
    assert parse_file_name(tmp_path / file_name) == parts


def test_a_file_with_another_name_is_read_only_when_no_symbol_is_asked_for(tmp_path):
    path = tmp_path / "BTCUSDT.csv.gz"
    path.touch()

    assert find_files(tmp_path) == [path]
    assert find_files(tmp_path, "BTCUSDT") == []


# ---------------------------------------------------------------------------
# Snapshots that share one timestamp
# ---------------------------------------------------------------------------

HEADER = (
    "timestamp,local_timestamp,"
    "asks[0].price,asks[0].amount,asks[1].price,asks[1].amount,"
    "bids[0].price,bids[0].amount,bids[1].price,bids[1].amount"
)
FIRST_US = 1_704_067_200_000_000


def _last_book(folder, second_us: int) -> tuple[float, float, float]:
    """Best bid, best ask and spread after two snapshots, the second one stamped *second_us*."""
    path = folder / "book.csv"
    path.write_text(
        f"{HEADER}\n{FIRST_US},1,102,1,103,1,101,1,100,1\n{second_us},2,100,1,101,1,99,1,98,1\n"
    )
    book = reconstruct(load(path), 2, use_cpp=False)[-1]
    return book["bid_price_1"], book["ask_price_1"], book["spread"]


def test_later_snapshot_replaces_the_earlier_one(tmp_path):
    assert _last_book(tmp_path, FIRST_US + 1) == (99.0, 100.0, 1.0)


def test_second_snapshot_of_a_timestamp_replaces_the_first(tmp_path):
    assert _last_book(tmp_path, FIRST_US) == (99.0, 100.0, 1.0)


def test_rows_of_different_files_never_share_an_id(tmp_path, write_rows, five_rows):
    write_rows(tmp_path, five_rows, day="2025-02-01")
    write_rows(tmp_path, five_rows, day="2025-02-02")

    events = load_directory(tmp_path, symbol="BTCUSDT")

    assert events["update_id"].nunique() == 10
    assert (events.groupby("update_id").size() == 50).all()


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="a start with a time of day is compared with the file date as text, so that day is left out",
)
def test_a_start_time_keeps_the_file_of_that_day(tmp_path, write_rows, five_rows):
    path = write_rows(tmp_path, five_rows, day="2025-02-01")

    assert find_files(tmp_path, "BTCUSDT", start="2025-02-01 12:00") == [path]


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="an incremental_book_L2 file, which the downloader offers, has no level columns, and the snapshot loader fails on a column name",
)
def test_an_incremental_file_is_refused_with_a_clear_error(tmp_path):
    path = tmp_path / "bybit_incremental_book_L2_2024-01-01_BTCUSDT.csv"
    path.write_text(
        "exchange,symbol,timestamp,local_timestamp,is_snapshot,side,price,amount\n"
        "bybit,BTCUSDT,1704067200000000,1704067200000001,true,bid,42000,1\n"
    )

    with pytest.raises(ValueError, match=r"incremental|snapshot"):
        load_snapshots(path)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="load() writes no event for an empty book side, so the previous levels of that side stay in the book",
)
def test_a_snapshot_with_an_empty_side_empties_that_side(tmp_path):
    path = tmp_path / "book.csv"
    path.write_text(
        f"{HEADER}\n{FIRST_US},1,102,1,103,1,101,1,100,1\n{FIRST_US + 1},2,102,1,103,1,,,,\n"
    )

    last = reconstruct(load(path), 2)[-1]

    assert np.isnan(last["bid_price_1"])
