"""Which files of a folder are read for a symbol."""

import pandas as pd
import pytest

from src.data_loader import load_snapshots_directory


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


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="files are picked by symbol substring, "
    "so asking for BTCUSDT also loads the 1000BTCUSDT contract",
)
def test_symbol_that_contains_the_requested_symbol_is_left_out(tmp_path, write_rows, five_rows):
    write_rows(tmp_path, five_rows)
    write_rows(tmp_path, _scale_prices(five_rows, 0.001), symbol="1000BTCUSDT")

    frame = load_snapshots_directory(tmp_path, symbol="BTCUSDT")

    assert len(frame) == 5


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="files of the same day and symbol from two exchanges "
    "are interleaved into one series without any warning",
)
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
