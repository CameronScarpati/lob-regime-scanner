"""Book updates that share one timestamp."""

import pandas as pd
import pytest

from src.book_reconstructor import reconstruct
from src.data_loader import load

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


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="two snapshots with the same timestamp are merged "
    "into one crossed book that never existed",
)
def test_second_snapshot_of_a_timestamp_replaces_the_first(tmp_path):
    assert _last_book(tmp_path, FIRST_US) == (99.0, 100.0, 1.0)


def _bid_qty_after_delta(delta_us: int) -> float:
    """Best bid size after a snapshot at time 1000 and a size change stamped *delta_us*."""
    events = pd.DataFrame(
        [
            (1000, "snapshot", "bid", 50.0, 3.0, 1, 1),
            (1000, "snapshot", "ask", 51.0, 3.0, 1, 1),
            (delta_us, "delta", "bid", 50.0, 9.0, 2, 2),
        ],
        columns=["timestamp_us", "type", "side", "price", "qty", "update_id", "seq"],
    )
    return reconstruct(events, 1, use_cpp=False)[-1]["bid_qty_1"]


def test_delta_after_the_snapshot_is_applied():
    assert _bid_qty_after_delta(1001) == 9.0


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the Python path applies a delta before a snapshot of the same timestamp, "
    "whatever their sequence numbers, and so loses the delta",
)
def test_delta_with_the_timestamp_of_the_snapshot_is_applied():
    assert _bid_qty_after_delta(1000) == 9.0
