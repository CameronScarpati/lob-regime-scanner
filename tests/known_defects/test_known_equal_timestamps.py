"""Book updates that share one timestamp."""

import pandas as pd
import pytest

from src.book_reconstructor import reconstruct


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
