"""Whether a feature row depends only on bars up to that row."""

import numpy as np
import pandas as pd
import pytest

from src.features import HMM_FEATURE_COLS, N_LEVELS, build_feature_matrix

N_BARS = 200


def _bars() -> pd.DataFrame:
    """Random-walk book, one bar a second, ten levels a side, no trades."""
    rng = np.random.default_rng(0)
    mid = 100.0 + np.cumsum(rng.normal(0, 0.05, N_BARS))
    columns = {
        "timestamp": np.arange(N_BARS, dtype=np.int64) * 1_000_000,
        "mid_price": mid,
        "spread": np.full(N_BARS, 0.1),
        "last_trade_price": np.full(N_BARS, np.nan),
        "last_trade_qty": np.full(N_BARS, np.nan),
        "last_trade_side": [""] * N_BARS,
    }
    for level in range(1, N_LEVELS + 1):
        offset = 0.05 + 0.1 * (level - 1)
        columns[f"bid_price_{level}"] = mid - offset
        columns[f"ask_price_{level}"] = mid + offset
        columns[f"bid_qty_{level}"] = rng.uniform(20, 80, N_BARS)
        columns[f"ask_qty_{level}"] = rng.uniform(20, 80, N_BARS)
    return pd.DataFrame(columns)


def _model_input(bars: pd.DataFrame) -> pd.DataFrame:
    features = build_feature_matrix(bars, standardize=False, vpin_bucket_volume=200.0)
    return features[HMM_FEATURE_COLS]


@pytest.mark.parametrize("cut", [20, 50, 120])
def test_features_of_a_prefix_equal_the_prefix_of_the_features(cut):
    bars = _bars()

    pd.testing.assert_frame_equal(_model_input(bars.head(cut)), _model_input(bars).head(cut))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the VPIN of bar 2 is copied into rows 0 and 1, "
    "so the first two rows of the model input hold information from a later bar",
)
def test_first_two_rows_do_not_depend_on_bar_two():
    bars = _bars()
    changed = bars.copy()
    moved = [
        c for c in bars.columns if c == "mid_price" or c.startswith(("bid_price", "ask_price"))
    ]
    changed.loc[2, moved] += 3.0
    changed.loc[2, ["bid_qty_1", "ask_qty_1"]] = 400.0

    pd.testing.assert_frame_equal(_model_input(changed).head(2), _model_input(bars).head(2))
