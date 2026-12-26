"""Tests for microstructure feature computations."""

import numpy as np
import pandas as pd
import pytest

from src import features
from src.features import (
    AUTOCORR_LAGS,
    HMM_FEATURE_COLS,
    N_LEVELS,
    OFI_DEPTHS,
    RVOL_HORIZONS,
    ZSCORE_WINDOW,
    _rolling_zscore,
    build_feature_matrix,
    compute_book_imbalance,
    compute_cancellation_ratio,
    compute_kyles_lambda,
    compute_ofi,
    compute_ofi_cks,
    compute_realized_volatility,
    compute_return_autocorrelation,
    compute_spread_bps,
    compute_trade_flow_aggression,
    compute_vpin,
    compute_weighted_mid,
    estimate_vpin_bucket_volume,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_snapshot_df(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Create a realistic-looking snapshot DataFrame for testing.

    Generates *n* rows with 10 bid/ask price+qty levels, mid_price,
    spread, and optional trade fields.
    """
    rng = np.random.RandomState(seed)

    base_price = 30_000.0
    # Random walk for mid-price
    returns = rng.normal(0, 0.0001, size=n)
    mid_prices = base_price * np.exp(np.cumsum(returns))

    rows: dict[str, np.ndarray] = {
        "timestamp": np.arange(n) * 1_000_000,  # 1-second intervals in μs
        "mid_price": mid_prices,
    }

    for i in range(1, N_LEVELS + 1):
        offset = i * 0.5
        rows[f"bid_price_{i}"] = mid_prices - offset
        rows[f"ask_price_{i}"] = mid_prices + offset
        rows[f"bid_qty_{i}"] = rng.exponential(10, size=n).round(4)
        rows[f"ask_qty_{i}"] = rng.exponential(10, size=n).round(4)

    rows["spread"] = rows["ask_price_1"] - rows["bid_price_1"]

    # Trade fields
    rows["last_trade_price"] = mid_prices + rng.choice([-0.5, 0.5], size=n)
    rows["last_trade_qty"] = rng.exponential(1.0, size=n).round(4)
    sides = rng.choice(["buy", "sell"], size=n)
    df = pd.DataFrame(rows)
    df["last_trade_side"] = sides
    return df


@pytest.fixture
def snapshot_df() -> pd.DataFrame:
    return _make_snapshot_df()


@pytest.fixture
def small_df() -> pd.DataFrame:
    """Minimal dataframe (20 rows) for fast tests."""
    return _make_snapshot_df(n=20, seed=99)


# ---------------------------------------------------------------------------
# Rolling z-score
# ---------------------------------------------------------------------------


class TestRollingZscore:
    def test_output_shape(self, snapshot_df: pd.DataFrame) -> None:
        s = snapshot_df["mid_price"]
        z = _rolling_zscore(s, window=50)
        assert len(z) == len(s)

    def test_mean_near_zero(self) -> None:
        """After warm-up the z-scores should centre near zero."""
        s = pd.Series(np.random.randn(1000))
        z = _rolling_zscore(s, window=100)
        # Tail should be roughly zero-mean
        assert abs(z.iloc[200:].mean()) < 0.5

    def test_constant_series(self) -> None:
        """Constant input → NaN z-scores (std = 0)."""
        s = pd.Series([5.0] * 100)
        z = _rolling_zscore(s, window=10)
        assert z.isna().all()


# ---------------------------------------------------------------------------
# OFI
# ---------------------------------------------------------------------------


class TestOFI:
    def test_columns_present(self, snapshot_df: pd.DataFrame) -> None:
        ofi = compute_ofi(snapshot_df)
        for d in OFI_DEPTHS:
            assert f"ofi_{d}" in ofi.columns
            assert f"ofi_{d}_zscore" in ofi.columns
            assert f"ofi_{d}_velocity" in ofi.columns

    def test_output_length(self, snapshot_df: pd.DataFrame) -> None:
        ofi = compute_ofi(snapshot_df)
        assert len(ofi) == len(snapshot_df)

    def test_first_row_nan(self, snapshot_df: pd.DataFrame) -> None:
        """OFI uses diff(), so first row should be NaN."""
        ofi = compute_ofi(snapshot_df)
        assert np.isnan(ofi["ofi_1"].iloc[0])

    def test_custom_depths(self, snapshot_df: pd.DataFrame) -> None:
        ofi = compute_ofi(snapshot_df, depths=[1, 3])
        assert "ofi_1" in ofi.columns
        assert "ofi_3" in ofi.columns
        assert "ofi_5" not in ofi.columns

    def test_known_values(self) -> None:
        """Verify OFI computation with hand-crafted data."""
        df = pd.DataFrame(
            {
                "bid_qty_1": [10.0, 12.0, 8.0],
                "ask_qty_1": [10.0, 10.0, 14.0],
            }
        )
        ofi = compute_ofi(df, depths=[1])
        # row 1: Δbid=2, Δask=0 → OFI=2
        assert ofi["ofi_1"].iloc[1] == pytest.approx(2.0)
        # row 2: Δbid=-4, Δask=4 → OFI=-8
        assert ofi["ofi_1"].iloc[2] == pytest.approx(-8.0)


# ---------------------------------------------------------------------------
# Canonical Cont-Kukanov-Stoikov OFI
# ---------------------------------------------------------------------------


def _make_cks_df() -> pd.DataFrame:
    """Hand-crafted level-1 book states covering every price-move case."""
    return pd.DataFrame(
        {
            "bid_price_1": [100.0, 100.0, 100.5, 100.0, 100.0],
            "bid_qty_1": [10.0, 12.0, 5.0, 6.0, 6.0],
            "ask_price_1": [101.0, 101.0, 101.0, 100.8, 101.0],
            "ask_qty_1": [10.0, 10.0, 8.0, 4.0, 9.0],
        }
    )


class TestOFICKS:
    def test_columns_present(self, snapshot_df: pd.DataFrame) -> None:
        ofi = compute_ofi_cks(snapshot_df)
        for d in OFI_DEPTHS:
            assert f"ofi_cks_{d}" in ofi.columns
            assert f"ofi_cks_{d}_zscore" in ofi.columns

    def test_output_length(self, snapshot_df: pd.DataFrame) -> None:
        ofi = compute_ofi_cks(snapshot_df)
        assert len(ofi) == len(snapshot_df)

    def test_first_row_nan(self, snapshot_df: pd.DataFrame) -> None:
        """No previous book state at the first row."""
        ofi = compute_ofi_cks(snapshot_df)
        assert np.isnan(ofi["ofi_cks_1"].iloc[0])

    def test_known_values(self) -> None:
        """Every price-move branch of the CKS formula, hand-computed."""
        ofi = compute_ofi_cks(_make_cks_df(), depths=[1])["ofi_cks_1"]
        # r1: prices unchanged -> net queue changes: (12-10) - (10-10) = 2
        assert ofi.iloc[1] == pytest.approx(2.0)
        # r2: bid price up -> +bq_t = 5; ask unchanged -> e_ask = 8-10 = -2
        # OFI = 5 - (-2) = 7
        assert ofi.iloc[2] == pytest.approx(7.0)
        # r3: bid price down -> -bq_prev = -5; ask price down -> e_ask = +4
        # OFI = -5 - 4 = -9
        assert ofi.iloc[3] == pytest.approx(-9.0)
        # r4: bid flat, qty flat -> 0; ask price up -> e_ask = -aq_prev = -4
        # OFI = 0 + 4 = 4
        assert ofi.iloc[4] == pytest.approx(4.0)

    def test_differs_from_simple_proxy_on_price_moves(self) -> None:
        """When a quote price moves, the canonical OFI counts the full
        queue, while the proxy only sees the net volume delta."""
        df = _make_cks_df()
        canonical = compute_ofi_cks(df, depths=[1])["ofi_cks_1"]
        proxy = compute_ofi(df, depths=[1])["ofi_1"]
        # r1 (no price move): both reduce to the volume delta
        assert canonical.iloc[1] == pytest.approx(proxy.iloc[1])
        # r2 (bid price improvement): they disagree, canonical is positive
        assert canonical.iloc[2] != pytest.approx(proxy.iloc[2])
        assert canonical.iloc[2] > 0 > proxy.iloc[2]

    def test_multi_level_sums_levels(self) -> None:
        df = _make_cks_df()
        # Duplicate level 1 as level 2 -> depth-2 OFI is exactly double
        for col in ["bid_price", "bid_qty", "ask_price", "ask_qty"]:
            df[f"{col}_2"] = df[f"{col}_1"]
        ofi = compute_ofi_cks(df, depths=[1, 2])
        np.testing.assert_allclose(ofi["ofi_cks_2"].iloc[1:], 2 * ofi["ofi_cks_1"].iloc[1:])

    def test_nan_qty_treated_as_empty_level(self) -> None:
        df = _make_cks_df()
        df.loc[2, "bid_qty_1"] = np.nan
        ofi = compute_ofi_cks(df, depths=[1])["ofi_cks_1"]
        # r2: bid price up with NaN qty -> bid contributes 0, ask still -2
        assert ofi.iloc[2] == pytest.approx(2.0)
        assert np.isfinite(ofi.iloc[2:]).all()

    def test_missing_level_contributes_zero(self) -> None:
        """A fully absent level (NaN price and qty) must add exactly 0, not
        propagate NaN into the depth sum."""
        df = _make_cks_df()
        for col in ["bid_price", "bid_qty", "ask_price", "ask_qty"]:
            df[f"{col}_2"] = np.nan
        ofi = compute_ofi_cks(df, depths=[1, 2])
        np.testing.assert_allclose(ofi["ofi_cks_2"].iloc[1:], ofi["ofi_cks_1"].iloc[1:])
        assert np.isfinite(ofi["ofi_cks_2"].iloc[1:]).all()


# ---------------------------------------------------------------------------
# VPIN
# ---------------------------------------------------------------------------


class TestVPIN:
    def test_output_length(self, snapshot_df: pd.DataFrame) -> None:
        vpin = compute_vpin(snapshot_df)
        assert len(vpin) == len(snapshot_df)

    def test_range(self, snapshot_df: pd.DataFrame) -> None:
        """VPIN values should be in [0, 1]."""
        vpin = compute_vpin(snapshot_df)
        assert vpin.min() >= -0.01  # small tolerance
        assert vpin.max() <= 1.01

    def test_series_name(self, snapshot_df: pd.DataFrame) -> None:
        vpin = compute_vpin(snapshot_df)
        assert vpin.name == "vpin"


# ---------------------------------------------------------------------------
# Book imbalance
# ---------------------------------------------------------------------------


class TestBookImbalance:
    def test_range(self, snapshot_df: pd.DataFrame) -> None:
        bi = compute_book_imbalance(snapshot_df)
        assert bi.min() >= -1.0 - 1e-9
        assert bi.max() <= 1.0 + 1e-9

    def test_balanced_book(self) -> None:
        df = pd.DataFrame(
            {f"bid_qty_{i}": [10.0] for i in range(1, N_LEVELS + 1)}
            | {f"ask_qty_{i}": [10.0] for i in range(1, N_LEVELS + 1)}
        )
        bi = compute_book_imbalance(df)
        assert bi.iloc[0] == pytest.approx(0.0)

    def test_all_bids(self) -> None:
        df = pd.DataFrame(
            {f"bid_qty_{i}": [10.0] for i in range(1, N_LEVELS + 1)}
            | {f"ask_qty_{i}": [0.0] for i in range(1, N_LEVELS + 1)}
        )
        bi = compute_book_imbalance(df)
        # Denom is 0 for ask side → should handle gracefully
        # With all-zero asks, denom = bid only, so (bid - 0) / bid = 1
        # Actually denom = bid + 0 = bid, numerator = bid => 1.0
        assert bi.iloc[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Weighted mid-price
# ---------------------------------------------------------------------------


class TestWeightedMid:
    def test_symmetric_book(self) -> None:
        """When bid_qty == ask_qty, weighted mid == arithmetic mid."""
        df = pd.DataFrame(
            {
                "bid_price_1": [100.0],
                "ask_price_1": [102.0],
                "bid_qty_1": [5.0],
                "ask_qty_1": [5.0],
            }
        )
        wm = compute_weighted_mid(df)
        assert wm.iloc[0] == pytest.approx(101.0)

    def test_asymmetric_book(self) -> None:
        """Weighted mid skews toward the side with more quantity."""
        df = pd.DataFrame(
            {
                "bid_price_1": [100.0],
                "ask_price_1": [102.0],
                "bid_qty_1": [1.0],
                "ask_qty_1": [9.0],
            }
        )
        wm = compute_weighted_mid(df)
        # (102*1 + 100*9) / (1 + 9) = (102 + 900) / 10 = 100.2
        assert wm.iloc[0] == pytest.approx(100.2)


# ---------------------------------------------------------------------------
# Spread (bps)
# ---------------------------------------------------------------------------


class TestSpreadBps:
    def test_positive(self, snapshot_df: pd.DataFrame) -> None:
        spread = compute_spread_bps(snapshot_df)
        assert (spread >= 0).all()

    def test_known_value(self) -> None:
        df = pd.DataFrame(
            {
                "bid_price_1": [99.99],
                "ask_price_1": [100.01],
                "mid_price": [100.0],
            }
        )
        spread = compute_spread_bps(df)
        # (0.02 / 100) * 10000 = 2.0 bps
        assert spread.iloc[0] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Kyle's lambda
# ---------------------------------------------------------------------------


class TestKylesLambda:
    def test_output_length(self, snapshot_df: pd.DataFrame) -> None:
        kl = compute_kyles_lambda(snapshot_df, window=50)
        assert len(kl) == len(snapshot_df)

    def test_name(self, snapshot_df: pd.DataFrame) -> None:
        kl = compute_kyles_lambda(snapshot_df, window=50)
        assert kl.name == "kyles_lambda"


# ---------------------------------------------------------------------------
# Trade flow aggression
# ---------------------------------------------------------------------------


class TestTradeFlowAggression:
    def test_with_trade_data(self, snapshot_df: pd.DataFrame) -> None:
        agg = compute_trade_flow_aggression(snapshot_df)
        assert len(agg) == len(snapshot_df)
        assert agg.name == "trade_aggression"

    def test_no_trade_data(self) -> None:
        """Should return NaN series when no trade data available."""
        df = _make_snapshot_df(n=20)
        df["last_trade_price"] = np.nan
        agg = compute_trade_flow_aggression(df)
        assert agg.isna().all()


# ---------------------------------------------------------------------------
# Cancellation ratio
# ---------------------------------------------------------------------------


class TestCancellationRatio:
    def test_non_negative(self, snapshot_df: pd.DataFrame) -> None:
        cr = compute_cancellation_ratio(snapshot_df)
        # Ratio should be >= 0 (or NaN)
        assert (cr.dropna() >= -1e-9).all()

    def test_output_length(self, snapshot_df: pd.DataFrame) -> None:
        cr = compute_cancellation_ratio(snapshot_df)
        assert len(cr) == len(snapshot_df)


# ---------------------------------------------------------------------------
# Realized volatility
# ---------------------------------------------------------------------------


class TestRealizedVolatility:
    def test_columns(self, snapshot_df: pd.DataFrame) -> None:
        rv = compute_realized_volatility(snapshot_df)
        for h in RVOL_HORIZONS:
            assert f"rvol_{h}s" in rv.columns

    def test_non_negative(self, snapshot_df: pd.DataFrame) -> None:
        rv = compute_realized_volatility(snapshot_df)
        for col in rv.columns:
            assert (rv[col].dropna() >= 0).all()

    def test_monotone_horizons(self, snapshot_df: pd.DataFrame) -> None:
        """Longer horizons should have higher (or equal) rvol on average."""
        rv = compute_realized_volatility(snapshot_df)
        means = [rv[f"rvol_{h}s"].mean() for h in RVOL_HORIZONS]
        # Each should be >= the previous (on average)
        for i in range(1, len(means)):
            assert means[i] >= means[i - 1] - 1e-9


# ---------------------------------------------------------------------------
# Return autocorrelation
# ---------------------------------------------------------------------------


class TestReturnAutocorrelation:
    def test_columns(self, snapshot_df: pd.DataFrame) -> None:
        ac = compute_return_autocorrelation(snapshot_df, window=50)
        for k in AUTOCORR_LAGS:
            assert f"ret_autocorr_{k}" in ac.columns

    def test_range(self, snapshot_df: pd.DataFrame) -> None:
        ac = compute_return_autocorrelation(snapshot_df, window=50)
        for col in ac.columns:
            vals = ac[col].dropna()
            if len(vals) > 0:
                assert vals.min() >= -1.0 - 1e-9
                assert vals.max() <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# Feature matrix assembly
# ---------------------------------------------------------------------------


class TestBuildFeatureMatrix:
    def test_shape(self, snapshot_df: pd.DataFrame) -> None:
        fm = build_feature_matrix(snapshot_df, include_vpin=False)
        assert fm.shape[0] == len(snapshot_df)
        assert fm.shape[1] > 0

    def test_no_nan(self, snapshot_df: pd.DataFrame) -> None:
        """After assembly, no NaN or inf values should remain."""
        fm = build_feature_matrix(snapshot_df, include_vpin=False)
        assert not fm.isna().any().any()
        assert not np.isinf(fm.values).any()

    def test_with_vpin(self, snapshot_df: pd.DataFrame) -> None:
        fm = build_feature_matrix(snapshot_df, include_vpin=True)
        assert "vpin" in fm.columns

    def test_expected_column_count(self, snapshot_df: pd.DataFrame) -> None:
        fm = build_feature_matrix(snapshot_df, include_vpin=False)
        # OFI: 3 depths × 3 (raw, zscore, velocity) = 9
        # CKS OFI: 3 depths × 2 (raw, zscore) = 6
        # book_imbalance, weighted_mid, spread_bps, kyles_lambda,
        # trade_aggression, cancellation_ratio = 6
        # rvol: 4 horizons = 4
        # ret_autocorr: 10 lags = 10
        expected = 9 + 6 + 6 + 4 + 10
        assert fm.shape[1] == expected

    def test_all_columns_finite(self, snapshot_df: pd.DataFrame) -> None:
        fm = build_feature_matrix(snapshot_df, include_vpin=False)
        assert np.all(np.isfinite(fm.values))

    def test_small_input(self, small_df: pd.DataFrame) -> None:
        """Should not crash on small inputs."""
        fm = build_feature_matrix(small_df, include_vpin=False)
        assert fm.shape[0] == len(small_df)
        assert not fm.isna().any().any()


# ---------------------------------------------------------------------------
# Causality of the feature matrix
# ---------------------------------------------------------------------------


class TestFeatureCausality:
    """No feature row may draw on data from a later row."""

    def test_leading_nan_is_neutral_not_back_filled(self, snapshot_df: pd.DataFrame) -> None:
        """Row 0 OFI is undefined (no previous book). It must become the
        neutral 0.0 placeholder, never row 1's future value."""
        fm = build_feature_matrix(snapshot_df, include_vpin=False)
        raw_row1_proxy = compute_ofi(snapshot_df, depths=[1])["ofi_1"].iloc[1]
        raw_row1_cks = compute_ofi_cks(snapshot_df, depths=[1])["ofi_cks_1"].iloc[1]

        assert fm["ofi_1"].iloc[0] == 0.0
        assert fm["ofi_cks_1"].iloc[0] == 0.0
        # Guard against a re-introduced bfill, which would copy row 1 back
        assert fm["ofi_1"].iloc[0] != pytest.approx(raw_row1_proxy)
        assert fm["ofi_cks_1"].iloc[0] != pytest.approx(raw_row1_cks)

    def test_only_the_warm_up_rows_miss_a_value_when_they_are_not_filled(
        self, snapshot_df: pd.DataFrame
    ) -> None:
        raw = build_feature_matrix(snapshot_df, standardize=False, fill_warmup=False)
        filled = build_feature_matrix(snapshot_df, standardize=False)
        first_complete = ZSCORE_WINDOW // 2 + 1

        complete = raw[HMM_FEATURE_COLS].notna().all(axis=1)
        assert complete.tolist() == [row >= first_complete for row in range(len(raw))]
        pd.testing.assert_frame_equal(raw.fillna(0.0), filled)

    def test_future_rows_do_not_change_past_features(self, snapshot_df: pd.DataFrame) -> None:
        """Truncating the input must not change any surviving feature row."""
        cut = 300
        full = build_feature_matrix(snapshot_df, include_vpin=False)
        prefix = build_feature_matrix(snapshot_df.iloc[:cut].copy(), include_vpin=False)
        pd.testing.assert_frame_equal(full.iloc[:cut], prefix)

    def test_vpin_bucket_volume_is_injectable(self, snapshot_df: pd.DataFrame) -> None:
        """The pipeline sizes VPIN buckets from the training segment, so the
        parameter must actually reach compute_vpin and change the result."""
        train_bucket = estimate_vpin_bucket_volume(snapshot_df.iloc[:350])
        full_bucket = estimate_vpin_bucket_volume(snapshot_df)
        assert train_bucket < full_bucket

        with_train = build_feature_matrix(
            snapshot_df, include_vpin=True, vpin_bucket_volume=train_bucket
        )
        with_full = build_feature_matrix(
            snapshot_df, include_vpin=True, vpin_bucket_volume=full_bucket
        )
        assert not np.allclose(with_train["vpin"].values, with_full["vpin"].values)

    def test_estimate_vpin_bucket_volume_uses_only_given_rows(
        self, snapshot_df: pd.DataFrame
    ) -> None:
        head = snapshot_df.iloc[:250].copy()
        inflated = snapshot_df.copy()
        inflated.loc[250:, "last_trade_qty"] *= 100
        assert estimate_vpin_bucket_volume(head) == pytest.approx(
            estimate_vpin_bucket_volume(inflated.iloc[:250])
        )

    def test_vpin_head_without_price_is_nan_not_back_filled(
        self, snapshot_df: pd.DataFrame
    ) -> None:
        """Rows before the first observed price have no causal VPIN value."""
        df = snapshot_df.copy()
        df.loc[:4, "mid_price"] = np.nan
        vpin = compute_vpin(df)
        assert vpin.iloc[:5].isna().all()


# ---------------------------------------------------------------------------
# HMM feature contract
# ---------------------------------------------------------------------------


class TestHMMFeatureCols:
    def test_all_hmm_features_are_produced(self, snapshot_df: pd.DataFrame) -> None:
        """A rename in the feature module must not silently shrink the HMM
        input: pipeline.py filters HMM_FEATURE_COLS against the matrix."""
        fm = build_feature_matrix(snapshot_df, include_vpin=True)
        missing = set(HMM_FEATURE_COLS) - set(fm.columns)
        assert not missing, f"HMM features absent from feature matrix: {missing}"

    def test_hmm_uses_canonical_ofi(self) -> None:
        """The canonical CKS OFI is the model input; the proxy is not."""
        assert "ofi_cks_1" in HMM_FEATURE_COLS
        assert "ofi_1" not in HMM_FEATURE_COLS


# ---------------------------------------------------------------------------
# Gaps in the bars
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cut", [1, 5, 60, 195])
def test_features_restart_after_a_gap(cut: int) -> None:
    """Each stretch gets the features it would get if it were the whole series."""
    df = _make_snapshot_df(200)
    options = {"standardize": False, "vpin_bucket_volume": 200.0}

    marked = build_feature_matrix(df, gaps=np.arange(200) == cut, **options)

    for part in (slice(None, cut), slice(cut, None)):
        alone = build_feature_matrix(df.iloc[part], **options)
        pd.testing.assert_frame_equal(marked.iloc[part], alone)


# ---------------------------------------------------------------------------
# A feature row depends only on bars up to that row
# ---------------------------------------------------------------------------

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
    matrix = build_feature_matrix(bars, standardize=False, vpin_bucket_volume=200.0)
    return matrix[HMM_FEATURE_COLS]


@pytest.mark.parametrize("cut", [20, 50, 120])
def test_features_of_a_prefix_equal_the_prefix_of_the_features(cut):
    bars = _bars()

    pd.testing.assert_frame_equal(_model_input(bars.head(cut)), _model_input(bars).head(cut))


def test_first_two_rows_do_not_depend_on_bar_two():
    bars = _bars()
    changed = bars.copy()
    moved = [
        c for c in bars.columns if c == "mid_price" or c.startswith(("bid_price", "ask_price"))
    ]
    changed.loc[2, moved] += 3.0
    changed.loc[2, ["bid_qty_1", "ask_qty_1"]] = 400.0

    pd.testing.assert_frame_equal(_model_input(changed).head(2), _model_input(bars).head(2))


@pytest.mark.parametrize("n_known", [1, 2, 3, 5, 11, 60, 199])
def test_no_feature_row_depends_on_later_bars(n_known):
    """Replace every bar after the first *n_known* and compare all features, over a gap too."""
    bars = _bars()
    changed = bars.copy()
    later = changed.index[n_known:]
    rng = np.random.default_rng(n_known)
    prices = [c for c in bars.columns if c == "mid_price" or "_price_" in c]
    sizes = [c for c in bars.columns if "_qty_" in c]
    changed.loc[later, prices] += rng.normal(0, 3, (len(later), 1))
    changed.loc[later, sizes] = rng.uniform(1, 400, (len(later), len(sizes)))
    gaps = np.arange(N_BARS) == 100

    before, after = (
        build_feature_matrix(frame, standardize=False, vpin_bucket_volume=200.0, gaps=gaps)
        for frame in (bars, changed)
    )

    pd.testing.assert_frame_equal(after.head(n_known), before.head(n_known))


# ---------------------------------------------------------------------------
# Features worked out by hand
# ---------------------------------------------------------------------------


def _trades(n: int = 200, slope: float = 0.01) -> pd.DataFrame:
    """Trades that each move the mid price by *slope* times their signed root volume."""
    rng = np.random.default_rng(1)
    signs = rng.choice([1.0, -1.0], n)
    volumes = rng.uniform(1, 100, n)
    return pd.DataFrame(
        {
            "mid_price": 100.0 + np.cumsum(slope * signs * np.sqrt(volumes)),
            "last_trade_side": np.where(signs > 0, "buy", "sell"),
            "last_trade_qty": volumes,
        }
    )


def test_kyles_lambda_is_the_price_change_per_root_volume():
    slopes = compute_kyles_lambda(_trades(), window=50)

    np.testing.assert_allclose(slopes.iloc[60:], 0.01)


def test_kyles_lambda_ignores_rows_without_a_price_change():
    trades = _trades(400)
    trades.loc[np.random.default_rng(2).random(400) < 0.1, "mid_price"] = np.nan

    slopes = compute_kyles_lambda(trades, window=100)

    np.testing.assert_allclose(slopes.iloc[101:], 0.01)


def test_kyles_lambda_keeps_the_volume_of_the_first_row():
    trades = pd.DataFrame(
        {
            "mid_price": [10.0, 11.0, 10.0, 12.0],
            "last_trade_side": ["buy", "buy", "sell", "buy"],
            "last_trade_qty": [4.0, 1.0, 1.0, 4.0],
        }
    )

    # x = 2, 1, -1, 2 and y = -, 1, -1, 2: (2 - 1 * 2/3) / (2.5 - 1)
    assert compute_kyles_lambda(trades, window=4).iloc[-1] == pytest.approx(8 / 9)


def test_cancellation_ratio_is_the_lost_volume_over_the_resting_volume():
    df = pd.DataFrame(
        0.0,
        index=range(3),
        columns=[f"{side}_qty_{i}" for side in ("bid", "ask") for i in range(1, N_LEVELS + 1)],
    )
    df["bid_qty_1"] = [50.0, 30.0, 40.0]
    df["ask_qty_10"] = [50.0, 30.0, 40.0]

    # Totals 100, 60, 80: 40 lost out of 240; the gain of 20 does not count
    assert compute_cancellation_ratio(df).iloc[-1] == pytest.approx(40 / 240)


def test_realized_volatility_is_the_root_of_the_squared_returns():
    df = pd.DataFrame({"mid_price": 100.0 * np.exp([0.0, 0.05, 0.08, 0.04])})

    rvol = compute_realized_volatility(df, horizons=[2])["rvol_2s"]

    np.testing.assert_allclose(rvol.iloc[2:], [np.hypot(0.05, 0.03), np.hypot(0.03, 0.04)])


def test_a_volatility_horizon_counts_rows_and_not_seconds():
    returns = np.random.default_rng(0).normal(0, 0.001, 200)
    df = pd.DataFrame(
        {
            "timestamp": np.arange(200) * 5_000_000,
            "mid_price": 100.0 * np.exp(np.cumsum(returns)),
        }
    )

    rvol = compute_realized_volatility(df)["rvol_60s"].iloc[-1]

    assert rvol == pytest.approx(np.sqrt(np.sum(returns[-60:] ** 2)))


def test_the_return_after_a_missing_mid_price_covers_the_whole_move():
    df = pd.DataFrame({"mid_price": [100.0, np.nan, 101.0]})

    rvol = compute_realized_volatility(df, horizons=[1])["rvol_1s"]

    assert rvol.iloc[2] == pytest.approx(np.log(101 / 100))


def test_a_missing_mid_price_keeps_the_last_one_in_the_autocorrelation():
    moves = np.random.default_rng(0).normal(0, 0.001, 40)
    held = pd.DataFrame({"mid_price": 100.0 * np.exp(np.cumsum(moves))})
    held.loc[20, "mid_price"] = held["mid_price"][19]
    missing = held.copy()
    missing.loc[20, "mid_price"] = np.nan

    pd.testing.assert_frame_equal(
        compute_return_autocorrelation(missing, lags=[1, 2], window=10),
        compute_return_autocorrelation(held, lags=[1, 2], window=10),
    )


def test_autocorrelation_of_returns_that_change_sign_on_every_row():
    returns = np.tile([0.01, -0.01], 20)
    df = pd.DataFrame({"mid_price": 100.0 * np.exp(np.cumsum(returns))})

    autocorr = compute_return_autocorrelation(df, lags=[1, 2], window=10)

    np.testing.assert_allclose(autocorr["ret_autocorr_1"].iloc[15:], -1.0)
    np.testing.assert_allclose(autocorr["ret_autocorr_2"].iloc[15:], 1.0)


def test_aggression_is_the_share_of_trades_at_the_opposite_quote():
    """Five trades among rows without one: three at the quote, two inside the spread."""
    df = pd.DataFrame({"bid_price_1": 99.0, "ask_price_1": 101.0}, index=range(8))
    df["last_trade_price"] = [np.nan, 101.0, np.nan, 99.0, 100.0, 100.0, 102.0, np.nan]
    df["last_trade_side"] = ["", "buy", "", "sell", "buy", "sell", "buy", ""]

    assert compute_trade_flow_aggression(df).iloc[-1] == pytest.approx(0.6)


def test_vpin_is_high_for_one_way_flow_and_low_for_balanced_flow():
    n = 400
    steps = np.random.default_rng(0).uniform(0.5, 1.5, n)
    signs = np.tile([1.0, -1.0], n // 2)
    one_way, balanced = (
        compute_vpin(
            pd.DataFrame(
                {
                    "mid_price": 1000.0 + np.cumsum(moves),
                    "bid_qty_1": 1000.0,
                    "ask_qty_1": 1000.0,
                }
            ),
            bucket_volume=20_000.0,
        ).iloc[-1]
        for moves in (steps, steps * signs)
    )

    assert one_way > 0.6
    assert balanced < 0.2


def test_ofi_velocity_is_the_change_of_the_ofi():
    df = pd.DataFrame({"bid_qty_1": [10.0, 14.0, 13.0], "ask_qty_1": [10.0, 10.0, 10.0]})

    # OFI 4, then -1
    assert compute_ofi(df, depths=[1])["ofi_1_velocity"].iloc[2] == pytest.approx(-5.0)


# ---------------------------------------------------------------------------
# Windows, errors and empty input
# ---------------------------------------------------------------------------

OFI_ZSCORES = [f"{name}_{d}_zscore" for name in ("ofi", "ofi_cks") for d in OFI_DEPTHS]


def test_the_window_reaches_the_order_flow_z_scores(snapshot_df: pd.DataFrame) -> None:
    default, wide, short = (
        build_feature_matrix(snapshot_df, include_vpin=False, **options)[OFI_ZSCORES]
        for options in ({}, {"zscore_window": 300}, {"zscore_window": 50})
    )

    pd.testing.assert_frame_equal(default, wide)
    for name in OFI_ZSCORES:
        assert not np.allclose(short[name], wide[name])
    raw = compute_ofi_cks(snapshot_df)["ofi_cks_1"]
    last = (raw.iloc[-1] - raw.iloc[-50:].mean()) / raw.iloc[-50:].std()
    assert short["ofi_cks_1_zscore"].iloc[-1] == pytest.approx(last)


def test_an_error_in_vpin_reaches_the_caller(monkeypatch, small_df: pd.DataFrame) -> None:
    def fail(*args, **kwargs):
        raise RuntimeError("no VPIN")

    monkeypatch.setattr(features, "compute_vpin", fail)

    with pytest.raises(RuntimeError, match="no VPIN"):
        build_feature_matrix(small_df)


def test_order_flow_of_no_rows_is_empty(snapshot_df: pd.DataFrame) -> None:
    assert compute_ofi_cks(snapshot_df.head(0)).empty
