"""Microstructure feature computations.

Computes OFI (multi-level, both a simple volume-delta proxy and the
canonical price-conditioned Cont-Kukanov-Stoikov formulation), VPIN,
book imbalance, weighted mid-price, spread, Kyle's lambda, trade flow
aggression, cancellation ratio, realized volatility, and return
autocorrelation.
"""

import logging
import math

import numpy as np
import pandas as pd

# flowrisk uses np.math (removed in NumPy 2.0); shim it back in.
if not hasattr(np, "math"):
    np.math = math  # type: ignore[attr-defined]

from flowrisk.toxicity.vpin import BulkVPIN, BulkVPINConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_LEVELS = 10
OFI_DEPTHS = [1, 5, 10]
ZSCORE_WINDOW = 300  # 5 minutes at 1-second resolution
RVOL_HORIZONS = [1, 10, 60, 300]
AUTOCORR_LAGS = list(range(1, 11))


# ---------------------------------------------------------------------------
# Helper: rolling z-score
# ---------------------------------------------------------------------------


def _rolling_zscore(series: pd.Series, window: int = ZSCORE_WINDOW) -> pd.Series:
    """Z-score normalise *series* using a trailing rolling window."""
    mu = series.rolling(window, min_periods=1).mean()
    sigma = series.rolling(window, min_periods=1).std()
    sigma = sigma.replace(0, np.nan)
    return (series - mu) / sigma


# ---------------------------------------------------------------------------
# 2.1  Order Flow Imbalance (OFI)
# ---------------------------------------------------------------------------


def compute_ofi(
    df: pd.DataFrame,
    depths: list[int] | None = None,
    window: int = ZSCORE_WINDOW,
) -> pd.DataFrame:
    """Compute OFI at multiple depths with z-score normalisation and velocity.

    OFI_t = Σ_{i=1}^{depth} [ΔV^{bid}_{t,i} − ΔV^{ask}_{t,i}]

    Parameters
    ----------
    df : DataFrame with columns bid_qty_1..N, ask_qty_1..N.
    depths : list of depth levels (default [1, 5, 10]).
    window : rows in the rolling window of the z-scores.

    Returns
    -------
    DataFrame indexed like *df* with columns:
        ofi_{d}, ofi_{d}_zscore, ofi_{d}_velocity  for each depth d.
    """
    if depths is None:
        depths = OFI_DEPTHS

    result = pd.DataFrame(index=df.index)
    for d in depths:
        bid_cols = [f"bid_qty_{i}" for i in range(1, d + 1)]
        ask_cols = [f"ask_qty_{i}" for i in range(1, d + 1)]

        bid_sum = df[bid_cols].sum(axis=1)
        ask_sum = df[ask_cols].sum(axis=1)

        delta_bid = bid_sum.diff()
        delta_ask = ask_sum.diff()

        ofi = delta_bid - delta_ask
        result[f"ofi_{d}"] = ofi
        result[f"ofi_{d}_zscore"] = _rolling_zscore(ofi, window)
        result[f"ofi_{d}_velocity"] = ofi.diff()

    return result


def compute_ofi_cks(
    df: pd.DataFrame,
    depths: list[int] | None = None,
    window: int = ZSCORE_WINDOW,
) -> pd.DataFrame:
    """Canonical Cont-Kukanov-Stoikov order flow imbalance.

    Unlike the simple proxy in :func:`compute_ofi` (change in total resting
    volume), the canonical formulation conditions each level's contribution
    on the direction of the price move at that level (Cont, Kukanov &
    Stoikov, 2014, eq. for e_n):

        e^bid_t = q^bid_t * 1{p^bid_t >= p^bid_{t-1}}
                  - q^bid_{t-1} * 1{p^bid_t <= p^bid_{t-1}}
        e^ask_t = q^ask_t * 1{p^ask_t <= p^ask_{t-1}}
                  - q^ask_{t-1} * 1{p^ask_t >= p^ask_{t-1}}

        OFI_t = sum over levels of (e^bid_t - e^ask_t)

    A bid price improvement counts the full new queue as buying pressure; a
    bid price drop counts the full vanished queue as selling pressure; an
    unchanged price contributes the net queue-size change. The paper defines
    this at the best level; applying it per level and summing across the top
    *depth* levels is the standard multi-level extension.

    Parameters
    ----------
    df : DataFrame with columns bid_price_i, bid_qty_i, ask_price_i,
        ask_qty_i for i in 1..max(depths).
    depths : list of depth levels (default [1, 5, 10]).
    window : rows in the rolling window of the z-scores.

    Returns
    -------
    DataFrame indexed like *df* with columns:
        ofi_cks_{d}, ofi_cks_{d}_zscore  for each depth d.
        The first row is NaN (no previous book state).
    """
    if depths is None:
        depths = OFI_DEPTHS

    max_depth = max(depths)
    level_ofi: dict[int, np.ndarray] = {}
    for i in range(1, max_depth + 1):
        bp = df[f"bid_price_{i}"].values
        ap = df[f"ask_price_{i}"].values
        # Missing levels carry NaN qty; treat an absent queue as size 0.
        bq = np.nan_to_num(df[f"bid_qty_{i}"].values.astype(np.float64), nan=0.0)
        aq = np.nan_to_num(df[f"ask_qty_{i}"].values.astype(np.float64), nan=0.0)

        bp_prev = np.roll(bp, 1)
        bq_prev = np.roll(bq, 1)
        ap_prev = np.roll(ap, 1)
        aq_prev = np.roll(aq, 1)

        # NaN comparisons evaluate False, so missing levels contribute 0.
        with np.errstate(invalid="ignore"):
            e_bid = np.where(bp >= bp_prev, bq, 0.0) - np.where(bp <= bp_prev, bq_prev, 0.0)
            e_ask = np.where(ap <= ap_prev, aq, 0.0) - np.where(ap >= ap_prev, aq_prev, 0.0)
        contrib = e_bid - e_ask
        contrib[:1] = np.nan  # no previous book state at the first row
        level_ofi[i] = contrib

    result = pd.DataFrame(index=df.index)
    for d in depths:
        total = np.sum([level_ofi[i] for i in range(1, d + 1)], axis=0)
        ofi = pd.Series(total, index=df.index)
        result[f"ofi_cks_{d}"] = ofi
        result[f"ofi_cks_{d}_zscore"] = _rolling_zscore(ofi, window)

    return result


# ---------------------------------------------------------------------------
# 2.2  VPIN (flowrisk)
# ---------------------------------------------------------------------------


def _vpin_volumes(df: pd.DataFrame) -> np.ndarray:
    """Per-bar volumes for VPIN: real trade sizes if present, else a
    top-of-book depth proxy, (bid_qty_1 + ask_qty_1) / 2.

    Tardis book_snapshot files carry no trades, so the default pipeline
    always takes the depth proxy: resting size at the touch, not traded
    volume. Cleaned of NaN/inf and clipped non-negative."""
    if "last_trade_qty" in df.columns and df["last_trade_qty"].notna().any():
        volumes = df["last_trade_qty"].fillna(0).values.astype(float)
    else:
        volumes = (df["bid_qty_1"] + df["ask_qty_1"]).values.astype(float) / 2.0
    volumes = np.nan_to_num(volumes, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(volumes, 0.0, None)


def estimate_vpin_bucket_volume(df: pd.DataFrame, n_buckets_per_series: int = 50) -> float:
    """Bucket size for VPIN, derived from *df*'s total volume.

    Exposed separately so a walk-forward caller can size buckets from the
    training segment alone: bucket volume is a full-sample statistic of
    whatever frame it is given, so passing the whole series would leak
    held-out volume into every VPIN value (including train rows).
    """
    total_vol = float(np.nansum(_vpin_volumes(df)))
    return max(total_vol / float(n_buckets_per_series), 1.0)


def compute_vpin(
    df: pd.DataFrame,
    bucket_volume: float | None = None,
    n_buckets: int = 20,
) -> pd.Series:
    """Compute VPIN using the flowrisk library.

    Volume is split into buy and sell parts by flowrisk's bulk volume
    classification (no tick rule, and trade sides are not used): each bar's
    buy fraction is the standard normal CDF of its mid_price change divided
    by a running volatility estimate of those changes. The per-bar volume
    comes from :func:`_vpin_volumes`, which is a top-of-book depth proxy on
    snapshot data.

    flowrisk rounds each bar's buy volume down to a whole unit and counts
    the remainder as sell volume, so the result depends on the volume unit.
    With per-bar sizes of a few coins the floor pushes much of the volume
    to the sell side and raises VPIN; the same book with every size
    multiplied by 1000 gives a much lower VPIN. Compare VPIN levels only
    across inputs that share a volume unit.

    Volume buckets are sized from *bucket_volume*; when it is None the size
    is derived from this frame's own total volume, which is a full-sample
    statistic. Pass a training-segment estimate from
    :func:`estimate_vpin_bucket_volume` to keep the feature causal.

    Rows before the first valid mid price yield NaN rather than being
    back-filled from a future price. So do the first rows, which flowrisk
    uses to start its volatility estimate and then fills with the first
    VPIN it computes: that value belongs to a later bar.

    Returns a Series aligned to df.index.
    """
    price_series = df["mid_price"].astype(float)
    volumes = _vpin_volumes(df)

    # Forward-fill only: back-filling leading gaps would pull a future
    # price into warm-up rows. Those rows are masked out of the result
    # below instead.
    first_valid = price_series.first_valid_index()
    n_head_invalid = 0 if first_valid is None else int(df.index.get_loc(first_valid))
    prices = price_series.ffill().values.astype(float)
    if n_head_invalid > 0:
        # flowrisk cannot ingest NaN; substitute the first valid price for
        # the head rows and discard their VPIN output afterwards.
        prices[:n_head_invalid] = prices[n_head_invalid]

    if np.sum(np.isfinite(prices)) < 10:
        logger.warning("Too few valid prices for VPIN")
        return pd.Series(np.nan, index=df.index, name="vpin")

    # Break identical consecutive prices with sub-tick noise to avoid
    # NaN in flowrisk's PnL volatility estimate (division by zero when
    # consecutive prices are equal from forward-fill resampling). The
    # scale is relative per row, so no full-sample statistic is involved.
    noise_scale = np.maximum(np.abs(prices), 1.0) * 1e-10
    prices = prices + np.random.default_rng(42).normal(0, 1.0, len(prices)) * noise_scale

    if bucket_volume is None:
        bucket_volume = estimate_vpin_bucket_volume(df)

    # Build the time-bar DataFrame expected by flowrisk
    time_bars = pd.DataFrame(
        {
            "time": range(len(prices)),
            "price": prices,
            "volume": volumes,
        }
    )

    cfg = BulkVPINConfig()
    cfg.BUCKET_MAX_VOLUME = float(bucket_volume)
    cfg.N_BUCKET_OR_BUCKET_DECAY = n_buckets
    cfg.TIME_BAR_TIME_STAMP_COL_NAME = "time"
    cfg.TIME_BAR_PRICE_COL_NAME = "price"
    cfg.TIME_BAR_VOLUME_COL_NAME = "volume"
    cfg.N_TIME_BAR_FOR_INITIALIZATION = min(2, max(len(time_bars) - 2, 1))

    estimator = BulkVPIN(cfg)
    vpin_df = estimator.estimate(time_bars)

    # flowrisk may return fewer rows than input; align to original index
    vpin_vals = vpin_df["vpin"].values
    if len(vpin_vals) < len(df):
        padded = np.full(len(df), np.nan)
        padded[: len(vpin_vals)] = vpin_vals
        vpin_vals = padded
    elif len(vpin_vals) > len(df):
        vpin_vals = vpin_vals[: len(df)]

    vpin_series = pd.Series(vpin_vals, index=df.index, name="vpin")
    # Rows without an observed price yet, and flowrisk's initialization rows,
    # have nothing causal to report.
    n_warmup = max(n_head_invalid, cfg.N_TIME_BAR_FOR_INITIALIZATION)
    vpin_series.iloc[:n_warmup] = np.nan
    return vpin_series


# ---------------------------------------------------------------------------
# 2.3  Additional microstructure features
# ---------------------------------------------------------------------------


def compute_book_imbalance(df: pd.DataFrame, depth: int = N_LEVELS) -> pd.Series:
    """(V_bid − V_ask) / (V_bid + V_ask) at top *depth* levels."""
    bid_cols = [f"bid_qty_{i}" for i in range(1, depth + 1)]
    ask_cols = [f"ask_qty_{i}" for i in range(1, depth + 1)]
    v_bid = df[bid_cols].sum(axis=1)
    v_ask = df[ask_cols].sum(axis=1)
    denom = v_bid + v_ask
    denom = denom.replace(0, np.nan)
    return ((v_bid - v_ask) / denom).rename("book_imbalance")


def compute_weighted_mid(df: pd.DataFrame) -> pd.Series:
    """(ask_1 × bid_qty_1 + bid_1 × ask_qty_1) / (bid_qty_1 + ask_qty_1)."""
    num = df["ask_price_1"] * df["bid_qty_1"] + df["bid_price_1"] * df["ask_qty_1"]
    denom = df["bid_qty_1"] + df["ask_qty_1"]
    denom = denom.replace(0, np.nan)
    return (num / denom).rename("weighted_mid")


def compute_spread_bps(df: pd.DataFrame) -> pd.Series:
    """Spread in basis points: (ask_1 − bid_1) / mid × 10000."""
    mid = df["mid_price"].replace(0, np.nan)
    return (((df["ask_price_1"] - df["bid_price_1"]) / mid) * 10_000).rename("spread_bps")


def compute_kyles_lambda(
    df: pd.DataFrame,
    window: int = ZSCORE_WINDOW,
) -> pd.Series:
    """Rolling regression slope of ΔP on signed √volume (Kyle's λ).

    Uses last_trade_qty and last_trade_side when available, else proxies
    from mid-price direction and top-of-book volume.

    Limitation: book snapshot data carry no trade side, so the default
    pipeline always takes the tick-rule fallback, where the sign is
    sign(ΔP) of the same mid-price change used as the dependent variable.
    The regressor then shares its sign with ΔP, so the slope is pushed
    toward positive values by construction and reads more like the size of
    mid-price moves relative to top-of-book depth than like the price
    impact of signed order flow.
    """
    delta_p = df["mid_price"].diff()

    # Trade sign: +1 for buys, −1 for sells; fall back to tick rule
    sign = pd.Series(0.0, index=df.index)
    if "last_trade_side" in df.columns:
        mapped = df["last_trade_side"].map({"buy": 1.0, "sell": -1.0})
        if mapped.notna().sum() > len(df) * 0.1:
            sign = mapped.fillna(0.0)
    # Tick rule fallback when trade-side data is missing or sparse. Note
    # that this sign comes from delta_p itself, the dependent variable below.
    if (sign == 0).all():
        sign = np.sign(delta_p).fillna(0.0)

    if "last_trade_qty" in df.columns and df["last_trade_qty"].notna().any():
        vol = df["last_trade_qty"].fillna(0)
    else:
        vol = (df["bid_qty_1"] + df["ask_qty_1"]) / 2.0

    signed_sqrt_vol = sign * np.sqrt(vol.abs() if hasattr(vol, "abs") else np.abs(vol))

    # Rolling OLS slope: cov(x, y) / var(x), over the rows with a price change.
    # The first row has none by construction and stays in the means of x.
    no_change = delta_p.isna()
    no_change.iloc[:1] = False
    x = signed_sqrt_vol.mask(no_change)
    y = delta_p

    xy_mean = (x * y).rolling(window, min_periods=max(window // 2, 2)).mean()
    x_mean = x.rolling(window, min_periods=max(window // 2, 2)).mean()
    y_mean = y.rolling(window, min_periods=max(window // 2, 2)).mean()
    x2_mean = (x**2).rolling(window, min_periods=max(window // 2, 2)).mean()

    cov_xy = xy_mean - x_mean * y_mean
    var_x = x2_mean - x_mean**2
    var_x = var_x.replace(0, np.nan)

    return (cov_xy / var_x).rename("kyles_lambda")


def compute_trade_flow_aggression(df: pd.DataFrame) -> pd.Series:
    """Fraction of trades at or beyond the opposite quote (rolling 300 rows).

    A trade is aggressive if a buy occurs at or above ask_1 (or a sell
    at or below bid_1). Rows without a trade do not count. This needs
    last_trade_price and last_trade_side. Without trade prices the result is
    all NaN, and book snapshot data carry no trades, so in the default
    pipeline this column is NaN and :func:`build_feature_matrix` fills it with
    0.0: it is a constant-zero placeholder there, not a proxy computed from
    snapshots.
    """
    if "last_trade_price" not in df.columns or df["last_trade_price"].isna().all():
        return pd.Series(np.nan, index=df.index, name="trade_aggression")

    price = df["last_trade_price"]
    side = df.get("last_trade_side", pd.Series("", index=df.index))

    is_aggressive = pd.Series(np.nan, index=df.index)
    buy_mask = side == "buy"
    sell_mask = side == "sell"
    is_aggressive.loc[buy_mask] = (price[buy_mask] >= df.loc[buy_mask, "ask_price_1"]).astype(float)
    is_aggressive.loc[sell_mask] = (price[sell_mask] <= df.loc[sell_mask, "bid_price_1"]).astype(
        float
    )

    return is_aggressive.rolling(ZSCORE_WINDOW, min_periods=1).mean().rename("trade_aggression")


def compute_cancellation_ratio(df: pd.DataFrame) -> pd.Series:
    """Proxy cancellation ratio from rolling volume decrease.

    True cancellation data requires order-level feed.  We approximate by
    measuring the fraction of disappeared volume across all levels over
    a rolling window.
    """
    bid_cols = [f"bid_qty_{i}" for i in range(1, N_LEVELS + 1)]
    ask_cols = [f"ask_qty_{i}" for i in range(1, N_LEVELS + 1)]
    total_vol = df[bid_cols + ask_cols].sum(axis=1)
    vol_decrease = (-total_vol.diff()).clip(lower=0)
    total_abs = total_vol.rolling(ZSCORE_WINDOW, min_periods=1).sum()
    total_abs = total_abs.replace(0, np.nan)
    cancel = vol_decrease.rolling(ZSCORE_WINDOW, min_periods=1).sum() / total_abs
    return cancel.rename("cancellation_ratio")


def compute_realized_volatility(
    df: pd.DataFrame,
    horizons: list[int] | None = None,
) -> pd.DataFrame:
    """√(Σ r²_i) of one-row log returns at multiple horizons.

    A horizon counts rows, whatever the time between them: ``rvol_60s`` covers
    60 rows, which are 60 seconds only on 1-second bars. A row without a mid
    price keeps the last one, so the next price carries the whole move.
    """
    if horizons is None:
        horizons = RVOL_HORIZONS
    mid = df["mid_price"].ffill()
    log_ret = np.log(mid / mid.shift(1))
    result = pd.DataFrame(index=df.index)
    for h in horizons:
        r2_sum = (log_ret**2).rolling(h, min_periods=1).sum()
        result[f"rvol_{h}s"] = np.sqrt(r2_sum)
    return result


def compute_return_autocorrelation(
    df: pd.DataFrame,
    lags: list[int] | None = None,
    window: int = ZSCORE_WINDOW,
) -> pd.DataFrame:
    """Rolling autocorrelation of one-row log returns at lags 1..10.

    A row without a mid price keeps the last one, so the next price carries the
    whole move.
    """
    if lags is None:
        lags = AUTOCORR_LAGS
    mid = df["mid_price"].ffill()
    log_ret = np.log(mid / mid.shift(1))
    result = pd.DataFrame(index=df.index)
    for k in lags:
        shifted = log_ret.shift(k)
        result[f"ret_autocorr_{k}"] = log_ret.rolling(
            window, min_periods=max(window // 2, k + 2)
        ).corr(shifted)
    return result


# ---------------------------------------------------------------------------
# 2.4  Feature matrix assembly
# ---------------------------------------------------------------------------


def build_feature_matrix(
    df: pd.DataFrame,
    zscore_window: int = ZSCORE_WINDOW,
    include_vpin: bool = True,
    standardize: bool = True,
    vpin_bucket_volume: float | None = None,
    gaps: np.ndarray | None = None,
    fill_warmup: bool = True,
) -> pd.DataFrame:
    """Assemble all features into a (T, F) matrix.

    Parameters
    ----------
    df : Snapshot DataFrame from book_reconstructor
         (columns: timestamp, mid_price, spread, bid/ask_price/qty_1..10).
    zscore_window : rows in the rolling window of the z-scores, of Kyle's
        lambda and of the return autocorrelations.
    include_vpin : if True, compute VPIN (can be slow on large data).
    standardize : if True, apply rolling z-score to all features.  Set to
        False when the consumer (e.g. HMM) applies its own standardisation;
        double-normalising removes the heteroscedasticity that the HMM needs
        to distinguish regimes.
    vpin_bucket_volume : VPIN volume-bucket size.  When None it is derived
        from *df*'s own total volume, a full-sample statistic; walk-forward
        callers should pass an estimate from the training segment (see
        :func:`estimate_vpin_bucket_volume`) so VPIN stays causal.
    gaps : boolean mask of the rows that follow missing data (see
        :func:`src.data_loader.gap_before`).  Every feature restarts at such
        a row, as it does at the first one, so no window spans the gap.
    fill_warmup : if True, a value whose window is not filled yet is 0.0.  If
        False, it stays missing, so a model can be fitted without those rows.

    Returns
    -------
    DataFrame of shape (T, F) with all computed features.

    Raises
    ------
    ValueError
        If *df* holds fewer than ``N_LEVELS`` book levels a side.
    """
    depth = min(
        sum(f"{side}_qty_{level}" in df.columns for level in range(1, N_LEVELS + 1))
        for side in ("bid", "ask")
    )
    if depth < N_LEVELS:
        raise ValueError(
            f"The snapshots hold {depth} book levels a side, but the features need "
            f"{N_LEVELS}. Use a deeper data type such as book_snapshot_25."
        )

    if gaps is not None and np.any(gaps):
        if vpin_bucket_volume is None:
            vpin_bucket_volume = estimate_vpin_bucket_volume(df)
        stretches = [
            build_feature_matrix(
                stretch,
                zscore_window=zscore_window,
                include_vpin=include_vpin,
                standardize=standardize,
                vpin_bucket_volume=vpin_bucket_volume,
                fill_warmup=fill_warmup,
            )
            for _, stretch in df.groupby(np.cumsum(gaps))
        ]
        return pd.concat(stretches)

    parts: list[pd.DataFrame | pd.Series] = []

    # OFI (multi-depth, already z-scored internally)
    ofi = compute_ofi(df, window=zscore_window)
    parts.append(ofi)

    # Canonical Cont-Kukanov-Stoikov OFI (price-conditioned per level)
    parts.append(compute_ofi_cks(df, window=zscore_window))

    # VPIN
    if include_vpin:
        parts.append(compute_vpin(df, bucket_volume=vpin_bucket_volume))

    # Book imbalance
    parts.append(compute_book_imbalance(df))

    # Weighted mid-price
    parts.append(compute_weighted_mid(df))

    # Spread (bps)
    parts.append(compute_spread_bps(df))

    # Kyle's lambda
    parts.append(compute_kyles_lambda(df, window=zscore_window))

    # Trade flow aggression
    parts.append(compute_trade_flow_aggression(df))

    # Cancellation ratio
    parts.append(compute_cancellation_ratio(df))

    # Realized volatility (multi-horizon)
    parts.append(compute_realized_volatility(df))

    # Return autocorrelation (k=1..10)
    parts.append(compute_return_autocorrelation(df, window=zscore_window))

    # Concatenate
    features = pd.concat(parts, axis=1)

    # ---- Optional rolling z-score standardisation -------------------------
    if standardize:
        ofi_zscore_cols = [c for c in features.columns if c.endswith("_zscore")]
        cols_to_standardise = [c for c in features.columns if c not in ofi_zscore_cols]

        for col in cols_to_standardise:
            features[col] = _rolling_zscore(features[col], window=zscore_window)

    # ---- NaN / inf handling -----------------------------------------------
    # Forward-fill only: backward-filling would leak future values into the
    # warm-up rows (lookahead). Remaining leading NaNs (rolling-window and
    # VPIN warm-up) have no causal value; 0.0 only holds their place.
    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    features.ffill(inplace=True)
    if fill_warmup:
        features.fillna(0.0, inplace=True)

    logger.info(
        "Feature matrix assembled: shape %s, columns: %s",
        features.shape,
        list(features.columns),
    )
    return features


# Curated subset of features for HMM regime detection.
# Keeping this small avoids the curse of dimensionality with full-covariance HMMs.
# ofi_cks_1 is the canonical price-conditioned OFI; the simple proxy (ofi_1)
# is still computed for comparison and dashboard display.
HMM_FEATURE_COLS = [
    "ofi_cks_1",
    "vpin",
    "book_imbalance",
    "spread_bps",
    "kyles_lambda",
    "rvol_1s",
    "rvol_60s",
    "ret_autocorr_1",
]
