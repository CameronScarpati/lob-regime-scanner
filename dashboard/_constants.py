"""Shared constants for the LOB Regime Scanner dashboard."""

REGIME_NAMES = {0: "Quiet", 1: "Trending", 2: "Toxic"}

# Refined palette: softer, publication-friendly colours that remain
# distinguishable on dark backgrounds and in print (colour-blind safe).
REGIME_COLORS = {
    0: "#4CAF82",  # muted sage green  (Quiet)
    1: "#5C9CF5",  # soft cornflower   (Trending)
    2: "#EF6C6C",  # muted coral red   (Toxic)
}

# Semi-transparent fills for regime backgrounds
REGIME_FILLS = {
    0: "rgba(76,175,130,0.10)",
    1: "rgba(92,156,245,0.10)",
    2: "rgba(239,108,108,0.10)",
}

# When the backtest closes a position (see src.backtest.run_backtest)
EXIT_RULE = "close on Toxic or Quiet, or once the trade has lost more than 0.002 net"

# Shown at the top of the page in demo mode only
DEMO_NOTICE = (
    "Demo: the regimes, features and P&L are random numbers; no model is "
    "fitted and no rule is traded. The panel texts describe the real pipeline."
)

# ── Panel descriptions (educational) ──
PANEL_DESCRIPTIONS = {
    "heatmap": (
        "Resting limit-order volume across price levels over time. "
        "Bright regions indicate liquidity clusters; the dotted line "
        "tracks the mid-price. In demo mode, diamond markers flag large "
        "trades (top 10 percentile by size); snapshot files hold no trades."
    ),
    "regime_probs": (
        "Posterior state probabilities from a 3-state Gaussian HMM "
        "fitted to order-book features (OFI, VPIN, spread, volatility). "
        "Regimes are not predefined -- they are learned by the model and "
        "reordered by variance (Quiet = lowest, Toxic = highest). "
        "The transition matrix (right) shows the estimated probability "
        "of switching between regimes in one time step."
    ),
    "depth_surface": (
        "Gaussian-smoothed 3-D view of resting volume (z-axis) across "
        "price levels from mid (x-axis) and time (y-axis). Surface "
        "colour encodes side: green for bids, red for asks, revealing "
        "asymmetric liquidity provision across the book."
    ),
    "diagnostics": (
        "Key microstructure indicators: VPIN (Volume-synchronised "
        "Probability of Informed Trading), OFI (Order Flow Imbalance), "
        "Kyle's \u03bb (price impact coefficient via rolling OLS), "
        "quoted spread, and cumulative PnL from an illustrative "
        "regime-aware strategy (see the Strategy Performance bar above for "
        "the execution and cost assumptions behind this run). "
        "While flat, the strategy enters in the OFI direction on any "
        "Trending bar, except right after a Toxic bar or during a cooldown. "
        f"Exit rule: {EXIT_RULE}. "
        "Coloured dotted lines show regime-conditional means."
    ),
}

# ── Plotly typography ──
# Use a professional, highly-readable sans-serif stack.
# "Inter" is the primary web font; fallback to system UI fonts.
_FONT_FAMILY = '"Inter", "Helvetica Neue", Helvetica, Arial, sans-serif'

# Plotly layout defaults for a clean, publication-ready dark theme
PLOTLY_LAYOUT_DEFAULTS = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#0c1016",
    font=dict(
        family=_FONT_FAMILY,
        size=12,
        color="#b0b8c4",
    ),
    title_font=dict(size=15, color="#e0e4ea", family=_FONT_FAMILY),
    hoverlabel=dict(
        bgcolor="#1a2332",
        bordercolor="#3a4a5c",
        font_size=12,
        font_color="#e0e4ea",
        font_family=_FONT_FAMILY,
    ),
)

# Shared axis styling: academic-style framing with clean gridlines
AXIS_STYLE = dict(
    showline=True,
    linewidth=1,
    linecolor="rgba(255,255,255,0.12)",
    mirror=True,
    ticks="inside",
    tickwidth=1,
    tickcolor="rgba(255,255,255,0.10)",
    gridcolor="rgba(255,255,255,0.05)",
    gridwidth=1,
    zeroline=False,
    tickfont=dict(size=11, color="#7a8490", family=_FONT_FAMILY),
    title_font=dict(size=12, color="#98a2ae", family=_FONT_FAMILY),
    title_standoff=8,
    automargin=True,
)

# X-axis variant: hide vertical gridlines for cleaner look
XAXIS_STYLE = dict(**AXIS_STYLE, showgrid=False)
