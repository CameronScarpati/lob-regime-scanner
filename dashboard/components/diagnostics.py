"""Panel 4: Toxicity diagnostics — VPIN, OFI, Kyle's Lambda, spread, and cumulative PnL.

Five vertically stacked subplots with regime-colored backgrounds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard._constants import (
    AXIS_STYLE,
    PLOTLY_LAYOUT_DEFAULTS,
    REGIME_COLORS,
    REGIME_NAMES,
    XAXIS_STYLE,
)
from dashboard.components.time_axis import gap_breaks


def _regime_backgrounds(
    timestamps: np.ndarray,
    regimes: np.ndarray,
    n_rows: int,
    max_segments: int = 1000,
) -> list[dict]:
    """Semi-transparent regime-colored background rectangles for every subplot.

    Returns one rectangle per regime segment and subplot, or none above
    *max_segments* segments, where the browser would become slow. They are
    plain dicts to be added in one step, because ``fig.add_vrect`` copies all
    shapes on every call.
    """
    if len(regimes) == 0:
        return []

    changes = np.where(np.diff(regimes) != 0)[0] + 1
    if len(changes) + 1 > max_segments:
        return []

    starts = np.concatenate([[0], changes])
    ends = np.concatenate([changes, [len(regimes) - 1]])

    return [
        dict(
            type="rect",
            xref=f"x{axis}",
            yref=f"y{axis} domain",
            x0=timestamps[s],
            x1=timestamps[e],
            y0=0,
            y1=1,
            fillcolor=REGIME_COLORS[int(regimes[s])],
            opacity=0.07,
            layer="below",
            line=dict(width=0),
        )
        for axis in ["", *range(2, n_rows + 1)]  # Plotly numbers axes from the second on
        for s, e in zip(starts, ends, strict=True)
    ]


def held_out_start(features: pd.DataFrame, backtest_stats: dict) -> pd.Timestamp | None:
    """Time of the first held-out bar, or None without a walk-forward split."""
    split = backtest_stats.get("split_index")
    return None if split is None else features["timestamp"].iloc[split]


def create_diagnostics_figure(
    features: pd.DataFrame,
    regimes: np.ndarray,
    cumulative_pnl: np.ndarray,
    held_out_from: pd.Timestamp | None = None,
) -> go.Figure:
    """Create the diagnostics multi-subplot panel.

    Parameters
    ----------
    features : DataFrame with feature columns (VPIN, OFI_1, spread_bps, etc.).
    regimes : 1-D array of regime labels aligned to features.
    cumulative_pnl : 1-D array of cumulative PnL values.
    held_out_from : time of the first held-out bar, marked in the PnL subplot
        when it lies inside the plotted range.
    """
    timestamps = features["timestamp"].values

    has_kyle = "kyle_lambda" in features.columns
    n_rows = 5 if has_kyle else 4

    if has_kyle:
        subplot_titles = (
            "VPIN  (Volume-Synchronised Probability of Informed Trading)",
            "Order Flow Imbalance (Cont, Kukanov & Stoikov, depth 1)",
            "Kyle's \u03bb  (Price Impact Coefficient)",
            "Quoted Spread  (basis points)",
            "Cumulative Strategy PnL",
        )
        row_heights = [0.20, 0.20, 0.18, 0.18, 0.24]
    else:
        subplot_titles = (
            "VPIN  (Volume-Synchronised Probability of Informed Trading)",
            "Order Flow Imbalance (Cont, Kukanov & Stoikov, depth 1)",
            "Quoted Spread  (basis points)",
            "Cumulative Strategy PnL",
        )
        row_heights = [0.25, 0.25, 0.22, 0.28]

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        subplot_titles=subplot_titles,
        row_heights=row_heights,
    )

    # Style subplot titles — left-aligned, readable
    for annotation in fig.layout.annotations:
        annotation.font = dict(size=12, color="#7a8490")
        annotation.xanchor = "left"
        annotation.x = 0.01

    # --- Row 1: VPIN ---
    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=features["VPIN"].values,
            mode="lines",
            line=dict(color="#E6A817", width=1.2),
            name="VPIN",
            hovertemplate="VPIN: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=0.5,
        line_dash="dash",
        line_color="#EF6C6C",
        line_width=0.8,
        opacity=0.50,
        annotation_text="Alert threshold",
        annotation_font_size=10,
        annotation_font_color="#EF6C6C",
        annotation_position="top right",
        row=1,
        col=1,
    )

    # --- Row 2: OFI ---
    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=features["OFI_1"].values,
            mode="lines",
            line=dict(color="#5C9CF5", width=1.2),
            name="OFI",
            hovertemplate="OFI: %{y:.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(
        y=0,
        line_dash="solid",
        line_color="rgba(255,255,255,0.10)",
        line_width=0.5,
        row=2,
        col=1,
    )
    for regime_id, color in REGIME_COLORS.items():
        mask = regimes == regime_id
        if mask.any():
            mean_val = features.loc[mask, "OFI_1"].mean()
            fig.add_hline(
                y=mean_val,
                line_dash="dot",
                line_color=color,
                line_width=0.8,
                opacity=0.55,
                row=2,
                col=1,
            )

    # Track row offset for conditional Kyle's lambda panel
    if has_kyle:
        kyle_row = 3
        spread_row = 4
        pnl_row = 5

        # --- Row 3: Kyle's Lambda ---
        kyle_vals = features["kyle_lambda"].values
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=kyle_vals,
                mode="lines",
                line=dict(color="#FF8C42", width=1.2),
                name="\u03bb",
                hovertemplate="\u03bb: %{y:.4f}<extra></extra>",
            ),
            row=kyle_row,
            col=1,
        )
        # Add regime-conditional mean lines for Kyle's lambda
        for regime_id, color in REGIME_COLORS.items():
            mask = regimes == regime_id
            if mask.any():
                mean_kyle = features.loc[mask, "kyle_lambda"].mean()
                fig.add_hline(
                    y=mean_kyle,
                    line_dash="dot",
                    line_color=color,
                    line_width=0.8,
                    opacity=0.55,
                    annotation_text=f"{REGIME_NAMES[regime_id]}: {mean_kyle:.4f}",
                    annotation_font_size=9,
                    annotation_font_color=color,
                    annotation_position="top right" if regime_id == 2 else "bottom right",
                    row=kyle_row,
                    col=1,
                )
    else:
        spread_row = 3
        pnl_row = 4

    # --- Spread ---
    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=features["spread_bps"].values,
            mode="lines",
            line=dict(color="#AB6DD6", width=1.2),
            name="Spread",
            fill="tozeroy",
            fillcolor="rgba(171,109,214,0.08)",
            hovertemplate="Spread: %{y:.2f} bps<extra></extra>",
        ),
        row=spread_row,
        col=1,
    )

    # --- Cumulative PnL ---
    pnl_color = "#4CAF82" if cumulative_pnl[-1] >= 0 else "#EF6C6C"
    pnl_fill = "rgba(76,175,130,0.10)" if cumulative_pnl[-1] >= 0 else "rgba(239,108,108,0.10)"
    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=cumulative_pnl,
            mode="lines",
            line=dict(color=pnl_color, width=1.3),
            fill="tozeroy",
            fillcolor=pnl_fill,
            name="Cum. PnL",
            hovertemplate="PnL: %{y:.4f}<extra></extra>",
        ),
        row=pnl_row,
        col=1,
    )
    fig.add_hline(
        y=0,
        line_dash="solid",
        line_color="rgba(255,255,255,0.10)",
        line_width=0.5,
        row=pnl_row,
        col=1,
    )
    if held_out_from is not None and timestamps[0] <= held_out_from <= timestamps[-1]:
        fig.add_vline(
            x=held_out_from,
            line_dash="dash",
            line_color="#98a2ae",
            line_width=1,
            row=pnl_row,
            col=1,
        )
        fig.add_annotation(
            x=held_out_from,
            y=1,
            yref="y domain",
            text="held-out part",
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font=dict(size=10, color="#98a2ae"),
            row=pnl_row,
            col=1,
        )

    fig.layout.shapes += tuple(_regime_backgrounds(timestamps, regimes, n_rows))

    # Apply consistent axis styles
    for row_num in range(1, n_rows + 1):
        fig.update_yaxes(row=row_num, col=1, **AXIS_STYLE)
        fig.update_xaxes(row=row_num, col=1, **XAXIS_STYLE)

    fig.update_yaxes(title_text="VPIN", row=1, col=1)
    fig.update_yaxes(title_text="OFI", row=2, col=1)
    if has_kyle:
        fig.update_yaxes(title_text="\u03bb", row=kyle_row, col=1)
    fig.update_yaxes(title_text="bps", row=spread_row, col=1)
    fig.update_yaxes(title_text="PnL", row=pnl_row, col=1)
    fig.update_xaxes(title_text="", row=pnl_row, col=1)
    fig.update_xaxes(rangebreaks=gap_breaks(timestamps))

    fig.update_layout(
        **PLOTLY_LAYOUT_DEFAULTS,
        height=640 if has_kyle else 540,
        margin=dict(l=60, r=20, t=24, b=36),
        showlegend=False,
    )

    return fig
