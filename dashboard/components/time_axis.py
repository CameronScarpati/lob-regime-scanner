"""Time-axis helper shared by the panels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loader import bar_spacing_us, gap_before


def gap_breaks(timestamps: pd.DatetimeIndex | pd.Series | np.ndarray) -> list[dict]:
    """Axis breaks that cut the time between two bars wherever data is missing.

    Returns one ``dict(bounds=[end of the last bar, next bar])`` per gap, for
    the ``rangebreaks`` of a Plotly time axis. Plotly hides a point on the first
    bound, so the break starts one bar after the last point.
    """
    times = pd.DatetimeIndex(timestamps)
    micros = times.as_unit("us").asi8
    spacing_us = bar_spacing_us(micros, default_us=1)
    bar = pd.Timedelta(spacing_us, unit="us")
    after = np.flatnonzero(gap_before(micros, spacing_us))
    return [dict(bounds=[times[i - 1] + bar, times[i]]) for i in after]
