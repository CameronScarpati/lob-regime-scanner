"""Time-axis helper shared by the panels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loader import bar_spacing_us, gap_before


def gap_breaks(timestamps: pd.DatetimeIndex | pd.Series | np.ndarray) -> list[dict]:
    """Axis breaks that cut the time between two bars wherever data is missing.

    Returns one ``dict(bounds=[last bar, next bar])`` per gap, for the
    ``rangebreaks`` of a Plotly time axis.
    """
    times = pd.DatetimeIndex(timestamps)
    micros = times.as_unit("us").asi8
    after = np.flatnonzero(gap_before(micros, bar_spacing_us(micros, default_us=1)))
    return [dict(bounds=[times[i - 1], times[i]]) for i in after]
