"""Plot series, peaks, and thresholds while preserving gaps.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>
"""

from typing import Optional

import numpy as np
import pandas as pd

from pystorm_common import WAVE_MAKER, EMPHASIS, EMPH_DARK, INK, MUTED, GRID, C, style_ax

PALETTE = {
    "series":    WAVE_MAKER,       # primary signal / detrended / NTR series
    "peaks":     EMPHASIS,         # selected peaks (coral)
    "threshold": INK,             # POT threshold dashed line (REF_DASH)
    "measured":  INK,             # measured backdrop series (behind detrended)
    "trend":     C["deep_ocean"], # linear-trend line
    "ref":       MUTED,           # reference (0) line
    "midpoint":  EMPH_DARK,       # NTDE midpoint pivot (emphasis dark)
    "grid":      GRID,
    "spine":     INK,
}


class TimeSeriesPlotter:
    """Render a time series + peaks + threshold onto a matplotlib Axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Destination axes; the caller owns the figure lifecycle.
    datetime_col, value_col : str
        Column names in the input DataFrame.
    ylabel : str
        Y-axis label (units appended if non-empty).
    units : str
        Optional unit string. Appears parenthesized after ``ylabel``.
    title : str
        Plot title.
    gap_hours : float
        Threshold for segmenting the line on data gaps.
    """

    def __init__(
        self,
        ax,
        datetime_col: str   = "datetime",
        value_col:    str   = "value",
        ylabel:       str   = "Response",
        units:        str   = "",
        title:        str   = "Time Series",
        gap_hours:    float = 48.0,
    ) -> None:
        self.ax           = ax
        self.datetime_col = datetime_col
        self.value_col    = value_col
        self.ylabel       = f"{ylabel} ({units})" if units else ylabel
        self.title        = title
        self.gap_hours    = float(gap_hours)


    def plot(self, df: pd.DataFrame, label: Optional[str] = None,
             color: Optional[str] = None, linestyle: str = "-") -> None:
        x = df[self.datetime_col]
        y = df[self.value_col]

        # Matplotlib breaks lines at missing values. Split absent time spans too.
        breaks = np.flatnonzero(x.diff() > pd.Timedelta(hours=self.gap_hours))
        start = 0
        for stop in [*breaks, len(x)]:
            self.ax.plot(x.iloc[start:stop], y.iloc[start:stop], label=label,
                         color=color, linestyle=linestyle)
            start = stop
            label = None

    def finalize(self, xlabel: str = "Date") -> None:
        self.ax.set_xlabel(xlabel, fontsize=12)
        self.ax.set_ylabel(self.ylabel, fontsize=12)
        self.ax.set_title(self.title, fontsize=13, fontweight="bold")
        style_ax(self.ax)
        leg = self.ax.legend(loc="upper left", frameon=True, framealpha=0.95,
                             edgecolor=PALETTE["grid"], fontsize=9)
        leg.get_frame().set_linewidth(0.8)
        if self.ax.lines:
            xdata = self.ax.lines[0].get_xdata()
            if pd.api.types.is_datetime64_any_dtype(xdata):
                self.ax.figure.autofmt_xdate()
        self.ax.figure.tight_layout()
