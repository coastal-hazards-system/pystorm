"""postproc - figures for the WLD module (no engine calls).

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

  plot_trend_fit   monthly means, deseasonalized series, fitted trend line
  plot_detrend     measured vs detrended hourly series with the trend line
"""

from .plots import PALETTE, plot_detrend, plot_trend_fit

__all__ = ["PALETTE", "plot_detrend", "plot_trend_fit"]
