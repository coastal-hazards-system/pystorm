"""plots - diagnostic figures for the WLD module.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Post-processing only; no engine calls. Figures are written to disk (headless)
via the shared ``save_figure``; colors map the module's semantic roles onto the
shared Wave Maker design tokens.
"""

from __future__ import annotations

from pathlib import Path
from typing  import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pystorm_common import C, EMPIRICAL, INK, WAVE_MAKER, style_ax, save_figure

from .. import detrend as _detrend

# Semantic color roles for this module (shared tokens, local meaning).
PALETTE = {
    "monthly":    EMPIRICAL,          # raw monthly means (backdrop)
    "deseason":   WAVE_MAKER,         # seasonal-cycle-removed monthly means
    "trend":      C["coral"],         # fitted / imposed trend line
    "measured":   INK,                # measured hourly backdrop
    "detrended":  WAVE_MAKER,         # detrended hourly series
    "midpoint":   C["iris"],          # NTDE midpoint marker
    "ref":        C["deep_ocean"],    # zero reference
}


def _fmt_year(y: float) -> str:
    """Compact year label: ``1983`` for whole years, ``2012.42`` otherwise."""
    return f"{int(y)}" if float(y).is_integer() else f"{y:g}"


def _series_tag(units: str) -> str:
    """Filename tag from the units string: ``"m, NAVD88"`` -> ``"m_NAVD88"``.

    Baked into every plot filename so runs with different unit/datum
    combinations save side by side instead of overwriting each other.
    """
    parts = [p.strip().replace(" ", "") for p in str(units).split(",") if p.strip()]
    return "_".join(parts) or "series"


def _month_grid(m: pd.DataFrame, values: np.ndarray):
    """Series on a complete month grid, NaN where a month is missing/dropped.

    Plotting the retained months as-is would draw a line straight across
    record gaps; reindexing onto the full serial-month range breaks the line
    there instead.
    """
    serial = m["year"].to_numpy(int) * 12 + m["month"].to_numpy(int) - 1
    grid   = np.arange(serial.min(), serial.max() + 1)
    y_grid = np.full(grid.size, np.nan)
    y_grid[serial - serial.min()] = values
    year  = grid // 12
    month = grid % 12 + 1
    t_grid = year + (month - 0.5) / 12.0
    return t_grid, y_grid


def plot_trend_fit(
    monthly:      pd.DataFrame,
    fit,                              # SeasonalTrendFit
    station_id:   str,
    units:        str,
    plots_dir:    Path,
) -> Path:
    """Monthly means, their deseasonalized twin, and the fitted trend line.

    The deseasonalized series subtracts the fitted monthly constants (their
    mean re-added so the level is preserved), which is the series the fitted
    slope actually threads.
    """
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    m = monthly.loc[monthly["complete"]].reset_index(drop=True)
    t = m["t"].to_numpy()
    y = m["mean"].to_numpy()

    const = fit.monthly_constants
    level = float(const.mean())
    deseason = y - const[m["month"].to_numpy() - 1] + level
    trend_line = level + fit.slope * (t - fit.t_center)

    # Complete month grids so the lines break across record gaps.
    t_y,  y_grid  = _month_grid(m, y)
    t_d,  d_grid  = _month_grid(m, deseason)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t_y, y_grid, lw=0.8, color=PALETTE["monthly"],
            label="Monthly mean")
    ax.plot(t_d, d_grid, lw=1.0, color=PALETTE["deseason"],
            label="Deseasonalized")
    base_unit = units.split(",")[0].strip()
    if base_unit == "m":
        trend_txt = (f"Trend {fit.slope_mm:+.2f} ± "
                     f"{fit.ci_halfwidth_mm:.2f} mm/yr (95% CI)")
    else:
        trend_txt = (f"Trend {fit.slope:+.5f} ± "
                     f"{fit.ci_halfwidth:.5f} {base_unit}/yr (95% CI)")
    ax.plot(t, trend_line, lw=2.0, linestyle="--", color=PALETTE["trend"],
            label=trend_txt)
    ax.set_xlabel("Year")
    ax.set_ylabel(f"Monthly Mean Sea Level ({units})")
    ax.set_title(f"Monthly Mean Sea Level Trend – Station {station_id} "
                 f"(PyStorm-WLD)", fontsize=13, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    style_ax(ax)

    out = plots_dir / f"trend_fit_{station_id}_{_series_tag(units)}.png"
    save_figure(fig, out, close=True)
    return out


def plot_detrend(
    measured:    pd.DataFrame,
    detrended:   pd.DataFrame,
    trend:       pd.DataFrame,
    station_id:  str,
    units:       str,
    plots_dir:   Path,
    ntde_range:  Optional[Tuple[float, float]] = None,
    epoch_mean:  Optional[float] = None,
    epoch_expected: Optional[float] = None,
) -> Path:
    """Measured vs detrended hourly series with the subtracted trend line."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Reindex onto the full hourly grid so record gaps break the lines instead
    # of being bridged. Solid colors (no alpha): alpha over a dense series
    # composites into two visible tones where strokes overlap.
    measured_g  = _detrend.fill_missing_time_steps(measured)
    detrended_g = _detrend.fill_missing_time_steps(detrended)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(measured_g["datetime"],  measured_g["value"],  lw=0.5,
            color=PALETTE["measured"], label="Measured")
    ax.plot(detrended_g["datetime"], detrended_g["value"], lw=0.5,
            color=PALETTE["detrended"], label="Detrended")
    # The trend line is drawn AT THE SERIES LEVEL, not as a zero-based
    # increment: measured = detrended + trend, so the level of the detrended
    # series is where the fitted line belongs. Without this the line floats
    # off the data on any datum whose series is not ~zero-mean (e.g. NAVD88).
    level = float(detrended["value"].mean(skipna=True))
    ax.plot(trend["datetime"], level + trend["value"], lw=2.0, linestyle="--",
            color=PALETTE["trend"], label="Sea-level trend")
    # Datum verification, drawn rather than asserted: the line sits at the
    # series' MEASURED mean over the tidal epoch, labelled with the value the
    # datum implies (0 on MSL, the published separation otherwise). The two
    # agreeing is the epoch-datum check of Step 9. Note the detrended series
    # is NOT zero-mean over the record - detrending removes the slope without
    # re-levelling, so the series stays anchored at t0.
    datum_name = str(units).split(",")[-1].strip() if "," in str(units) else "datum"
    unit_name  = str(units).split(",")[0].strip()
    if epoch_mean is not None and np.isfinite(epoch_mean):
        span = (f"{_fmt_year(ntde_range[0])}–{_fmt_year(ntde_range[1])} "
                if ntde_range is not None else "")
        ax.axhline(epoch_mean, color=PALETTE["ref"], linestyle="--", lw=1,
                   label=f"{span}mean: {epoch_mean:+.3f} {unit_name}")
    else:
        ax.axhline(0, color=PALETTE["ref"], linestyle="--", lw=1,
                   label=f"0 = {datum_name}")

    # t0, the NTDE center the trend pivots about (Step 8).
    if ntde_range is not None:
        mid = _detrend.ntde_midpoint_timestamp(ntde_range)
        ax.axvline(mid, color=PALETTE["midpoint"], linestyle=":", lw=2,
                   label=(f"t₀ = NTDE center ({_fmt_year(ntde_range[0])}–"
                          f"{_fmt_year(ntde_range[1])})"))

    ax.set_xlabel("Year")
    ax.set_ylabel(f"Water Level ({units})")
    ax.set_title(f"Time Series Detrending – Station {station_id} "
                 f"(PyStorm-WLD)", fontsize=13, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    style_ax(ax)

    out = plots_dir / f"dwl_{station_id}_{_series_tag(units)}.png"
    save_figure(fig, out, close=True)
    return out
