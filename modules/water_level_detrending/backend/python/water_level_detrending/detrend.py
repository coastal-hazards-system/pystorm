"""detrend - apply a fitted sea-level trend to a water-level time series.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Engine contract: DataFrame in, DataFrames out. No I/O, no plotting.

The slope is FITTED elsewhere (``trend.fit_seasonal_trend``, the CO-OPS 053
monthly GLS estimator) or imposed by the operator; this module only pivots the
line about the epoch origin t0 and subtracts it:

    dwl(t) = y(t) - b * (t - t0),   t0 = NTDE center (e.g. 1992.0 for
                                    the 1983-2001 epoch)

t0 is the fourth discretionary choice of the procedure. It plays no part in
the fit (which centers on the mean month, Step 3) and enters only here, at
detrending, so the detrended series stays on the epoch datum per NOAA
convention. There is deliberately no alternative origin: a pivot other than
the epoch center leaves the series off its datum.

NaN gaps in the input are preserved in the detrended output so downstream
plotting can break the line across missing periods.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

SECONDS_PER_YEAR = 365.2425 * 24 * 3600.0


def decimal_year_to_timestamp(year: float) -> pd.Timestamp:
    """Convert a (possibly fractional) calendar year to a Timestamp.

    Whole years map to Jan 1; a fraction advances linearly through that
    calendar year (leap-year aware), so 2012.5 lands at mid-2012.
    """
    y    = int(np.floor(float(year)))
    frac = float(year) - y
    start = pd.Timestamp(y, 1, 1)
    if frac == 0.0:
        return start
    return start + (pd.Timestamp(y + 1, 1, 1) - start) * frac


def ntde_midpoint_timestamp(ntde_range: Tuple[float, float]) -> pd.Timestamp:
    """Epoch center t0 of the NTDE: the mean of the two epoch year labels.

    For the 1983-2001 epoch this is 1992.0 (1992-01-01), the CO-OPS 053
    convention: t0 is the epoch's center YEAR, not the midpoint of the epoch's
    calendar span (which would be mid-1992). t0 plays no part in the trend
    fit - it enters only when the trend is subtracted, setting the time at
    which the detrended series coincides with the measured series.
    """
    return decimal_year_to_timestamp((ntde_range[0] + ntde_range[1]) / 2.0)


def resolve_center(ntde_range: Tuple[float, float]) -> pd.Timestamp:
    """Time origin t0 the trend pivots about: the NTDE center (Step 3/8)."""
    return ntde_midpoint_timestamp(ntde_range)


def apply_detrend(
    df:             pd.DataFrame,
    slope_per_year: float,
    center:         pd.Timestamp,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Subtract the linear trend ``slope * (t - center)`` from the series.

    Parameters
    ----------
    df : DataFrame
        Columns ``("datetime", "value")``; NaN values (gaps) are preserved.
    slope_per_year : float
        Sea-level trend in value-units per year (e.g. m/yr).
    center : Timestamp
        Pivot time; the trend line passes through zero here.

    Returns
    -------
    detrended_df : DataFrame  columns ("datetime", "value")
    trend_df : DataFrame      columns ("datetime", "value")
        The trend line evaluated at every timestamp of the input.
    """
    d = df[["datetime", "value"]].copy()
    d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce")
    d["value"]    = pd.to_numeric(d["value"], errors="coerce")
    d = d.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    t_sec = d["datetime"].to_numpy("datetime64[s]").astype(np.int64).astype(np.float64)
    trend = float(slope_per_year) / SECONDS_PER_YEAR * (t_sec - pd.Timestamp(center).timestamp())

    detrended_df = pd.DataFrame({"datetime": d["datetime"], "value": d["value"] - trend})
    trend_df     = pd.DataFrame({"datetime": d["datetime"], "value": trend})
    return detrended_df, trend_df


def fill_missing_time_steps(
    df:   pd.DataFrame,
    freq: str = "h",
) -> pd.DataFrame:
    """Reindex a ``("datetime", "value")`` frame onto a complete time grid.

    Gaps become explicit NaN rows at the given frequency, so plots break the
    line across missing periods instead of bridging them.
    """
    d = df[["datetime", "value"]].copy()
    d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce")
    d = d.dropna(subset=["datetime"]).sort_values("datetime").set_index("datetime")
    full = pd.date_range(start=d.index.min(), end=d.index.max(), freq=freq)
    d = d.reindex(full)
    d.index.name = "datetime"
    return d.reset_index()
