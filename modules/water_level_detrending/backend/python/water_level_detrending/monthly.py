"""monthly - QC'd calendar-month means of an hourly water-level series.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Engine contract: DataFrame in, DataFrame out. No I/O, no plotting.

Implements Steps 1-2 of the NOAA CO-OPS 053 (Zervas 2009) trend procedure:
average the (GMT) hourly heights within each calendar month, apply an explicit
completeness floor, and stamp each retained month with a decimal-year timestamp
at its midpoint. Months are NEVER interpolated across; an incomplete month is
flagged and excluded from the trend fit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _decimal_year(ts: pd.Timestamp) -> float:
    """Decimal calendar year of a timestamp (leap-year aware)."""
    y0 = pd.Timestamp(ts.year, 1, 1)
    y1 = pd.Timestamp(ts.year + 1, 1, 1)
    return ts.year + (ts - y0) / (y1 - y0)


def _modal_step_seconds(t_sec: np.ndarray) -> float:
    """Most common positive time step (s) of a sorted sample-time array."""
    dt = np.diff(t_sec)
    dt = dt[dt > 0]
    if dt.size == 0:
        raise ValueError("need at least 2 distinct sample times to infer the cadence")
    steps, counts = np.unique(dt, return_counts=True)
    return float(steps[np.argmax(counts)])


def monthly_means(
    df:             pd.DataFrame,
    min_valid_days: float = 28.0,
) -> pd.DataFrame:
    """Calendar-month means with an explicit valid-data floor.

    Parameters
    ----------
    df : DataFrame
        Columns ``("datetime", "value")``; NaN values mark gaps. Timestamps are
        taken as GMT (NOAA convention); no timezone conversion is applied.
    min_valid_days : float
        Minimum days' worth of valid samples a month must hold to be retained.
        CO-OPS 053 averages "all the hourly data for each COMPLETE calendar
        month"; the default 28 days stays close to that while tolerating a few
        missing hours. Expressed in days rather than as a fraction so the bar
        does not move with month length. The samples-per-day count comes from
        the record's modal cadence, so hourly and 6-minute inputs both work.
        Note a 28-day February must be essentially complete to pass.

    Returns
    -------
    monthly : DataFrame, one row per calendar month present in the record
        ``year, month, t, mean, n_valid, n_expected, n_required, completeness,
        complete`` - ``t`` is the decimal-year month midpoint; ``complete``
        marks the months that pass the floor (the fit uses only those rows).
    """
    if min_valid_days <= 0:
        raise ValueError(f"min_valid_days must be positive, got {min_valid_days}")

    d = df[["datetime", "value"]].copy()
    d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce")
    d["value"]    = pd.to_numeric(d["value"], errors="coerce")
    d = d.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    if len(d) < 2:
        raise ValueError("need at least 2 timestamped samples to form monthly means")

    t_sec = d["datetime"].to_numpy("datetime64[s]").astype(np.int64).astype(np.float64)
    step  = _modal_step_seconds(t_sec)

    d["year"]  = d["datetime"].dt.year
    d["month"] = d["datetime"].dt.month

    grouped = d.groupby(["year", "month"], sort=True)["value"]
    out = grouped.agg(n_valid="count", mean="mean").reset_index()

    starts     = pd.to_datetime(dict(year=out["year"], month=out["month"], day=1))
    ends       = starts + pd.offsets.MonthBegin(1)
    out["n_expected"]   = ((ends - starts).dt.total_seconds() / step).round().astype(int)
    out["completeness"] = out["n_valid"] / out["n_expected"]

    # Floor in days of valid data, not a fraction of the month.
    samples_per_day  = 86400.0 / step
    n_required       = int(round(min_valid_days * samples_per_day))
    out["n_required"] = n_required
    out["complete"]   = out["n_valid"] >= n_required
    out["t"] = [_decimal_year(s + (e - s) / 2) for s, e in zip(starts, ends)]

    return out[["year", "month", "t", "mean", "n_valid", "n_expected",
                "n_required", "completeness", "complete"]]


def month_index(monthly: pd.DataFrame) -> np.ndarray:
    """Serial month number ``year*12 + (month-1)`` - consecutive months differ by 1."""
    return (monthly["year"].to_numpy(dtype=np.int64) * 12
            + monthly["month"].to_numpy(dtype=np.int64) - 1)
