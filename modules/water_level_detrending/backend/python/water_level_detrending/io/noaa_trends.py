"""noaa_trends - fetch NOAA's published relative sea-level trend for a station.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Thin client for the CO-OPS derived-product API (dpapi), used by the Step 10
external check: compare the fitted trend against the value NOAA publishes for
the same gauge. Metric units are requested so the trend arrives in mm/yr with
its 95% confidence half-width. Network access only; no series processing.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import requests

_DPAPI_URL = ("https://api.tidesandcurrents.noaa.gov/dpapi/prod/webapi/"
              "product/sealvltrends.json")


def fetch_published_trend(station_id: str, timeout: float = 30.0) -> dict:
    """Published relative sea-level trend for one station, in mm/yr.

    Returns
    -------
    dict
        ``station_id, station_name, trend_mm_per_yr, ci95_mm_per_yr,
        autoregressive, start_decimal_year, end_decimal_year, start, end`` -
        ``start``/``end`` are the published record bounds as Timestamps and
        the ``*_decimal_year`` twins are convenient for fit-window matching.

    Raises
    ------
    requests.RequestException / ValueError
        On network failure or an empty response; callers treat the external
        check as unavailable rather than failing the run.
    """
    resp = requests.get(_DPAPI_URL,
                        params={"station": str(station_id), "units": "metric"},
                        timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    rows = payload.get("SeaLvlTrends") or []
    if not rows:
        raise ValueError(f"no published sea-level trend for station {station_id}")
    row = rows[0]

    start = pd.to_datetime(row.get("startDate"), format="%m/%d/%Y", errors="coerce")
    end   = pd.to_datetime(row.get("endDate"),   format="%m/%d/%Y", errors="coerce")
    # dpapi's "trendError" is the trend's STANDARD ERROR; the 95% CI half-width
    # NOAA publishes on tidesandcurrents.noaa.gov is 1.96 x that (verified
    # against the site values for the six PyStorm test gauges).
    se = _as_float(row.get("trendError"))
    return {
        "station_id":         str(row.get("stationId", station_id)),
        "station_name":       row.get("stationName", ""),
        "trend_mm_per_yr":    _as_float(row.get("trend")),
        "se_mm_per_yr":       se,
        "ci95_mm_per_yr":     None if se is None else 1.96 * se,
        "autoregressive":     _as_float(row.get("autoregressive")),
        "start":              start,
        "end":                end,
        "start_decimal_year": _decimal_year(start),
        "end_decimal_year":   _decimal_year(end),
    }


def fetch_published_monthly_means(station_id: str, timeout: float = 60.0) -> "pd.DataFrame":
    """NOAA's official monthly mean MSL series for one station (metres).

    Returns a table compatible with ``trend.fit_seasonal_trend``: columns
    ``year, month, t, mean, complete`` (every published month counts as
    complete - NOAA has already applied its own completeness screening).
    Useful for validating the estimator on NOAA's own input data.
    """
    resp = requests.get(_DPAPI_URL,
                        params={"station": str(station_id), "units": "metric",
                                "details": "monthlymeans", "trendType": "SINGLE"},
                        timeout=timeout)
    resp.raise_for_status()
    rows = resp.json().get("data") or []
    if not rows:
        raise ValueError(f"no published monthly means for station {station_id}")
    df = pd.DataFrame({
        "year":  [int(r["year"]) for r in rows],
        "month": [int(r["month"]) for r in rows],
        "mean":  [_as_float(r.get("msl")) for r in rows],
    }).dropna(subset=["mean"])
    df["t"] = df["year"] + (df["month"] - 0.5) / 12.0
    df["complete"] = True
    return df.sort_values(["year", "month"]).reset_index(drop=True)


def _as_float(v) -> Optional[float]:
    """Float or None (dpapi uses null for unavailable fields)."""
    return None if v is None else float(v)


def _decimal_year(ts) -> Optional[float]:
    """Decimal calendar year of a Timestamp, or None for NaT/None."""
    if ts is None or pd.isna(ts):
        return None
    y0 = pd.Timestamp(ts.year, 1, 1)
    y1 = pd.Timestamp(ts.year + 1, 1, 1)
    return ts.year + (ts - y0) / (y1 - y0)
