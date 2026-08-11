"""test_trend_fit - tests for the CO-OPS 053 estimator engines.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Validates: (1) monthly means honour the completeness floor and midpoint
timestamps; (2) the GLS fit recovers a known slope under seasonal cycle +
AR(1) noise; (3) datum invariance (a constant offset never changes b);
(4) rho is estimated over consecutive pairs only, gap-safely; (5) the GLS/OLS
standard-error ratio tracks sqrt((1+rho)/(1-rho)); (6) Ljung-Box accepts white
noise; (7) a level-shift dummy absorbs a step that otherwise biases the slope;
(8) apply_detrend removes an imposed trend, pivots at the center, and
preserves NaN gaps.
"""

import numpy as np
import pandas as pd

from water_level_detrending import (
    apply_detrend, fit_seasonal_trend, ljung_box, monthly_means,
    ntde_midpoint_timestamp,
)
from water_level_detrending.monthly import month_index

SECONDS_PER_YEAR = 365.2425 * 24 * 3600.0

# Fixed seasonal cycle (m) used by the synthetic records, mean ~ 0.
_SEASONAL = np.array([-0.08, -0.09, -0.05, 0.01, 0.03, 0.05,
                      0.06, 0.08, 0.07, 0.02, -0.03, -0.07])


def _synthetic_monthly(slope=0.003, rho=0.4, sigma=0.03, years=40,
                       start=1980, seed=0, offset=0.0):
    """Monthly-mean table: linear trend + seasonal cycle + AR(1) noise."""
    rng = np.random.default_rng(seed)
    n = years * 12
    year  = start + np.arange(n) // 12
    month = 1 + np.arange(n) % 12
    t = year + (month - 0.5) / 12.0
    eps = np.zeros(n)
    innov = rng.normal(0, sigma, n)
    for i in range(1, n):
        eps[i] = rho * eps[i - 1] + innov[i]
    y = offset + slope * (t - t.mean()) + _SEASONAL[month - 1] + eps
    return pd.DataFrame({
        "year": year, "month": month, "t": t, "mean": y,
        "n_valid": 720, "n_expected": 720, "completeness": 1.0,
        "complete": True,
    })


def _synthetic_hourly(slope=0.003, years=4, seed=0):
    """Hourly series with a linear trend + daily-ish cycle + noise."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2000-01-01", periods=years * 8766, freq="h")
    sec = t.to_numpy("datetime64[s]").astype("int64").astype(float)
    x = (sec - sec.mean()) / SECONDS_PER_YEAR
    y = slope * x + 0.3 * np.sin(2 * np.pi * sec / 86400) + rng.normal(0, 0.05, len(t))
    return pd.DataFrame({"datetime": t, "value": y})


# ---------------------------------------------------------------------------
# Monthly means
# ---------------------------------------------------------------------------
def test_monthly_means_valid_day_floor():
    wl = _synthetic_hourly(years=2)
    # March 2000 keeps only ~20% of its hours: far below a 28-day floor.
    march = (wl["datetime"].dt.year == 2000) & (wl["datetime"].dt.month == 3)
    idx = wl.index[march]
    wl.loc[idx[int(0.2 * len(idx)):], "value"] = np.nan
    # May 2000 loses 2 days (29 valid) - still passes; June loses 4 (26) - fails.
    for month, drop_days in ((5, 2), (6, 4)):
        sel = wl.index[(wl["datetime"].dt.year == 2000)
                       & (wl["datetime"].dt.month == month)]
        wl.loc[sel[-24 * drop_days:], "value"] = np.nan

    m = monthly_means(wl, min_valid_days=28)
    assert m["n_required"].iloc[0] == 28 * 24        # hourly cadence
    def row(mo): return m[(m["year"] == 2000) & (m["month"] == mo)].iloc[0]
    assert not row(3)["complete"]                    # 20% of the month
    assert row(5)["complete"] and row(5)["n_valid"] == 31 * 24 - 48
    assert not row(6)["complete"]                    # 26 valid days
    assert m["complete"].sum() == len(m) - 2         # only Mar and Jun fail

    # Midpoint decimal year: mid-January 2000 sits near 2000.04.
    jan = m[(m["year"] == 2000) & (m["month"] == 1)].iloc[0]
    assert abs(jan["t"] - (2000 + 15.5 / 366)) < 5e-3


# ---------------------------------------------------------------------------
# Trend fit
# ---------------------------------------------------------------------------
def test_fit_recovers_known_slope():
    m = _synthetic_monthly(slope=0.003, rho=0.4)
    fit = fit_seasonal_trend(m)
    assert fit.converged
    assert abs(fit.slope - 0.003) < 3 * fit.se        # covered by its own CI
    assert abs(fit.slope - 0.003) < 5e-4              # and tight in absolute terms
    assert abs(fit.rho - 0.4) < 0.1
    # The fitted monthly constants track the injected seasonal cycle (shape).
    demeaned = fit.monthly_constants - fit.monthly_constants.mean()
    assert np.max(np.abs(demeaned - _SEASONAL)) < 0.03


def test_fit_datum_invariance():
    a = fit_seasonal_trend(_synthetic_monthly(seed=3))
    b = fit_seasonal_trend(_synthetic_monthly(seed=3, offset=10.0))
    assert abs(a.slope - b.slope) < 1e-12
    assert abs(a.se - b.se) < 1e-9


def test_rho_ignores_pairs_across_gaps():
    m = _synthetic_monthly(rho=0.5, seed=0)
    full = fit_seasonal_trend(m)
    # Punch out every 7th month (stride coprime with 12, so all calendar
    # months survive): many consecutive pairs disappear, but the estimate must
    # track the full-record rho instead of being diluted by cross-gap pairing
    # or by a denominator spanning unpaired residuals.
    gapped = m[np.arange(len(m)) % 7 != 0].reset_index(drop=True)
    fit = fit_seasonal_trend(gapped)
    assert fit.n_star < len(gapped) - 1
    assert abs(fit.rho - full.rho) < 0.06
    assert abs(fit.rho - 0.5) < 0.12


def test_se_ratio_tracks_theory():
    fit = fit_seasonal_trend(_synthetic_monthly(rho=0.5, years=60, seed=2))
    assert fit.se_ratio > 1.2                          # GLS widens the CI
    assert abs(fit.se_ratio - fit.se_ratio_theory) < 0.35


def test_level_shift_dummy_absorbs_step():
    m = _synthetic_monthly(slope=0.002, rho=0.2, seed=4)
    step_at = 2000.0
    m.loc[m["t"] >= step_at, "mean"] += 0.15           # 15 cm datum jump

    biased = fit_seasonal_trend(m)
    fixed  = fit_seasonal_trend(m, level_shifts=["2000-01-01"])
    assert abs(biased.slope - 0.002) > 5 * abs(fixed.slope - 0.002)
    assert abs(fixed.slope - 0.002) < 5e-4
    # CO-OPS 053 eq. (6): the dummy is 1 BEFORE the shift, so the coefficient
    # is the pre-shift level relative to the post-shift one - here -0.15.
    assert abs(fixed.shift_coeffs[0] + 0.15) < 0.02


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def test_ljung_box_accepts_white_noise():
    rng = np.random.default_rng(5)
    m = _synthetic_monthly(rho=0.0, seed=5)
    e = rng.normal(0, 1, 300)
    serial = month_index(m)[:300]
    lb = ljung_box(e, serial, lags=12)
    assert lb.pvalue > 0.01


def test_ljung_box_flags_structure():
    m = _synthetic_monthly(seed=6)
    serial = month_index(m)[:300]
    t = np.arange(300)
    e = 0.5 * np.sin(2 * np.pi * t / 6.0) + 0.05 * np.random.default_rng(6).normal(size=300)
    lb = ljung_box(e, serial, lags=12)
    assert lb.pvalue < 0.01


# ---------------------------------------------------------------------------
# Detrend application
# ---------------------------------------------------------------------------
def test_apply_detrend_removes_trend_and_pivots():
    wl = _synthetic_hourly(slope=0.004, years=3)
    center = ntde_midpoint_timestamp((2000, 2001))
    det, trend = apply_detrend(wl, 0.004, center)

    # Residual slope of the detrended series is ~ 0.
    sec = det["datetime"].to_numpy("datetime64[s]").astype("int64").astype(float)
    x = (sec - sec.mean()) / SECONDS_PER_YEAR
    resid_slope = np.polyfit(x, det["value"].to_numpy(), 1)[0]
    assert abs(resid_slope) < 2e-4

    # The trend line passes through zero at the pivot.
    i = (det["datetime"] - center).abs().idxmin()
    assert abs(trend.loc[i, "value"]) < 0.004 / 365.0   # within a day of zero


def test_apply_detrend_preserves_nan_gaps():
    wl = _synthetic_hourly()
    wl.loc[100:200, "value"] = np.nan
    det, trend = apply_detrend(wl, 0.003, pd.Timestamp("2001-01-01"))
    assert det["value"].isna().sum() == 101
    assert trend["value"].notna().all()                 # the line is defined everywhere
