"""run_water_level_detrending - WLD launcher (CyHAN v2.2 5.3).

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

User-facing entry for the Water Level Detrending (WLD) module. The operator
edits the USER OPTIONS block below and runs the script. No orchestration logic
lives here; the launcher hands the option block to
``api_water_level_detrending.run`` per 5.3.

================================================================================
WHAT WLD PRODUCES
================================================================================
WLD is the single home of the sea-level detrending workflow. For each gauge it
fits the relative sea-level trend b [mm/yr] with a 95% confidence interval per
NOAA CO-OPS Technical Report 053 (Zervas 2009), subtracts that trend from the
hourly record, and writes the detrended water level (dwl), the trend line, the
monthly means, a trend report (JSON), and diagnostic figures. The POT module
consumes these engines for its detrend stage; PST consumes the dwl series
downstream.

================================================================================
METHOD & FORMULATION (CO-OPS 053)
================================================================================
  0. Acquire (automatic). The spec is (DATUM, DOWNLOAD_UNITS, END_YEAR). A
     station Parquet file whose embedded metadata complies is reused;
     anything else is downloaded from NOAA. Datum availability is checked per
     gauge; where the requested datum is not established the gauge falls back
     to MSL, and the datum actually served is embedded in the file metadata
     that drives all downstream labeling.
  1. QC. Load the hourly series; NaN gaps are preserved, never interpolated.
     Confirmed step discontinuities can be absorbed via LEVEL_SHIFTS dummies.
  2. Monthly means. Average hourly heights per calendar month (GMT); drop
     months holding less than MIN_VALID_DAYS days of valid data; stamp each
     retained month at its decimal-year midpoint.
  3. Center time. tau_i = t_i - mean(t). The NTDE origin t0 enters only at
     detrending (step 8), never in the fit.
  4. Design matrix. N x 13: one trend column tau plus 12 calendar-month
     indicator columns (no separate intercept - the monthly constants absorb
     the level and the mean seasonal cycle, preserving datum invariance):
         y_i = b*tau_i + sum_j m_j*D_ij + eps_i
  5. OLS fit. Gives b_ols and residuals e_i.
     DESEASONALIZED (the second series in the trend-fit figure): split each
     monthly constant into m_j = m_bar + s_j, where m_bar (their average) is
     the record LEVEL and s_j (their deviations, summing to zero) is the
     AVERAGE SEASONAL CYCLE. Subtracting only the seasonal part,
         y_deseason = y - s_j = y - m_j + m_bar,
     leaves b*tau + m_bar: a straight line of slope b through the record
     level. Adding m_bar back is what keeps the series on its datum. This is
     a VIEW of the fit, not an input to it - b always comes from step 7.
  6. Lag-1 autocorrelation rho of e_i over CONSECUTIVE month pairs only
     (pairs across a record gap are excluded).
  7. Cochrane-Orcutt GLS. Quasi-difference consecutive pairs
     (y*_i = y_i - rho*y_{i-1}, same for X), refit, re-estimate rho on the
     original-unit residuals, iterate to convergence (typically 2-4 passes).
  8. Confidence interval. se(b) from the converged GLS normal equations with
     df = N* - 13; report b +/- t_{0.975}*se. Sanity: se_GLS/se_OLS should be
     near sqrt((1+rho)/(1-rho)). The trend is then subtracted pivoted at the
     NTDE center t0 (e.g. 1992.0 for the 1983-2001 epoch) so the detrended
     series stays on the epoch datum.
  9. Diagnostics. Ljung-Box on the quasi-differenced residuals (structure
     beyond AR(1) means revisit QC); record span >= 30 yr (18.61-yr nodal
     cycle aliasing); NTDE monthly-mean average ~ 0 (epoch-datum check).
 10. External check. Compare b against NOAA's published trend for the station
     (COMPARE_NOAA); overlapping 95% CIs is the expected result.

Run
---
  1. pip install -r requirements.txt
  2. Edit the USER OPTIONS block below, then:  python run_water_level_detrending.py
     ...or from the repository root:
         python modules/water_level_detrending/run_water_level_detrending.py

Outputs (data/outputs/; series are Parquet with datum/units/provenance
metadata embedded in the file footer):
  <station>/monthly_means_<station>_<unit>_<datum>.parquet - monthly means
  <station>/trend_report_<station>_<unit>_<datum>.json     - b, CI, rho,
                                              diagnostics, choices
  <station>/dwl_<station>_<unit>_<datum>.parquet   - detrended water level
  <station>/trend_<station>_<unit>_<datum>.parquet - trend line per timestamp
  plots/trend_fit_<station>_<unit>_<datum>.png - monthly means, deseasonalized
                                              series (seasonal cycle removed),
                                              and the fitted trend line
  plots/dwl_<station>_<unit>_<datum>.png    - measured vs detrended series
  Every file is written in the units and datum you selected above, with the
  tag in its name (dwl_8518750_m_MSL.parquet), so different selections sit
  side by side instead of overwriting each other.
"""

from pathlib import Path

# Module root - every path in the options below is relative to this file.
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


# ===========================================================================
# USER OPTIONS  - edit anything in this block, then run the script
# ===========================================================================

# ── Mode selection ─────────────────────────────────────────────────────────
# "station" - batch over STATION_IDS: each gauge's hourly CSV
#             (water_level_<station>_<unit>_<datum>.parquet) is read from
#             WL_SOURCE_DIR, and acquired from NOAA when the store cannot
#             supply it (see the acquisition spec below).
# "path"    - single run on the explicit INPUT_CSV below; never downloads.
MODE = "station"

# ── MODE "station": gauges + where their raw hourly series live ────────────
# e.g.          8518750  8651370  8735180  8761724   8771450   9755371 8774770
#               Battery  Duck     Dauphin  GrandIsle Galveston SanJuan Rockport

STATION_IDS = ["8518750", "8651370", "8735180", "8761724", "8771450", "9755371", "8774770"]
# Managed station store: raw NOAA hourly water level, one folder per gauge.
# WLD owns this store; downstream modules (POT) point here for their raw data.
WL_SOURCE_DIR = DATA / "inputs" / "raw"

# ── Acquisition spec (station mode; download is AUTOMATIC) ─────────────────
# The three specs below define the data each gauge must have. A station file
# whose embedded metadata complies with all three is reused; anything else
# (missing file, missing metadata, different datum or units, coverage short
# of END_YEAR) is downloaded - there is no download switch.
#
# DATUM: vertical datum to request ("MSL", "NAVD88", "MLLW", ...). Checked
# per gauge against NOAA's established-datums listing: a gauge where it is
# not established (e.g. NAVD88 at San Juan) falls back to MSL for THAT gauge
# only, with a console warning. The datum actually served is embedded in the
# Parquet file's metadata, and figures/reports label whatever the file says.
DATUM          = "MSL"
DOWNLOAD_UNITS = "metric"       # NOAA API units: "metric" (m) or "english" (ft)
END_YEAR       = 2026           # data must cover through this year
START_YEAR     = 1900           # first year requested when a download runs


# ── MODE "path": one explicit hourly water-level CSV ───────────────────────
INPUT_CSV  = DATA / "inputs" / "water_level_8518750.csv"
STATION_ID = "8518750"          # labels outputs in path mode

# ── Source columns / display ───────────────────────────────────────────────
DATETIME_COL = "Date Time"
VALUE_COL    = "Water Level"
# FALLBACK display labels, used only when the input file carries no metadata
# (an externally supplied file in path mode). When metadata exists (Parquet
# footer, or a legacy CSV's .meta.json sidecar), axis labels and the trend
# report follow the datum/units of the data actually downloaded. Note: the
# Step 9 epoch-datum check and the NOAA published-trend comparison assume a
# metric, MSL (NTDE) referenced series.
UNITS  = "m"
VDATUM = "MSL"

# ── Monthly means (Step 2) ─────────────────────────────────────────────────
# Days' worth of valid data a month must hold to be kept. CO-OPS 053 averages
# COMPLETE calendar months; 28 days stays close while tolerating a few missing
# hours. (A 28-day February must therefore be essentially complete.)
MIN_VALID_DAYS = 28

# ── National Tidal Datum Epoch (NTDE) - two ways to specify it ─────────────
#   1) ONE epoch for every station: give a single year each.
#   2) PER-STATION epochs: lists parallel to STATION_IDS (length must match).
# The epoch sets the detrending pivot t0 (midpoint) and the epoch-datum check.

# e.g.          8518750  8651370  8735180  8761724   8771450   9755371 8774770
#               Battery  Duck     Dauphin  GrandIsle Galveston SanJuan Rockport
#               NA       SA       GoM      LA        TX        PR      TX
# NTDE_START = [1983,    1983,    1983,    2012.42,  1983,    1983,    2002]]
# NTDE_END   = [2001,    2001,    2001,    2016,     2001,    2001,    2006]]
NTDE_START = [1983,    1983,    1983,    2012.42,  1983,    1983,    2002]
NTDE_END   = [2001,    2001,    2001,    2016,     2001,    2001,    2006]

# ── Trend application ──────────────────────────────────────────────────────
# The trend is always pivoted at t0 = the NTDE center (CO-OPS 053); set the
# epoch above. There is no alternative origin.

# Impose a known slope (value-units/yr, e.g. +0.0029 m/yr) instead of fitting
# per CO-OPS 053. Same scalar-or-per-station rule as NTDE; None fits.
SLOPE_PER_YEAR = None

# ── Fit refinements (rarely edited) ────────────────────────────────────────
# Confirmed step discontinuities (gauge relocation / datum shift): dates as
# "YYYY-MM-DD". A flat list applies to every station; a list of lists is
# per-station (parallel to STATION_IDS).
LEVEL_SHIFTS = []
# Restrict the FIT to a decimal-year window (detrending still uses the full
# record). None fits everything; set both to reproduce a published span.
FIT_START_YEAR = None
FIT_END_YEAR   = None

# ── External check (Step 10) ───────────────────────────────────────────────
COMPARE_NOAA = True             # fetch NOAA's published trend and report CI overlap

# ── Data layout ─────────────────────────────────────────────────────────────
# Station mode derives per-station folders under DATA; the two below are used
# only by MODE "path".
OUTPUT_DIR = DATA / "outputs"
PLOTS_DIR  = DATA / "outputs" / "plots"

# ===========================================================================
# END USER OPTIONS  - nothing below should need editing for routine use
# ===========================================================================


# ── Launcher plumbing (CyHAN v2.2 A.5 path anchoring; no user options) ─────
import os
import sys

# Guarantee headless rendering (no display needed) unless the operator overrides.
os.environ.setdefault("MPLBACKEND", "Agg")

_BACKEND_PY = ROOT / "backend" / "python"
_COMMON_PY  = ROOT.parents[1] / "common" / "python"   # shared CyHAN common library (5.2)
for _p in (_BACKEND_PY, _COMMON_PY):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


CONFIG = {
    # source columns / display
    "datetime_col": DATETIME_COL,
    "value_col":    VALUE_COL,
    "units":        UNITS,
    "vdatum":       VDATUM,

    # acquisition spec (station mode)
    "datum":          DATUM,
    "download_units": DOWNLOAD_UNITS,
    "start_year":     START_YEAR,
    "end_year":       END_YEAR,

    # method knobs
    "min_valid_days":   MIN_VALID_DAYS,
    "ntde_start":       NTDE_START,
    "ntde_end":         NTDE_END,
    "slope_per_year":   SLOPE_PER_YEAR,
    "level_shifts":     LEVEL_SHIFTS,
    "fit_start_year":   FIT_START_YEAR,
    "fit_end_year":     FIT_END_YEAR,
    "compare_noaa":     COMPARE_NOAA,
}

if MODE == "station":
    CONFIG.update({
        "station_ids":   STATION_IDS,
        "wl_source_dir": WL_SOURCE_DIR,
        "data_dir":      DATA,
    })
elif MODE == "path":
    CONFIG.update({
        "station_id": STATION_ID,
        "wl_csv":     INPUT_CSV,
        "output_dir": OUTPUT_DIR,
        "plots_dir":  PLOTS_DIR,
    })
else:
    raise SystemExit(f"MODE must be 'station' or 'path', got {MODE!r}")


def main():
    # The orchestrator entry (api_water_level_detrending) lives in
    # backend/python, added to sys.path above at runtime. Resolve it
    # dynamically so there is no static import for the IDE to flag.
    from importlib import import_module
    import_module("api_water_level_detrending").run(CONFIG)

if __name__ == "__main__":
    main()
