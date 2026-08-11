"""config - pydantic model for the WLD job request.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Defines the configuration surface for a single water-level detrending run
(one station record). Validated on construction; downstream code may assume
types and ranges are honoured.

Public API
----------
  WLDConfig    detrending run request (one station / one series)
"""

from pathlib import Path
from typing  import List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator


class WLDConfig(BaseModel):
    """Top-level water-level detrending job request.

    A run reads an hourly water-level CSV at ``wl_csv`` (columns
    ``datetime_col`` / ``value_col``), forms QC'd monthly means, fits the
    CO-OPS 053 seasonal-plus-trend model with AR(1) GLS errors (unless
    ``slope_per_year`` imposes a slope), runs the diagnostics, subtracts the
    trend pivoted at the chosen center, and writes the detrended series, the
    trend line, the monthly means, a trend report, and diagnostic figures.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    # ── I/O ────────────────────────────────────────────────────────────────
    station_id:   str
    # Exactly one source: an explicit series file (path mode; never
    # downloads), or a managed station store (station mode; spec-driven
    # automatic acquisition, see the download block below).
    wl_csv:        Optional[Path] = None
    wl_source_dir: Optional[Path] = None
    output_dir:   Path
    plots_dir:    Path
    datetime_col: str = "Date Time"
    value_col:    str = "Water Level"

    # ── Display (fallback labels only) ─────────────────────────────────────
    # Used when no download sidecar (.meta.json) accompanies the input CSV;
    # with a sidecar present, units and datum labels come from the metadata of
    # the data actually downloaded.
    units:  str = "m"
    vdatum: str = "MSL"

    # ── Source acquisition (station mode; automatic, spec-driven) ──────────
    # The acquisition SPEC is (datum, download_units, end_year). An existing
    # station file whose embedded metadata complies with all three is reused;
    # anything else (missing file, missing metadata, different datum or
    # units, coverage short of end_year) triggers a download - no knob.
    #
    # datum: requested vertical datum (NOAA code or common name, e.g. "MSL",
    # "NAVD88"). Checked per gauge against the mdapi datums listing; a gauge
    # where it is not established falls back to datum_fallback (that gauge
    # only), recorded in the file metadata and the console log.
    datum:          str = "MSL"
    datum_fallback: str = "MSL"
    download_units: Literal["metric", "english"] = "metric"
    start_year:     int = 1900
    end_year:       int = 2026

    @model_validator(mode="after")
    def _exactly_one_source(self):
        if (self.wl_csv is None) == (self.wl_source_dir is None):
            raise ValueError(
                "provide exactly one of wl_csv (explicit series file, path "
                "mode) or wl_source_dir (managed station store)")
        return self

    # ── Monthly means (Step 2) ─────────────────────────────────────────────
    # Days' worth of valid samples a month must hold to be kept. CO-OPS 053
    # uses COMPLETE calendar months; 28 days stays close while tolerating a
    # few missing hours. Stated explicitly in every trend report.
    min_valid_days: float = Field(default=28.0, gt=0.0)

    # ── Fit window (optional restriction, decimal years) ───────────────────
    # None fits the full record. Set both to reproduce a published span, e.g.
    # NOAA's start/end dates when validating against their trend.
    fit_start_year: Optional[float] = None
    fit_end_year:   Optional[float] = None      # inclusive month containing this time

    # ── Level shifts (Step 1/4) ────────────────────────────────────────────
    # Confirmed step discontinuities (gauge relocation, datum shift); each adds
    # an indicator column 1(t >= shift) to the design matrix.
    level_shifts: List[str] = Field(default_factory=list)

    # ── AR(1) GLS (Steps 6-8) ──────────────────────────────────────────────
    ar_tol:      float = Field(default=1e-4, gt=0.0)
    ar_max_iter: int   = Field(default=25, ge=1)

    # ── Diagnostics (Step 9) ───────────────────────────────────────────────
    ljung_box_lags: int   = Field(default=12, ge=1)
    # Epoch-datum check tolerance on |mean| of the NTDE monthly means (units).
    epoch_mean_tol: float = Field(default=0.02, gt=0.0)

    # ── External check (Step 10) ───────────────────────────────────────────
    # Fetch NOAA's published trend for the station and report CI overlap; a
    # network failure downgrades to a warning, never a run failure.
    compare_noaa: bool = True

    # ── Detrend application ────────────────────────────────────────────────
    # The trend is pivoted at t0 = the NTDE center (CO-OPS 053); there is no
    # alternative origin, so the detrended series stays on the epoch datum.
    # NTDE bounds may be fractional calendar years (e.g. 2012.42).
    ntde_start: float = 1983
    ntde_end:   float = 2001
    # Impose a known slope (value-units/yr, e.g. +0.0029 m/yr) instead of
    # fitting one. None (default) fits per CO-OPS 053.
    slope_per_year: Optional[float] = None
