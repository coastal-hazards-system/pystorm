"""water_level_detrending - NOAA CO-OPS 053 sea-level trend fit and detrending.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

The single home of the water-level detrending workflow (Zervas 2009): QC'd
monthly means, the seasonal-plus-trend regression with Cochrane-Orcutt AR(1)
GLS errors, its diagnostics, and the trend subtraction itself. Sibling modules
(peaks_over_threshold, probabilistic_simulation_technique) point here instead
of hosting their own detrending code.

  config        WLDConfig job request
  monthly       QC'd calendar-month means (Steps 1-2)
  trend         seasonal + trend OLS -> Cochrane-Orcutt GLS (Steps 3-8)
  diagnostics   Ljung-Box / record span / epoch datum / published check (9-10)
  detrend       trend application, NTDE utilities, gap filling
  io            series CSV read/write, datum-aware NOAA download,
                published-trend fetch
  postproc      trend-fit and detrending figures
  orchestrator  file-level workflow wiring the engines together
"""

from .config       import WLDConfig
from .io           import (datum_code, datum_label, download_noaa_wl_data,
                           read_download_meta, resolve_datum)
from .monthly      import monthly_means, month_index
from .trend        import SeasonalTrendFit, fit_seasonal_trend
from .diagnostics  import (MIN_RECORD_YEARS, LjungBoxResult, epoch_mean,
                           ljung_box, record_span_years, trends_overlap)
from .detrend      import (SECONDS_PER_YEAR, apply_detrend,
                           decimal_year_to_timestamp, fill_missing_time_steps,
                           ntde_midpoint_timestamp, resolve_center)
from .orchestrator import WLDOrchestrator, WLDResult

__all__ = [
    "WLDConfig",
    "datum_code", "datum_label", "download_noaa_wl_data",
    "read_download_meta", "resolve_datum",
    "monthly_means", "month_index",
    "SeasonalTrendFit", "fit_seasonal_trend",
    "MIN_RECORD_YEARS", "LjungBoxResult", "epoch_mean", "ljung_box",
    "record_span_years", "trends_overlap",
    "SECONDS_PER_YEAR", "apply_detrend", "decimal_year_to_timestamp",
    "fill_missing_time_steps", "ntde_midpoint_timestamp", "resolve_center",
    "WLDOrchestrator", "WLDResult",
]
