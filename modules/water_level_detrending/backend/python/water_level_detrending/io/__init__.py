"""io - file and network I/O for the WLD module.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

  read_series                   Parquet/CSV series reader -> (df, metadata)
  write_series_parquet          Parquet writer with embedded PyStorm metadata
  read_parquet_meta             embedded metadata of a Parquet series
  resolve_series_path           prefer the .parquet twin, fall back to .csv
  series_name                   canonical <kind>_<station>_<unit>_<datum> name
  find_series                   locate a stored series by station/units/datum
  read_time_series_csv          normalized ("datetime", "value") CSV reader
  write_series_csv              two-column CSV writer with human-friendly headers
  download_noaa_wl_data         NOAA product download (datum-aware, Parquet + meta)
  resolve_datum                 per-gauge datum resolution with explicit fallback
  read_download_meta            legacy .meta.json sidecar for a CSV download
  write_download_meta           write/backfill a legacy sidecar
  datum_code / datum_label      datum spelling normalization
  fetch_published_trend         NOAA dpapi published sea-level trend (Step 10 check)
  fetch_published_monthly_means NOAA's official monthly mean MSL series
"""

from .time_series_csv import read_time_series_csv, write_series_csv
from .noaa_download   import (datum_code, datum_label, download_noaa_wl_data,
                              fetch_station_datums, read_download_meta,
                              resolve_datum, write_download_meta)
from .series_io       import (UNIT_LABELS, convert_series, ensure_datums,
                              find_series, read_parquet_meta, read_series,
                              resolve_series_path, series_name,
                              write_series_parquet)
from .noaa_trends     import fetch_published_monthly_means, fetch_published_trend

__all__ = [
    "convert_series",
    "ensure_datums",
    "fetch_station_datums",
    "read_series",
    "write_series_parquet",
    "read_parquet_meta",
    "resolve_series_path",
    "series_name",
    "find_series",
    "UNIT_LABELS",
    "read_time_series_csv",
    "write_series_csv",
    "download_noaa_wl_data",
    "resolve_datum",
    "read_download_meta",
    "write_download_meta",
    "datum_code",
    "datum_label",
    "fetch_published_trend",
    "fetch_published_monthly_means",
]
