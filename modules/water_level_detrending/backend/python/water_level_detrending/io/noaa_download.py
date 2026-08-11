"""noaa_download - fetch NOAA water level / tide prediction CSVs, datum-aware.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Downloads a NOAA Tides & Currents product for a station, one calendar year at
a time, and concatenates the valid years into a single CSV in NOAA's original
column layout. Network access is intrinsic to this engine; it owns its own
HTTP session with retry/backoff to tolerate the API's transient 5xx/504s.

This is the single home of NOAA water-level acquisition in PyStorm (moved
here from the POT module, which now imports it). Two capabilities beyond the
raw fetch:

  resolve_datum   per-gauge vertical-datum resolution with explicit fallback.
                  The data API silently serves values even when the requested
                  datum is NOT supported at a station (verified: datum=NAVD at
                  9755371 returns data although the gauge has no NAVD88), so
                  availability is checked against the authoritative mdapi
                  datums listing instead, and an unavailable datum falls back
                  (default MSL) for THAT gauge only.
  embedded meta   downloads are saved as Parquet with the datum actually
                  used, units, time zone, and years embedded in the file
                  footer (see ``series_io``), so downstream labeling reflects
                  the data instead of a config knob and metadata cannot be
                  separated from the series. The ``.meta.json`` sidecar
                  helpers remain for legacy CSV downloads.

Products
--------
  "hourly_height"  observed water level   -> water_level_<station>.parquet
  "predictions"    astronomical tide      -> tide_prediction_<station>.parquet
"""

from __future__ import annotations

import io
import json
import time
from datetime import date
from pathlib import Path
from typing  import Iterable, List, Optional, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry

_PRODUCT_BASENAME = {
    "hourly_height": "water_level",
    "predictions":   "tide_prediction",
}

_MDAPI_DATUMS_URL = ("https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/"
                     "stations/{station}/datums.json")

# Data-API datum code -> display label (the name the mdapi listing uses).
_DATUM_LABELS = {
    "MHHW": "MHHW", "MHW": "MHW", "MTL": "MTL", "MSL": "MSL", "MLW": "MLW",
    "MLLW": "MLLW", "NAVD": "NAVD88", "IGLD": "IGLD85", "STND": "STND",
}
# Accepted operator spellings -> data-API code.
_DATUM_CODES = {**{c: c for c in _DATUM_LABELS},
                **{label: code for code, label in _DATUM_LABELS.items()}}


def datum_code(datum: str) -> str:
    """Normalize an operator datum spelling to the data-API code.

    Accepts either the API code or the common name ("NAVD" or "NAVD88",
    "IGLD" or "IGLD85"); case-insensitive.
    """
    code = _DATUM_CODES.get(str(datum).strip().upper())
    if code is None:
        raise ValueError(
            f"unknown vertical datum {datum!r}; expected one of "
            f"{sorted(set(_DATUM_CODES))}")
    return code


def datum_label(datum: str) -> str:
    """Display label for a datum in any accepted spelling (e.g. NAVD -> NAVD88)."""
    return _DATUM_LABELS[datum_code(datum)]


def fetch_station_datums(station_id: str, timeout: float = 30.0) -> dict:
    """Published datum elevations for one station, in meters above station datum.

    Returns ``{"epoch": <str>, "units": "meters", "values": {name: elevation}}``
    with names as NOAA publishes them (MLLW, MSL, MHHW, NAVD88, ...). The
    difference between two entries is the exact constant separating water
    levels referenced to those datums, which is what makes on-read datum
    conversion possible without re-downloading.
    """
    resp = requests.get(_MDAPI_DATUMS_URL.format(station=station_id),
                        params={"units": "metric"}, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    values = {d["name"]: float(d["value"])
              for d in (payload.get("datums") or []) if d.get("value") is not None}
    return {"epoch":  payload.get("epoch"),
            "units":  payload.get("units", "meters"),
            "values": values}


def resolve_datum(
    station_id: str,
    requested:  str,
    fallback:   str = "MSL",
    timeout:    float = 30.0,
) -> Tuple[str, str, bool]:
    """Resolve the vertical datum to download for one gauge.

    Checks the mdapi datums listing for the station; when the requested datum
    is not established there, the fallback datum is used for THAT gauge. This
    check is mandatory because the data API silently returns values even for
    an unsupported datum rather than erroring.

    Returns
    -------
    (code, label, fell_back) : (str, str, bool)
        Data-API datum code to request, its display label (e.g. "NAVD88"),
        and whether the fallback was taken.

    Raises
    ------
    RuntimeError
        When the availability listing cannot be retrieved (proceeding blind
        could silently mislabel a whole record).
    """
    req_code = datum_code(requested)
    fb_code  = datum_code(fallback)
    if req_code == fb_code:
        return req_code, _DATUM_LABELS[req_code], False

    try:
        resp = requests.get(_MDAPI_DATUMS_URL.format(station=station_id),
                            timeout=timeout)
        resp.raise_for_status()
        names = {d.get("name", "").upper()
                 for d in (resp.json().get("datums") or [])}
    except Exception as exc:                                   # noqa: BLE001
        raise RuntimeError(
            f"station {station_id}: cannot verify that datum "
            f"{_DATUM_LABELS[req_code]} is established (mdapi datums lookup "
            f"failed: {exc}). Retry, or request the fallback datum directly.") from exc

    if _DATUM_LABELS[req_code].upper() in names or req_code in names:
        return req_code, _DATUM_LABELS[req_code], False
    return fb_code, _DATUM_LABELS[fb_code], True


def download_noaa_wl_data(
    station_id:   str,
    years:        Iterable[int],
    product:      str,
    output_dir:   Path,
    datum:        str   = "MSL",
    time_zone:    str   = "GMT",
    units:        str   = "metric",
    interval:     Optional[str] = None,
    *,
    datum_requested: Optional[str] = None,   # pre-fallback request, for spec checks
    timeout_sec:    float = 60.0,
    max_retries:    int   = 99,
    retry_backoff:  float = 1.5,
    sleep_between:  float = 0.2,
) -> Optional[Path]:
    """Download a NOAA product by year and save one concatenated CSV.

    Parameters
    ----------
    station_id : str
        NOAA station ID (e.g. "8518750").
    years : iterable of int
        Calendar years to request (inclusive). Years with no valid data are
        skipped.
    product : {"hourly_height", "predictions"}
        Observed water level or astronomical tide prediction.
    output_dir : Path
        Destination directory (created if absent). The file is named
        ``water_level_<station>.parquet`` or
        ``tide_prediction_<station>.parquet``, with datum/units/years
        embedded in the Parquet footer.
    datum, time_zone, units : str
        Passed through to the NOAA API. ``datum`` accepts either the API code
        or the common name and should come from ``resolve_datum`` when the
        gauge's datum support is not already known.
    interval : str or None
        Sampling interval passed to the API. For ``predictions`` use ``"h"`` to
        request HOURLY tide (default 6-minute otherwise). Ignored by
        ``hourly_height``, which is inherently hourly. ``None`` omits the param.

    Returns
    -------
    Path or None
        Path to the saved CSV, or None if no valid data was found.
    """
    product = product.strip().lower()
    if product not in _PRODUCT_BASENAME:
        raise ValueError("product must be 'hourly_height' or 'predictions'")
    code = datum_code(datum)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    session = _session_with_retries(max_retries, retry_backoff)

    dfs: List[pd.DataFrame] = []
    ok_years: List[int] = []
    for year in sorted({int(y) for y in years}):
        url = _build_noaa_url(product, station_id, year, code, time_zone, units, interval)
        try:
            resp = session.get(url, timeout=timeout_sec)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text), dtype=str, on_bad_lines="skip")
            if not df.empty and _has_datetime_value_pair(df):
                dfs.append(df)
                ok_years.append(year)
                print(f"  [download] {station_id} {product} {year}: ok")
            else:
                print(f"  [download] {station_id} {product} {year}: no valid data")
        except requests.exceptions.RequestException as e:
            print(f"  [download] {station_id} {product} {year}: error - {e}")
        finally:
            if sleep_between > 0:
                time.sleep(sleep_between)

    if not dfs:
        print(f"  [download] {station_id} {product}: no valid data in any year")
        return None

    combined = pd.concat(dfs, ignore_index=True)
    combined.replace(r"^\s*$", pd.NA, regex=True, inplace=True)
    combined.columns = [str(c).strip() for c in combined.columns]

    # Typed columns: the first column is the timestamp; the rest become
    # numeric when they parse cleanly (flag columns of 0/1 do), otherwise
    # they stay as strings.
    dt_col = combined.columns[0]
    combined[dt_col] = pd.to_datetime(combined[dt_col], errors="coerce")
    for c in combined.columns[1:]:
        numeric = pd.to_numeric(combined[c], errors="coerce")
        n_str = combined[c].notna().sum()
        if n_str == 0 or numeric.notna().sum() >= 0.9 * n_str:
            combined[c] = numeric

    from .series_io import UNIT_LABELS, series_name, write_series_parquet
    unit_label = UNIT_LABELS.get(units, units)
    # The station's datum table travels with the series so any established
    # datum can be derived later without another download.
    try:
        datums = fetch_station_datums(station_id)
    except Exception as exc:                                   # noqa: BLE001
        print(f"  [download] datum table unavailable ({exc}); "
              "datum conversion will need a later fetch")
        datums = None
    out_path = write_series_parquet(
        combined,
        output_dir / series_name(_PRODUCT_BASENAME[product], str(station_id),
                                 unit_label, _DATUM_LABELS[code]),
        {
            "station_id":  str(station_id),
            "product":     product,
            "datum":       code,
            "datum_label": _DATUM_LABELS[code],
            "datum_requested": datum_code(datum_requested) if datum_requested else code,
            "units":       units,
            "unit_label":  unit_label,
            "time_zone":   time_zone,
            "years":       [min(ok_years), max(ok_years)],
            "retrieved":   date.today().isoformat(),
            "source":      "noaa_datagetter",
            "datums":      datums,
        })
    print(f"  [download] saved: {out_path}")
    return out_path


def write_download_meta(csv_path: Path, *, station_id: str, product: str,
                        datum: str, time_zone: str, units: str,
                        years: Tuple[int, int], note: str = "") -> Path:
    """Write the ``<name>.meta.json`` sidecar describing a downloaded CSV."""
    meta = {
        "station_id":  str(station_id),
        "product":     product,
        "datum":       datum_code(datum),
        "datum_label": datum_label(datum),
        "time_zone":   time_zone,
        "units":       units,
        "years":       [int(years[0]), int(years[1])],
        "retrieved":   date.today().isoformat(),
    }
    if note:
        meta["note"] = note
    path = _meta_path(csv_path)
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def read_download_meta(csv_path: Path) -> Optional[dict]:
    """Sidecar metadata for a downloaded CSV, or None when absent/unreadable."""
    path = _meta_path(csv_path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _meta_path(csv_path: Path) -> Path:
    """``water_level_8518750.csv`` -> ``water_level_8518750.meta.json``."""
    csv_path = Path(csv_path)
    return csv_path.with_suffix(".meta.json")


def _session_with_retries(max_retries: int, backoff_factor: float) -> requests.Session:
    """A requests Session that auto-retries on 403/429/5xx (incl. 504).

    403 is in the retry list deliberately. The NOAA endpoint answers a sustained
    request burst with 403 Forbidden rather than 429, so a long per-year sweep
    can start refusing part way through even though the station and product are
    valid. Treating it as permanent loses a whole product silently; treating it
    as transient recovers it under the same backoff as a 5xx.
    """
    session = requests.Session()
    # Identify the client. The default python-requests agent is a common target
    # for throttling on public APIs.
    session.headers.update({
        "User-Agent": "PyStorm/water_level_detrending (coastal hazard analysis)",
        "Accept": "text/csv,*/*",
    })
    retry = Retry(
        total=max_retries, connect=max_retries, read=max_retries, status=max_retries,
        backoff_factor=backoff_factor,
        status_forcelist=(403, 429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _build_noaa_url(
    product:   str,
    station_id: str,
    year:      int,
    datum:     str,
    time_zone: str,
    units:     str,
    interval:  Optional[str] = None,
) -> str:
    """Build the NOAA Tides & Currents datagetter URL for one calendar year."""
    url = (
        "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?"
        f"product={product}"
        f"&begin_date={year}0101&end_date={year}1231"
        f"&datum={datum}"
        f"&station={station_id}"
        f"&time_zone={time_zone}"
        f"&units={units}"
        f"&format=csv"
    )
    if interval:
        url += f"&interval={interval}"
    return url


def _has_datetime_value_pair(df: pd.DataFrame) -> bool:
    """True if any adjacent (datetime, numeric) column pair has a valid row."""
    ncol = len(df.columns)
    for i in range(ncol - 1):
        dt  = pd.to_datetime(df.iloc[:, i], errors="coerce")
        val = pd.to_numeric(df.iloc[:, i + 1], errors="coerce")
        if (dt.notna() & val.notna()).any():
            return True
    return False
