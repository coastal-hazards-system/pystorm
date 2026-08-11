"""series_io - Parquet series carrier with embedded PyStorm metadata.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

The water-level chain's native on-disk format. A Parquet file carries the
series (typed columns, no datetime re-parsing) AND its provenance in the file
footer under the ``pystorm`` key: station, product, vertical datum, units,
time zone, and any processing applied (e.g. the detrending slope and pivot).
Data and metadata travel in one file, so they cannot drift apart the way a
CSV + sidecar pair can.

Readers dispatch on suffix: ``.parquet`` files yield their embedded metadata;
legacy ``.csv`` files fall back to the ``.meta.json`` sidecar (or None), so
records downloaded before the migration keep working.

Metadata keys (all optional, string/number/list values):
  station_id, product, datum (API code), datum_label, units
  ("metric"/"english"), unit_label ("m"/"ft"), time_zone, years, retrieved,
  source_file, processing, slope_per_year, slope_source, pivot,
  center_method, ntde
"""

from __future__ import annotations

import json
from pathlib import Path
from typing  import Optional, Sequence, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .time_series_csv import read_time_series_csv
from .noaa_download   import read_download_meta

_PYSTORM_KEY = b"pystorm"

# NOAA API units token <-> display unit label.
UNIT_LABELS = {"metric": "m", "english": "ft"}
UNIT_TOKENS = {v: k for k, v in UNIT_LABELS.items()}

# Exact length conversions from meters.
_M_TO = {"m": 1.0, "ft": 1.0 / 0.3048}

# Metadata scalars carried in the series' own length units (per year for the
# slope); they scale with a units change and are invariant to a datum change.
_UNIT_BEARING_META = ("slope_per_year",)


def convert_series(
    df:         pd.DataFrame,
    meta:       Optional[dict],
    value_cols: Sequence[str],
    units:      Optional[str] = None,
    datum:      Optional[str] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Re-express a stored series in other units and/or on another datum.

    Both transforms are exact: units are a scale factor, and a vertical datum
    change is the constant separating the two datums at that station (from the
    published datum table carried in ``meta["datums"]``). Applying them on
    read is why only ONE canonical series needs storing - every combination is
    derivable, and they cannot drift apart.

    Parameters
    ----------
    df : DataFrame
        Series to convert (not modified in place).
    meta : dict
        The series' embedded metadata; must carry ``unit_label`` /
        ``datum_label`` and, for a datum change, the ``datums`` table.
    value_cols : sequence of str
        Columns holding water levels. Named explicitly so companion columns
        (counts, completeness fractions, timestamps) are never scaled.
    units : {"m", "ft"}, optional
        Target units; ``None`` keeps the current units.
    datum : str, optional
        Target vertical datum label (e.g. "NAVD88"); ``None`` keeps it.

    Returns
    -------
    (df, meta) : (DataFrame, dict)
        The converted series and its updated metadata.

    Raises
    ------
    ValueError
        When the source labels or the datum table needed for the requested
        conversion are missing, or the target datum is not established at the
        station - never a silent, wrong conversion.
    """
    meta = dict(meta or {})
    src_unit  = meta.get("unit_label")
    src_datum = meta.get("datum_label")
    out = df.copy()

    if datum and datum != src_datum:
        if not src_datum:
            raise ValueError("source datum unknown; cannot convert")
        table = (meta.get("datums") or {}).get("values") or {}
        missing = [d for d in (src_datum, datum) if d not in table]
        if missing:
            raise ValueError(
                f"datum table lacks {', '.join(missing)} for this station "
                f"(available: {sorted(table) or 'none'}); the target datum may "
                "not be established there")
        # Elevations are given above station datum, so a water level referenced
        # to the higher datum reads lower by exactly their separation.
        shift_m = table[src_datum] - table[datum]
        if src_unit and src_unit != "m":                 # shift is metric
            shift_m *= _M_TO[src_unit]
        for c in value_cols:
            out[c] = out[c] + shift_m
        meta["datum_label"] = datum
        meta["datum"] = datum

    if units and units != src_unit:
        if src_unit not in _M_TO or units not in _M_TO:
            raise ValueError(f"cannot convert units {src_unit!r} -> {units!r}")
        factor = _M_TO[units] / _M_TO[src_unit]
        for c in value_cols:
            out[c] = out[c] * factor
        meta["unit_label"] = units
        meta["units"] = UNIT_TOKENS.get(units, units)
        # Unit-bearing scalars in the metadata scale with the data, or the
        # file would advertise a slope in the units it no longer uses.
        for key in _UNIT_BEARING_META:
            if isinstance(meta.get(key), (int, float)):
                meta[key] = meta[key] * factor

    return out, meta


def write_series_parquet(
    df:   pd.DataFrame,
    path: Path,
    meta: Optional[dict] = None,
) -> Path:
    """Write a DataFrame to Parquet with PyStorm metadata in the footer.

    Columns are written as-is (typed); ``meta`` is JSON-encoded under the
    ``pystorm`` footer key. Returns the output path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    footer = dict(table.schema.metadata or {})
    footer[_PYSTORM_KEY] = json.dumps(meta or {}).encode("utf-8")
    pq.write_table(table.replace_schema_metadata(footer), path)
    return path


def read_parquet_meta(path: Path) -> Optional[dict]:
    """PyStorm metadata embedded in a Parquet file, or None when absent."""
    try:
        footer = pq.read_schema(Path(path)).metadata or {}
        blob = footer.get(_PYSTORM_KEY)
        return json.loads(blob.decode("utf-8")) if blob else None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def read_series(
    path:         Path,
    datetime_col: str,
    value_col:    str,
) -> Tuple[pd.DataFrame, Optional[dict]]:
    """Load a series file (Parquet or legacy CSV) with its metadata.

    Returns
    -------
    (df, meta)
        ``df`` normalized to ``("datetime", "value")`` sorted ascending, NaN
        values preserved; ``meta`` is the embedded Parquet metadata, the CSV's
        ``.meta.json`` sidecar, or None.
    """
    path = Path(path)
    if path.suffix.lower() != ".parquet":
        return read_time_series_csv(path, datetime_col, value_col), read_download_meta(path)

    if not path.is_file():
        raise FileNotFoundError(f"input series not found: {path}")
    df = pd.read_parquet(path)
    df.columns = [str(c).strip() for c in df.columns]
    if datetime_col not in df.columns:
        raise KeyError(f"missing datetime column '{datetime_col}' in {path.name}")
    if value_col not in df.columns:
        raise KeyError(f"missing value column '{value_col}' in {path.name}")
    out = df[[datetime_col, value_col]].copy()
    out.columns = ["datetime", "value"]
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")
    out["value"]    = pd.to_numeric(out["value"], errors="coerce")
    out = (out.dropna(subset=["datetime"])
              .sort_values("datetime").reset_index(drop=True))
    return out, read_parquet_meta(path)


def ensure_datums(path: Path, station_id: str, timeout: float = 30.0) -> Optional[dict]:
    """Guarantee a stored Parquet series carries the station's datum table.

    Without the table no datum conversion is possible, so a series that
    predates it (or whose fetch failed) is topped up here: the table is
    fetched once and the file rewritten with it embedded. Returns the table,
    or None when it is unavailable (the series is left untouched).
    """
    path = Path(path)
    if path.suffix.lower() != ".parquet":
        return None
    meta = read_parquet_meta(path) or {}
    table = meta.get("datums")
    if table and table.get("values"):
        return table

    from .noaa_download import fetch_station_datums
    try:
        table = fetch_station_datums(station_id, timeout=timeout)
    except Exception as exc:                                   # noqa: BLE001
        print(f"    WARNING: datum table unavailable for {station_id} ({exc}); "
              "datum conversion will not be possible for this series")
        return None

    meta["datums"] = table
    write_series_parquet(pd.read_parquet(path), path, meta)
    print(f"    [io] datum table added to {path.name} "
          f"(epoch {table.get('epoch')}, {len(table.get('values') or {})} datums)")
    return table


def series_name(kind: str, station: str, unit_label: str, datum_label: str,
                suffix: str = ".parquet") -> str:
    """Canonical series filename: ``<kind>_<station>_<unit>_<datum><suffix>``.

    The datum and units are part of the NAME as well as the metadata, so the
    same gauge on different datums (or units) coexists in one folder instead
    of overwriting itself. Metadata remains authoritative; the name is a
    human- and glob-friendly convenience.
    """
    return f"{kind}_{station}_{unit_label}_{datum_label}{suffix}"


def find_series(
    directory:   Path,
    kind:        str,
    station:     str,
    unit_label:  Optional[str] = None,
    datum_label: Optional[str] = None,
) -> Optional[Path]:
    """Locate a stored series by station and (optionally) units/datum.

    Matches on the file's EMBEDDED metadata, not its name, so files written
    before the naming convention are still found. Parquet is preferred over
    legacy CSV; among equals the most recently modified wins.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return None
    hits = []
    for path in list(directory.glob(f"{kind}_{station}*.parquet")) + \
                list(directory.glob(f"{kind}_{station}*.csv")):
        meta = (read_parquet_meta(path) if path.suffix == ".parquet"
                else read_download_meta(path)) or {}
        if unit_label and meta.get("unit_label", UNIT_LABELS.get(meta.get("units"))) \
                != unit_label:
            continue
        if datum_label and meta.get("datum_label") != datum_label:
            continue
        hits.append(path)
    if not hits:
        return None
    hits.sort(key=lambda p: (p.suffix != ".parquet", -p.stat().st_mtime))
    return hits[0]


def resolve_series_path(path: Path) -> Optional[Path]:
    """Existing on-disk variant of a series path: Parquet preferred, CSV legacy.

    Given either spelling, returns the ``.parquet`` twin when it exists, else
    the ``.csv`` twin, else None.
    """
    path = Path(path)
    for candidate in (path.with_suffix(".parquet"), path.with_suffix(".csv")):
        if candidate.is_file():
            return candidate
    return None
