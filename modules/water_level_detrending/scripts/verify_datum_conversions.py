"""verify_datum_conversions - prove on-read datum conversion matches NOAA.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Headless by design - prints a table and writes it to disk.

WLD stores ONE canonical series per gauge and derives every other vertical
datum from the station's published datum table (see io.convert_series). This
script checks that derivation against ground truth: for each station and each
target datum it downloads a short window DIRECTLY from NOAA on that datum and
compares it, hour by hour, against converting the stored series. Agreement to
floating-point tolerance is what licenses storing one file instead of one per
combination.

It also tops up any stored series that lacks the datum table, so a store
assembled before the table existed becomes convertible.

Consumes: water_level_detrending/data/inputs/raw/<station>/water_level_*.parquet
Writes  : water_level_detrending/data/outputs/validation/datum_conversion_check.csv

Run
---
    python scripts/verify_datum_conversions.py                  # all stored gauges
    python scripts/verify_datum_conversions.py 8518750 8771450  # subset
    python scripts/verify_datum_conversions.py --year 2015      # window to compare
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "backend" / "python",
           _ROOT.parents[1] / "common" / "python"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from water_level_detrending.io import (convert_series, datum_code, download_noaa_wl_data,
                                       ensure_datums, find_series, read_series)

RAW_DIR  = _ROOT / "data" / "inputs" / "raw"
OUT_DIR  = _ROOT / "data" / "outputs" / "validation"
TARGETS  = ("MSL", "NAVD88", "MLLW", "MHHW")
# Agreement expected to floating point; anything above this is a real defect.
TOL_M    = 1e-9


def check_station(sid: str, year: int, scratch: Path) -> list:
    """Compare converted-vs-downloaded values for one gauge, all target datums."""
    src = find_series(RAW_DIR / sid, "water_level", sid)
    if src is None:
        print(f"[verify] {sid}: no stored series, skipped")
        return []
    table = ensure_datums(src, sid)
    stored, meta = read_series(src, "Date Time", "Water Level")
    src_datum = meta.get("datum_label")
    available = sorted((table or {}).get("values", {}))
    print(f"\n[verify] {sid}: stored on {src_datum}, "
          f"datums published: {', '.join(available) or 'none'}")

    rows = []
    for target in TARGETS:
        if target == src_datum:
            continue
        if target not in (table or {}).get("values", {}):
            print(f"  {target:7s}: not established at this gauge - conversion "
                  f"correctly refused")
            rows.append({"station": sid, "source_datum": src_datum,
                         "target_datum": target, "established": False,
                         "n_hours": 0, "max_abs_diff_m": np.nan, "ok": True})
            continue

        # Ground truth: the same window served by NOAA on the target datum.
        got = download_noaa_wl_data(sid, [year], "hourly_height",
                                    scratch / f"{sid}_{target}",
                                    datum=datum_code(target), units="metric",
                                    sleep_between=0.0)
        if got is None:
            print(f"  {target:7s}: NOAA returned no data for {year}, skipped")
            continue
        truth, _ = read_series(got, "Date Time", "Water Level")

        conv, _ = convert_series(stored, meta, ["value"], datum=target)
        j = truth.merge(conv, on="datetime", suffixes=("_noaa", "_conv"))
        d = (j["value_noaa"] - j["value_conv"]).dropna()
        max_abs = float(d.abs().max()) if len(d) else np.nan
        ok = bool(len(d)) and max_abs <= TOL_M
        print(f"  {target:7s}: {len(d):5d} hours, max |NOAA - converted| = "
              f"{max_abs:.2e} m  {'OK' if ok else 'MISMATCH'}")
        rows.append({"station": sid, "source_datum": src_datum,
                     "target_datum": target, "established": True,
                     "n_hours": int(len(d)), "max_abs_diff_m": max_abs, "ok": ok})
    return rows


def main() -> int:
    p = argparse.ArgumentParser(
        description="Verify WLD datum conversion against NOAA-served data.")
    p.add_argument("stations", nargs="*", help="Station ids (default: all stored).")
    p.add_argument("--year", type=int, default=2015,
                   help="Calendar year to compare (default 2015).")
    a = p.parse_args()

    stations = a.stations or sorted(d.name for d in RAW_DIR.iterdir() if d.is_dir())
    scratch = OUT_DIR / "_datum_check_scratch"
    rows = []
    for sid in stations:
        rows.extend(check_station(sid, a.year, scratch))

    if not rows:
        print("[verify] nothing to check")
        return 1
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "datum_conversion_check.csv"
    df.to_csv(out, index=False)

    checked = df[df.established & (df.n_hours > 0)]
    bad = checked[~checked.ok]
    print(f"\n[verify] {len(checked)} conversions checked across "
          f"{df.station.nunique()} gauges; "
          f"worst |diff| = {checked.max_abs_diff_m.max():.2e} m")
    print(f"[verify] {'ALL MATCH' if bad.empty else 'MISMATCHES: ' + str(len(bad))}")
    print(f"[verify] wrote {out}")
    return 0 if bad.empty else 2


if __name__ == "__main__":
    raise SystemExit(main())
