"""export_csv - convert chain Parquet series to legacy CSV for external tools.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Headless by design - writes files, prints what it wrote.

The water-level chain stores series as Parquet with embedded metadata; tools
without a Parquet loader (external viewers, spreadsheet workflows) can't open
them. This exports any such file to a CSV twin in the original column layout,
plus a ``.meta.json`` sidecar carrying the embedded metadata, so nothing is
lost in translation. The Parquet file remains the canonical artifact; the CSV
is a derived export.

Consumes: any Parquet written by the WLD/POT chain (raw, dwl, trend, ntr,
monthly means).
Writes  : ``<same name>.csv`` (+ ``.meta.json``) next to each input, or under
--out-dir when given.

Run
---
    python scripts/export_csv.py PATH1.parquet [PATH2.parquet ...]
    python scripts/export_csv.py --station 8518750          # whole raw-store folder
    python scripts/export_csv.py PATH.parquet --out-dir X   # write elsewhere
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "backend" / "python",
           _ROOT.parents[1] / "common" / "python"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from water_level_detrending.io import read_parquet_meta

RAW_DIR = _ROOT / "data" / "inputs" / "raw"


def export_one(src: Path, out_dir: Path = None) -> Path:
    """Write the CSV twin (and metadata sidecar) of one Parquet series."""
    src = Path(src)
    df = pd.read_parquet(src)
    # Original layout: timestamps back to NOAA's minute-resolution text form.
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.strftime("%Y-%m-%d %H:%M")
    out = (Path(out_dir) if out_dir else src.parent) / (src.stem + ".csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, na_rep="NaN")

    meta = read_parquet_meta(src)
    if meta:
        out.with_suffix(".meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[export] {src.name} -> {out}"
          + (" (+ .meta.json)" if meta else ""))
    return out


def main() -> int:
    p = argparse.ArgumentParser(
        description="Export chain Parquet series to legacy CSV (+ metadata "
                    "sidecar) for tools without a Parquet loader.")
    p.add_argument("inputs", nargs="*", type=Path,
                   help="Parquet file paths to export.")
    p.add_argument("--station", action="append", default=[],
                   help="Export every Parquet in this station's raw-store "
                        "folder (repeatable).")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Destination directory (default: next to each input).")
    a = p.parse_args()

    targets = list(a.inputs)
    for sid in a.station:
        folder = RAW_DIR / sid
        found = sorted(folder.glob("*.parquet"))
        if not found:
            print(f"[export] no Parquet files under {folder}")
        targets.extend(found)
    if not targets:
        p.error("give Parquet paths and/or --station ids")

    for t in targets:
        if not Path(t).is_file():
            print(f"[export] missing, skipped: {t}")
            continue
        export_one(t, a.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
