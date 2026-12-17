"""Run the NOAA workflow or extract peaks from prepared time series."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

# Remove download to reuse local observations. Use ["pot"] for INPUT_CSV.
STAGES = ["download", "detrend", "ntr", "pot"]

INPUT_CSV    = DATA / "inputs" / "processed" / "ntr_8518750.csv"
DATETIME_COL = "Date Time"
VALUE_COL    = "NTR"
UNITS        = "m"
VDATUM       = ""

# Peak extraction settings
INTEREVENT_HOURS       = 48.0          # min separation between independent events (declustering window, h)
METHOD                 = "hydrograph"  # declustering rule: "hydrograph" (group + event max) or "peak_gap"
TARGET_EVENTS_PER_YEAR = 10.0          # average peaks/yr to retain - MUST match PST's EVENTS_PER_YEAR
TOLERANCE              = 0.25          # convergence band: accept a rate in [target, target + tolerance]
START_PERCENTILE       = 75.0          # series percentile where the threshold scan ends
STEP_SIZE              = 0.01          # percentile increment per scan step (smaller = finer + slower)

STATION_IDS = [
    "8518750",  # The Battery, NY
    "8651370",  # Duck, NC
    "8735180",  # Dauphin Island, AL
    "8771450",  # Galveston, TX
    "8774770",  # Rockport, TX
    "9755371",  # San Juan, PR
    "8761724",  # Grand Isle, LA
    "8724580",  # Key West, FL
    "8726520",  # St. Petersburg, FL
]
START_YEAR     = 1900
END_YEAR       = 2026
# Requested vertical datum (MSL, NAVD88, MLLW, ...). Falls back to MSL per
# gauge where the requested datum is not established (console warning + the
# actual datum recorded in Parquet metadata).
DATUM          = "MSL"
TIME_ZONE      = "GMT"          # "GMT" or "LST/LDT"
DOWNLOAD_UNITS = "metric"       # NOAA API units: "metric" or "english"
TIDE_INTERVAL  = "h"            # hourly tide predictions (match the WL grid)

# Key local epochs by station so reordering the list preserves the reference.
LOCAL_EPOCHS = {"8774770": (2002, 2006), "8761724": (2012.42, 2016)}
NTDE_START = [LOCAL_EPOCHS.get(s, (1983, 2001))[0] for s in STATION_IDS]
NTDE_END = [LOCAL_EPOCHS.get(s, (1983, 2001))[1] for s in STATION_IDS]

# Sea-level slope override (value-units/yr, e.g. +0.0048 m/yr). By default, the
# detrend stage FITS the slope from each record via the water_level_detrending
# module (CO-OPS 053 monthly GLS); set this to impose a known slope instead.
# Same scalar-or-per-station rule as NTDE:
#   None                       → fit the slope from data for every station.
#   0.0048                     → impose this slope for every station.
#   [None, None, 0.0048, ...]  → per-station list parallel to STATION_IDS;
#                                use None to fit that station, a number to
#                                override it. Length MUST equal len(STATION_IDS).
DETREND_SLOPE = None

# ── Data layout ─────────────────────────────────────────────────────────────
# Raw gauge data (hourly water level + tide predictions) lives in the WLD
# module's managed store - the download stage writes there and the detrend
# stage reads there (POT points to WLD, never the reverse).
RAW_STORE = ROOT.parent / "water_level_detrending" / "data" / "inputs" / "raw"

# Station chain: data files go per station to data/outputs/<station>/ and all
# plots to the shared data/outputs/plots/ (derived in main). The two below are
# used only by the PRIMARY POT-only (path) mode.
OUTPUT_DIR    = DATA / "outputs"
PLOTS_DIR     = DATA / "outputs" / "plots"

# ===========================================================================
# END USER OPTIONS  - nothing below should need editing for routine use
# ===========================================================================


# ── Launcher plumbing (CyHAN v2.2 §A.5 path anchoring; no user options) ─────
import os
import sys

# Guarantee headless rendering (no display needed) unless the operator overrides.
os.environ.setdefault("MPLBACKEND", "Agg")

_BACKEND_PY = ROOT / "backend" / "python"
_COMMON_PY  = ROOT.parents[1] / "common" / "python"   # shared CyHAN common library (§5.2)
_WLD_PY     = ROOT.parent / "water_level_detrending" / "backend" / "python"  # detrend engines
for _p in (_BACKEND_PY, _COMMON_PY, _WLD_PY):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _ensure_cpp_extension() -> None:
    """Build the _pot C++ kernel once if it isn't already compiled.

    Must run before the package is imported (its solver probes for _pot at
    import time). A failed build is non-fatal - the pure-Python fallback runs.
    """
    pkg = _BACKEND_PY / "peaks_over_threshold"
    from importlib.machinery import EXTENSION_SUFFIXES
    binary = pkg / ("_pot" + EXTENSION_SUFFIXES[0])
    sources = ROOT / "backend" / "engines" / "cpp"
    if binary.is_file() and all(
        not src.exists() or src.stat().st_mtime_ns <= binary.stat().st_mtime_ns
        for src in (sources / "POTThresholdSearch.hpp", sources / "pot_bindings.cpp")
    ):
        return
    build = ROOT / "backend" / "engines" / "cpp" / "build.py"
    if not build.is_file():
        return
    print("[run] C++ kernel _pot not built - compiling once "
          "(falls back to pure Python if this fails) ...")
    import subprocess
    try:
        subprocess.run([sys.executable, str(build)], check=True)
    except Exception as exc:                                   # noqa: BLE001
        print(f"[run] _pot build failed: {exc}. Using pure-Python fallback.")


CONFIG = {
    # stage selection
    "stages": STAGES,

    # POT stage
    "input_csv":              INPUT_CSV,
    "output_dir":             OUTPUT_DIR,
    "plots_dir":              PLOTS_DIR,
    "datetime_col":           DATETIME_COL,
    "value_col":              VALUE_COL,
    "units":                  UNITS,
    "vdatum":                 VDATUM,
    "interevent_hours":       INTEREVENT_HOURS,
    "method":                 METHOD,
    "target_events_per_year": TARGET_EVENTS_PER_YEAR,
    "tolerance":              TOLERANCE,
    "start_percentile":       START_PERCENTILE,
    "step_size":              STEP_SIZE,

    # preprocessing stages (download / detrend / ntr) - per-station dirs are
    # derived in main from data_dir; the chain runs once per station id. Raw
    # gauge files live in the WLD module's store.
    "station_ids":    STATION_IDS,
    "data_dir":       DATA,
    "raw_store":      RAW_STORE,
    "start_year":     START_YEAR,
    "end_year":       END_YEAR,
    "datum":          DATUM,
    "time_zone":      TIME_ZONE,
    "download_units": DOWNLOAD_UNITS,
    "tide_interval":  TIDE_INTERVAL,
    "ntde_start":     NTDE_START,
    "ntde_end":       NTDE_END,
    "detrend_slope":  DETREND_SLOPE,
}


def _apply_cli(config: dict) -> dict:
    """Apply CLI overrides for headless/batch runs (no file edits needed).

    Positional arguments are one or more input time-series CSV paths; when
    given, POT runs POT-only on each (batch), overriding STAGES/STATION_IDS.
    """
    import argparse
    p = argparse.ArgumentParser(
        description="Run POT headless. With no arguments it uses the USER "
                    "OPTIONS above; pass input CSV paths to batch POT-only.")
    p.add_argument("inputs", nargs="*", type=Path,
                   help="One or more time-series CSV paths (absolute or "
                        "relative). Each is processed POT-only (batch).")
    args = p.parse_args()
    if args.inputs:
        config = dict(config)
        config["stages"]      = ["pot"]
        config["input_csvs"]  = [Path(x).expanduser().resolve() for x in args.inputs]
    return config


def main():
    _ensure_cpp_extension()   # build _pot on first run if needed
    # The orchestrator entry (api_peaks_over_threshold) lives in backend/python,
    # added to sys.path above at runtime. Resolve it dynamically so there is no
    # static import for the IDE to flag as unresolved.
    from importlib import import_module
    import_module("api_peaks_over_threshold").run(_apply_cli(CONFIG))

if __name__ == "__main__":
    main()
