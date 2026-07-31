"""run_wind_speed_metamodel - WSM launcher (CyHAN v2.2 5.3).

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

User-facing entry for the Wind Speed Metamodel (WSM) module. The operator edits
the USER OPTIONS block below and runs the script. No orchestration logic lives
here; the launcher hands the option block to ``api_wind_speed_metamodel.run``.

================================================================================
WHAT WSM PRODUCES
================================================================================
WSM fits a Gaussian-process surrogate that predicts the maximum sustained wind
of a tropical cyclone from five track predictors, then applies it to a table of
those inputs:

  inputs  : lat, lon, pmin_hpa, trans_kmh, heading_deg
  output  : vmax_kmh   (maximum sustained wind, km/h)

Two artefacts are written to data/outputs/:
  * wsm_predictions_<basin>.csv   the deployment CSV echoed back with a vmax_kmh column
  * wsm_vmax_<basin>_metrics.json the training skill (leave-one-out R2 / RMSE) and settings

================================================================================
METHOD & FORMULATION
================================================================================
  1. Training record. The model is trained on the PRE-AUGMENTED HURDAT record:
     the raw NHC HURDAT2 best track parsed into tidy 6-hourly fixes with the two
     derived motion columns (trans_kmh [km/h], heading_deg [deg]), and units
     converted (knots -> km/h). No EBTRK backfill and no GP imputation are applied,
     so the model learns only from OBSERVED winds, pressures, and motion. Rows
     missing any of the five predictors or vmax are dropped.
  2. Features. Heading wraps at +/-180 deg, so it enters the GP as [sin, cos]
     rather than a raw angle; the model features are
     [lat, lon, pmin_hpa [hPa], trans_kmh [km/h], sin Hd, cos Hd].
  3. Surrogate. A universal-kriging GP (anisotropic power-exponential kernel,
     nugget, hyperparameters by maximum likelihood) with a wind-pressure physical
     mean, re-used from the sibling augmented_hurricane_database GP metamodel.
  4. Skill. Reported as the deployed predictor's own leave-one-out R2 / RMSE.
  5. Deployment. Read a CSV of the five inputs, predict vmax_kmh (clamped to a
     physical range, rounded to whole km/h), and write the augmented CSV.

Run
---
  1. pip install -r requirements.txt
  2. Edit the USER OPTIONS block below, then:  python run_wind_speed_metamodel.py
     ...or from the repository root:
         python modules/wind_speed_metamodel/run_wind_speed_metamodel.py

  CLI overrides (no file edits needed):
         python run_wind_speed_metamodel.py --mode train
         python run_wind_speed_metamodel.py --input-csv my_inputs.csv
     ``--help`` lists options.

Outputs (data/outputs/):
  wsm_predictions_<basin>.csv     inputs + predicted vmax_kmh
  wsm_vmax_<basin>_metrics.json   training skill and settings
"""

from pathlib import Path

# Module root - every path in the options below is relative to this file.
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


# ===========================================================================
# USER OPTIONS  - edit anything in this block, then run the script
# ===========================================================================

# ── Run mode ─────────────────────────────────────────────────────────────────
#   "train"   - fit (or refresh) the metamodel; write the metrics JSON only
#   "predict" - load the cached model and score INPUT_CSV
#   "both"    - ensure a trained model, then score INPUT_CSV (default)
MODE = "both"

# ── Training source ──────────────────────────────────────────────────────────
# Ocean basin whose pre-augmented HURDAT record trains the model.
BASIN = "atlantic"
# Explicit raw HURDAT2 text file (absolute, or relative to data/inputs/). None
# resolves the newest hurdat2-*.txt under data/inputs/, then the sibling
# augmented_hurricane_database module's data/inputs/.
HURDAT_FILE = None       # e.g. "hurdat2-1851-2025-02272026.txt"

# ── Deployment I/O ───────────────────────────────────────────────────────────
# CSV of inputs [lat, lon, pmin_hpa, trans_kmh, heading_deg]. The predictions add
# a vmax_kmh column. Absolute, or relative to data/inputs/. Required for MODE
# "predict"/"both". A ready-to-run sample ships at data/inputs/sample_inputs.csv.
INPUT_CSV  = "sample_inputs.csv"
# Output CSV path (absolute, or relative to data/outputs/); None -> auto-name
# wsm_predictions_<basin>.csv.
OUTPUT_CSV = None

# ── GP metamodel ─────────────────────────────────────────────────────────────
# Solver: True = nearest-neighbor GP (NNGP, predicts from all training fixes,
# recommended); False = exact full GP over a response-stratified support set.
VECCHIA       = True
# Kriging trend: True = wind-pressure physical mean; False = constant mean.
PHYSICAL_MEAN = True
# Support-set / calibration budget (see the AHD GP metamodel validation notes).
MAX_SUPPORT   = 8000
N_NEIGHBORS   = 30
N_CAL         = 4000
N_LHS         = 250
SEED          = 0

# ── Model cache ──────────────────────────────────────────────────────────────
# Trained models are cached under MODEL_DIR keyed by a signature of the settings
# and training data. RETRAIN = True refits regardless and overwrites.
MODEL_DIR = DATA / "models"
RETRAIN   = False

# ── Output ───────────────────────────────────────────────────────────────────
OUTPUT_DIR = DATA / "outputs"

# ===========================================================================
# END USER OPTIONS  - nothing below should need editing for routine use
# ===========================================================================


import sys

_BACKEND_PY = ROOT / "backend" / "python"
_COMMON_PY  = ROOT.parents[1] / "common" / "python"   # shared CyHAN common library
for _p in (_BACKEND_PY, _COMMON_PY):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _ensure_cpp_extension() -> None:
    """Build the _gpm C++ kernel once if absent. A failed build is non-fatal -
    the GP metamodel falls back to the pure-NumPy correlation kernel."""
    pkg = _BACKEND_PY / "wind_speed_metamodel"
    if any(pkg.glob("_gpm*.pyd")) or any(pkg.glob("_gpm*.so")) \
            or any(pkg.glob("_gpm*.dylib")):
        return
    build = ROOT / "backend" / "engines" / "cpp" / "build.py"
    if not build.is_file():
        return
    print("[run] C++ kernel _gpm not built - compiling once "
          "(falls back to pure NumPy if this fails) ...")
    import subprocess
    try:
        subprocess.run([sys.executable, str(build)], check=True)
    except Exception as exc:                                   # noqa: BLE001
        print(f"[run] _gpm build failed: {exc}. Using pure-NumPy fallback.")


CONFIG = {
    "mode":          MODE,
    "basin":         BASIN,
    "hurdat_file":   HURDAT_FILE,
    "input_csv":     INPUT_CSV,
    "output_csv":    OUTPUT_CSV,
    "input_dir":     DATA / "inputs",
    "output_dir":    OUTPUT_DIR,
    "vecchia":       VECCHIA,
    "physical_mean": PHYSICAL_MEAN,
    "max_support":   MAX_SUPPORT,
    "n_neighbors":   N_NEIGHBORS,
    "n_cal":         N_CAL,
    "n_lhs":         N_LHS,
    "seed":          SEED,
    "model_dir":     MODEL_DIR,
    "retrain":       RETRAIN,
}


def _apply_cli(config: dict) -> dict:
    """Apply CLI overrides for headless runs (no file edits needed)."""
    import argparse
    p = argparse.ArgumentParser(
        description="Train a GP metamodel of maximum sustained wind and score a "
                    "CSV of inputs. With no arguments it uses the USER OPTIONS above.")
    p.add_argument("--mode", choices=["train", "predict", "both"],
                   help="Override MODE.")
    p.add_argument("--basin", choices=["atlantic", "pacific"],
                   help="Override BASIN (training source).")
    p.add_argument("--hurdat-file", help="Explicit raw HURDAT2 text file.")
    p.add_argument("--input-csv", help="Deployment CSV of the five inputs.")
    p.add_argument("--output-csv", help="Prediction output CSV path.")
    p.add_argument("--retrain", action="store_true", help="Refit and overwrite the cache.")
    args = p.parse_args()
    config = dict(config)
    for key in ("mode", "basin", "hurdat_file", "input_csv", "output_csv"):
        val = getattr(args, key.replace("-", "_"))
        if val is not None:
            config[key] = val
    if args.retrain:
        config["retrain"] = True
    return config


def main():
    cfg = _apply_cli(CONFIG)
    _ensure_cpp_extension()   # build _gpm on first run if needed
    from importlib import import_module
    result = import_module("api_wind_speed_metamodel").run(cfg)
    print("\n[wsm] done:")
    print(f"      basin={result.basin}  mode={result.mode}  "
          f"train={result.n_train:,} fixes  "
          f"LOOCV R2={result.loocv_r2:.3f} RMSE={result.loocv_rmse:.2f} km/h")
    if result.predictions_path:
        print(f"      predicted {result.n_predicted:,}/{result.n_input:,} rows "
              f"-> {result.predictions_path}")


if __name__ == "__main__":
    main()
