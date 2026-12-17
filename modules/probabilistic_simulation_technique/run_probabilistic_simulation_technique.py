"""run_probabilistic_simulation_technique - PST launcher (CyHAN v2.2 §5.3).

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

User-facing entry for the Probabilistic Simulation Technique (PST). The
operator edits the USER OPTIONS block (at the top of this file) and runs the
script; no orchestration logic lives here - the launcher hands the option block
to ``api_probabilistic_simulation_technique.run`` per §5.3, which resolves the
input(s) and runs PST on each.

================================================================================
WHAT PST PRODUCES
================================================================================
PST turns a Peaks-Over-Threshold (POT) sample of a coastal response (e.g. still
water level, detrended water level, or non-tidal residual) into a HAZARD CURVE:
the response magnitude as a function of its annual exceedance rate (AER, in
yr^-1) - together with a confidence interval (CI) whose scope is set by
BOOTSTRAP_SCOPE (see step 5 for exactly what it does and does not cover). The upper tail is modeled with a fitted
Generalized Pareto Distribution (GPD); the frequent (bulk) range is carried
empirically; the two are spliced into one continuous curve.

================================================================================
METHOD & FORMULATION  (symbols:  μ=GPD location,  ξ=shape,  σ=scale)
================================================================================
The input is a column of POT peaks - the magnitudes that exceeded the POT
extraction threshold u - produced by the peaks_over_threshold module. (The
"dwl" target is the detrended water level; the detrending itself lives in the
water_level_detrending module, NOAA CO-OPS 053, which the POT chain points to.)

(1) Population rate λ_u.
    With n_pot peaks observed over a record of `record_length` years,
        λ_u = n_pot / record_length        [events / year].
    `record_length` is the EFFECTIVE RECORD LENGTH: the time step times the
    count of valid samples in the source series, in years (see the
    Population-statistics options below).

(2) Empirical AER (Weibull plotting positions).
    Sort the peaks descending (rank i = 1 is the largest). Each peak is assigned
    an unconditional annual exceedance rate
        AER_i = ( i / (n_pot + 1) ) · λ_u .

(3) GPD location μ - Quantile Delta Optimization (QDO).
    PST re-optimizes the threshold the GPD is fitted ABOVE (the location μ),
    independently of the POT extraction threshold u. Candidate μ values are
    scanned across a band defined by EMPIRICAL PERCENTILES of the POT values
    (BAND_FLOOR_PCT … BAND_CEILING_PCT - data quantiles, robust to outliers).
    For each candidate μ:
      • Fit a GPD to the exceedances X > μ with the location fixed at μ; clip ξ
        to its admissible band and, if a bound applies, refit σ at that ξ.
      • Form the conditional rate above μ,  λ_μ = n_exc / record_length, where
        n_exc is the number of peaks above μ.
      • Predict each exceedance's magnitude at its empirical AER via the GPD
        inverse CDF using λ_μ (the SAME convention the hazard curve uses):
            x_pred(AER) = μ + (σ/ξ) · [ (AER / λ_μ)^(−ξ) − 1 ]   (ξ ≠ 0).
      • Score the fit by a frequency-weighted mean-square error,
            WMSE(μ) = Σ w_i (x_i − x_pred_i)² / Σ w_i ,  w_i = 1 / AER_i ,
        weighting rarer (tail) events more.
    μ is then chosen by GPD_SELECTION:
      "wmse" (DEFAULT) - the WMSE-TOLERANCE SET is every in-band candidate with
        ≥ MIN_EXCEEDANCES exceedances whose WMSE is within WMSE_TOLERANCE of the
        climb from the best fit (floor) up to a robust ceiling: the highest in-band
        WMSE that is not a Tukey outlier (≤ Q3 + 1.5·IQR). So
        ceiling = best + WMSE_TOLERANCE·(robust_max − best). The pool is the full
        in-band set, so a genuinely bounded short tail (ξ at the clip, e.g.
        hurricane-dominated) stays in the set; GPD_TIEBREAK picks μ within it.
        CAVEAT: WMSE can still shrink into an over-thinned sparse tail, so when the
        pick is ξ-pinned at the clip the run prints a WARNING pointing to
        "stability". Always check the QDO diagnostics plot.
      "stability" (opt-in) - ξ should PLATEAU above the true threshold (GPD
        threshold-stability). ELIGIBLE candidates are in-band, ≥ MIN_EXCEEDANCES,
        and have ξ NOT pinned at the lower clip (the sparse-tail over-fit
        signature). The STABILITY PLATEAU = eligible candidates within
        STABILITY_TOL of the minimum ROBUST ξ-dispersion. That dispersion is
        the SCALED MAD of ξ over the ±STABILITY_WINDOW neighboring candidates:
        MAD is the median absolute deviation, median(|ξ - median(ξ)|), and
        "scaled" multiplies it by 1.4826 so it reads on the same scale as a
        standard deviation for normal data while a single anomalous fit cannot
        inflate it (as it would the std). Near-zero marks the flat-ξ shelf;
        GPD_TIEBREAK picks μ within it. Avoids the sparse-tail trap with no
        per-station tuning.

(4) Tail / bulk split at μ.
    Peaks above μ feed the GPD tail; peaks at or below μ are kept as empirical
    points (their Weibull AERs and magnitudes). The exceedance rate at μ is
    λ_μ = n_exc / record_length.

(5) Confidence interval.
    The full bootstrap repeats the observed-record analysis. Each replicate
    draws calendar years with replacement, keeps gaps as gaps, recomputes
    exposure and peak rates, re-selects the QDO threshold, refits the GPD,
    and splices it with that replicate's empirical bulk. The 10th and 90th
    percentiles give the 80 percent CI. Failed fits are kept as unknowns and
    each limit is bounded over their possible values. At 10 percent failed,
    the 80 percent CI is refused. The fixed-threshold bootstrap is retained
    for earlier BHF specifications.

(6) Hazard-curve development.
    The GPD tail (AER < λ_μ) is spliced onto the empirical bulk (AER ≥ λ_μ) to
    form one continuous curve, then interpolated in log-AER onto a fixed
    22-point reporting grid spanning annual exceedance rates 10 … 1e-6 yr^-1.

PST uses the effective record length supplied by the operator or carried in
the POT footer. If neither is available, PST measures the length from the
configured continuous series.

Input selection (INPUT_MODE)
----------------------------
  "path"    - Read the specified POT Parquet or CSV file.
  "station" - Read the selected stations and targets from the POT output
              directory. Each requested DWL datum has its own curve.
              NTR is independent of the vertical datum.

Run (headless / CLI)
--------------------
Headless by design - figures are written to disk (no window opens), so this
runs unchanged over SSH, in a container, or under cron.

  1. Install dependencies once:
         pip install -r requirements.txt
  2. Edit the USER OPTIONS block below (input mode, stations or path, params).
  3. Run from the module directory:
         python run_probabilistic_simulation_technique.py
     ...or from the repository root:
         python modules/probabilistic_simulation_technique/run_probabilistic_simulation_technique.py

  CLI batch over explicit input files (no editing needed) - pass one or more
  POT Parquet or CSV paths (absolute or relative); PST runs in path mode on each:
         python run_probabilistic_simulation_technique.py PATH1.csv PATH2.csv ...
         python run_probabilistic_simulation_technique.py "C:\\data\\ntr_8518750_pot.csv"
     Positional paths override INPUT_MODE/STATION_IDS for that run; the other
     USER OPTIONS (params, output dir) still apply. ``--help`` lists options.

The C++ bootstrap kernel (``_pst``) is compiled automatically on first run; if
no compiler is available it transparently falls back to pure Python.

Outputs (data files per station in data/outputs/<station>/; path mode in
data/outputs/; all plots in the shared data/outputs/plots/):
  Tables use Parquet. WRITE_CSV adds CSV copies.
  <base>_pst.parquet                    tail bootstrap ensemble
  <base>_pst_hc_be_tbl.parquet          best estimate on the 22-AER grid
  <base>_pst_hc_cl_tbl.parquet          reported confidence limits
  <base>_pst_hc_cl_fixedmu_tbl.parquet  fixed-threshold limits
  <base>_pst_hc_be_plt.parquet          dense best-estimate curve
  <base>_pst_hc_cl_plt.parquet          dense confidence band
  <base>_pst_full.parquet    "full" scope only: one row per replicate (status,
                             mu, n_exc, xi, sigma, level at each table node)
  <base>_pst_hc.png          hazard-curve figure (empirical + GPD + band)
  <base>_qdo_threshold.png   QDO μ-selection diagnostics (WMSE, ξ, ξ-stability,
                             n_exceed)
"""

from pathlib import Path

# Module root - every path in the options below is relative to this file.
ROOT = Path(__file__).resolve().parent

# POT module outputs live alongside this module under modules/.
POT_OUTPUTS_DIR = ROOT.parent / "peaks_over_threshold" / "data" / "outputs"
POT_INPUTS_DIR  = ROOT.parent / "peaks_over_threshold" / "data" / "inputs"


# ===========================================================================
# USER OPTIONS  - edit anything in this block, then run the script
# ===========================================================================

# Input selection
# "path"    - run PST on the POT Parquet or CSV file at INPUT_CSV.
# "station" - batch over the peaks_over_threshold outputs for STATION_IDS,
#             choosing series via PST_TARGETS ("dwl", "ntr", or "both"). PST
#             runs once per (station × target).
INPUT_MODE = "station"

# Option "path": replace the placeholder with the absolute path to the POT CSV.
INPUT_CSV = Path(r"C:\path\to\your_pot_file_pot.csv")

# Option "station": one or more NOAA stations (batch processing).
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

PST_TARGETS = "both"          # "dwl", "ntr", or "both"

# Which vertical datum(s) to simulate on
# EACH DATUM IS A SEPARATE RUN AND A SEPARATE SET OF CURVES. A hazard curve is
# a statement about levels on one datum, so two datums are two different
# curves, not two labels for one.
#
#   PST_DATUMS = ["MSL"]               MSL only
#   PST_DATUMS = ["MSL", "NAVD88"]     both, one after the other
#
# Each run reads the peak file POT produced for that datum,
# <target>_<station>_<datum>_pot.csv, falling back to the canonical
# <target>_<station>_pot.csv that POT writes when it produced only one datum.
# Outputs inherit the input's name, so they carry the datum automatically.
#
# A datum whose peak file is absent is reported after the run WITH THE REASON,
# and the datums that are present still run. It is never inferred from
# whichever file happens to be newest.
PST_DATUMS = ["MSL", "NAVD88"]

# Whole-year resampling uses the continuous series that produced the peaks.
DWL_ROOT = ROOT.parent / "detrended_water_level" / "data" / "outputs"
NTR_ROOT = ROOT.parent / "non_tidal_residual" / "data" / "outputs"

# Input column
STORM_COLUMN = "value"        # POT peaks column written by the POT module

# Population statistics
# The EFFECTIVE RECORD LENGTH is the denominator of the event rate
# (λ_u = n_pot / record_length), so it sets every AER this module reports.
# It is the time step times the count of VALID (non-NaN) samples in the
# continuous series the peaks were drawn from, converted to years - gaps
# excluded, because unrecorded hours are not exposure.
#
# PST uses the explicit length first, then the peak file's exposure metadata,
# then the measured continuous series. Missing exposure stops the run.
RECORD_LENGTH_YEARS = None
USE_MEASURED_RECORD = True         # measure from the POT module's series
RECORD_DT_HOURS     = 1.0          # sampling interval of that series, hours
EVENTS_PER_YEAR     = 10.0         # compatibility setting, unused for exposure


# GPD location (mu): the search domain  [every method]
# These bound WHICH candidate locations are eligible at all, before any
# selection method looks at them, so they apply whatever GPD_SELECTION is.
# Selection band - μ is scanned/selected between these EMPIRICAL PERCENTILES of
# the POT values (data quantiles, robust to outliers). The count floor
# (MIN_EXCEEDANCES) is the real upper cap and for typical n_pot binds before the
# ceiling, which acts as an interpretable guardrail.
BAND_FLOOR_PCT   = 75.0       # do not place μ below this data percentile
BAND_CEILING_PCT = 99.0       # nor above this one (guardrail; floor usually binds)
# A candidate μ must keep at least this many exceedances to be selectable -
# prevents the QDO search from over-fitting the sparse tail.
MIN_EXCEEDANCES = 30
# Measure local shape dispersion as 1.4826 times the median absolute
# deviation of ξ within this many grid positions on each side.
STABILITY_WINDOW = 3
# Exclude candidates above floor + (1 - gate) * (robust_max - floor).
# The floor is the minimum in-band dispersion. The robust maximum excludes
# Tukey outliers. A gate of 0.10 trims the top tenth of this range.
# Zero still excludes outliers. None disables the gate.
STABILITY_GATE  = 0.10

# GPD location (mu): which selector runs
# GPD-location selection method (see step 3 of the method header):
#   "wmse"      (DEFAULT) - choose μ from the WMSE-tolerance set: in-band
#                 candidates whose WMSE is within WMSE_TOLERANCE of the in-band
#                 minimum, then GPD_TIEBREAK. Simple and the established method.
#                 Caveat: the absolute-magnitude WMSE can minimize in the
#                 over-fit sparse tail on some stations (ξ at the lower clip);
#                 when that happens the run prints a WARNING suggesting
#                 "stability". Inspect the QDO diagnostics plot.
#   "stability" (opt-in)  - choose μ on the flat-ξ threshold-stability plateau
#                 (robust ξ-dispersion), lower-clip guarded. Avoids the sparse-
#                 tail trap with no per-station tuning; use it when "wmse" warns.
#   "mrl"       (opt-in)  - automated mean-residual-life (Langousis et al. 2016,
#                 WRR, eqs 4-6): the lowest in-band threshold at which the mean-
#                 excess curve becomes linear (non-parametric; fits a line to
#                 e(u), not the GPD). Tends to pick a lower μ / more data.
#   "gof"       (opt-in)  - Choulakian-Stephens "failure-to-reject" (Langousis
#                 §2.3): the lowest in-band threshold at which the GPD fit is NOT
#                 rejected by the Anderson-Darling (A²) / Cramér-von Mises (W²)
#                 EDF test at GOF_SIGNIFICANCE.
GPD_SELECTION    = "wmse"

# WMSE selection
# Accept scores up to best + tolerance * (robust_max - best). The robust
# maximum excludes scores above Q3 + 1.5 * IQR. GPD_TIEBREAK selects one
# threshold from the accepted set.
WMSE_TOLERANCE = 0.10
# For AER < 1, use 1/AER or log(1/AER). The logarithm reduces the
# influence of the rarest events. Other selectors plot WMSE for reference.
WMSE_WEIGHT   = ("inv_aer")

# ---- "stability" only -----------------------------------------------
# Width of the flat-ξ PLATEAU: eligible candidates whose robust ξ-dispersion
# is within this of the flattest one form the set GPD_TIEBREAK then chooses
# from. Measured in ξ units, which are dimensionless, so one value means the
# same thing at every station. It does NOT feed the "stability" tie-break;
# that takes the plain minimum dispersion within whatever set was built.
STABILITY_TOL    = 0.02

# ---- "gof" only -----------------------------------------------------
# GoF-method knobs (only used when GPD_SELECTION == "gof"):
#   GOF_STATISTIC    - "ad" (Anderson-Darling, tail-weighted; default) or "cvm"
#                      (Cramér-von Mises).
#   GOF_SIGNIFICANCE - significance level α of the failure-to-reject test.
GOF_STATISTIC    = "ad"
GOF_SIGNIFICANCE = 0.05

# ---- "wmse" and "stability" (both build a SET, so both need an arbiter) --
# Arbiter WITHIN the chosen candidate set (WMSE-tolerance set or plateau):
#   "stability" → most stable point (min robust ξ-dispersion; ties → lowest μ)
#   "lowest_mu" → lowest μ in the set (most data)
GPD_TIEBREAK     = "stability"

# GPD fit: the estimator and its admissible shape band
# The threshold search and bootstrap use the same estimator. If a shape
# bound applies, the scale is recomputed at the constrained shape.
#   "mom"  (DEFAULT) - method of moments, ξ = ½(1 − m²/v), σ = m(1 − ξ).
#                     Closed form; needs a finite VARIANCE (ξ < ½).
#   "lmom"           - L-moments (PWM), two-parameter with the lower bound held
#                     at μ, ξ = 2 − 1/τ, σ = ℓ₁(1 − ξ) for τ = ℓ₂/ℓ₁. Closed form,
#                     so it cannot fail to converge; needs only a finite MEAN
#                     (ξ < 1). Lower sampling variance than the MLE at the
#                     sample sizes a high threshold leaves. Supplies no likelihood.
#   "mle"            - maximum likelihood, by the Grimshaw-style profile. The
#                     only one that yields a LIKELIHOOD, so anything needing a
#                     likelihood ratio, information criterion, or profile
#                     interval has to stay here.
GPD_FIT_METHOD   = "mom"

# Optional shape bounds apply to the threshold search and all fits.
# The MLE regularity limit is -1/2 (Smith, 1985). The third moment diverges
# at 1/3. Clipping can narrow the interval. None disables that bound.
SHAPE_CLIP_LOW  = None
SHAPE_CLIP_HIGH = None

# Bootstrap settings
# Number of bootstrap realizations (independent GPD fits). More → smoother, more
# stable 10th/90th-percentile bounds; cost scales ~linearly. ~1000 is a good
# working default; raise (e.g. 5000-10000) for final deliverables.
NUM_SIMULATIONS = 1000

# RNG seed - fixes the whole ensemble so a run is reproducible. Set to None for
# a fresh (non-reproducible) draw each time.
RANDOM_SEED     = 628

# Smoothing-kernel family for the additive perturbation:
#   "gaussian" → truncated normal on BOOTSTRAP_TRUNCATION
#   "uniform"  → uniform on BOOTSTRAP_TRUNCATION
#   None       → SMOOTHING OFF: a plain bootstrap, resampling with replacement
#                and using the values as observed. BOOTSTRAP_TRUNCATION is then
#                unused. Smoothing exists to stop a tied or quantized record
#                from producing duplicate-laden resamples; turning it off is
#                how to measure how much of the band width it accounts for.
BOOTSTRAP_DISTRIBUTION = "gaussian"

# Kernel support (lo, hi), in units of the LOCAL ORDER-STATISTIC SPACING. (-1, 1)
# bounds each perturbation to one neighbor gap, then the sample is sorted. Widen for
# more smoothing, narrow for less.
BOOTSTRAP_TRUNCATION   = (-1.0, 1.0)

# Step 5: Bootstrap the whole hazard-curve procedure for the CI.
BOOTSTRAP_SCOPE = "full"
# Step 5: Resample calendar years so exposure and peak rates can vary.
RESAMPLING_DESIGN = "whole_year"
# Fraction of the smallest peaks used for full-bootstrap endpoint slopes.
# Set to zero to hold each curve at its last height.
ENDPOINT_FRACTION = 0.40
# Read the CI as percentiles ("percentile"), bias-corrected percentiles
# ("bc"), or bias-corrected and accelerated percentiles ("bca").
CI_INTERVAL = "percentile"
# Step 5: Bound the CI over the possible values of failed replicates.
FULL_BOOTSTRAP_FAILURE_RULE = "bound"

# Plotting
# Y-axis label. In "path" mode Y_AXIS_LABEL is used; in "station" mode each
# series gets its own label from TARGET_YLABELS.
Y_AXIS_LABEL  = "Still Water Level (SWL, m)" # "Storm Surge Level (SSL, m)"
TARGET_YLABELS = {
    "dwl": "Detrended Water Level (m)",
    "ntr": "Non-Tidal Residual (m)",
}

# Step 6: Publish the observed-record GPD fit spliced with the empirical bulk.
BEST_ESTIMATE = "initial"

# Hazard-curve plot series - toggle each on/off.
PLOT_SERIES = {
    "empirical_below": True,   # empirical WPP below the GPD location μ
    "empirical_above": True,   # empirical WPP above μ (distinct color)
    "gpd_mean":        True,   # the published best-estimate curve
    "gpd_cl":          True,   # 10-90% CI (whole curve under "full", above μ under "tail")
    "gpd_threshold":   True,   # GPD location μ cross (horizontal + vertical line)
    # Set either or both to False to hide the corresponding curves.
    "gpd_boot_mean":   True,   # dotted bootstrap mean
    "gpd_median":      True,   # dashed bootstrap median
}

# Render the QDO GPD-location (μ) selection diagnostics plot for visual QA.
PLOT_THRESHOLD_DIAGNOSTICS = True

# Output
# Data files: station mode writes per station to OUTPUT_DIR/<station>/; path
# mode writes to OUTPUT_DIR directly. Plots always go to the shared PLOTS_DIR.
OUTPUT_DIR = ROOT / "data" / "outputs"
PLOTS_DIR  = ROOT / "data" / "outputs" / "plots"
# Write a CSV copy of every table beside the Parquet. Parquet is the
# exchange format and carries units, datum and settings inside the
# file; the CSV carries none of that and nothing in the suite reads
# it, so leave this False unless a reader outside the pipeline needs
# one.
WRITE_CSV  = False


# ===========================================================================
# END USER OPTIONS  - nothing below should need editing for routine use
# ===========================================================================


# Launcher plumbing (CyHAN v2.2 §A.5 path anchoring; no user options)
import os
import sys

# Guarantee headless rendering (no display needed) unless the operator overrides.
os.environ.setdefault("MPLBACKEND", "Agg")

_BACKEND_PY = ROOT / "backend" / "python"
_COMMON_PY  = ROOT.parents[1] / "common" / "python"   # shared CyHAN common library (§5.2)
for _p in (_BACKEND_PY, _COMMON_PY):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _ensure_cpp_extension() -> None:
    """Build the _pst C++ kernel once if it isn't already compiled.

    Must run before the package is imported (its solver probes for _pst at
    import time). A failed build is non-fatal - the pure-Python fallback runs.
    """
    pkg = _BACKEND_PY / "probabilistic_simulation_technique"
    # An extension built for another Python version cannot satisfy this import.
    import importlib.machinery
    suffixes = importlib.machinery.EXTENSION_SUFFIXES
    accept = {"_pst" + s for s in suffixes}
    sources = ROOT / "backend" / "engines"
    updated = max((s.stat().st_mtime_ns for s in
                   [*sources.glob("PST*.hpp"), *sources.glob("pst_bindings.cpp")]), default=0)
    if any(p.name in accept and p.stat().st_mtime_ns >= updated for p in pkg.glob("_pst*")):
        return
    build = ROOT / "backend" / "engines" / "build.py"
    if not build.is_file():
        return
    print("[run] C++ kernel _pst not built - compiling once "
          "(falls back to pure Python if this fails) ...")
    import subprocess
    try:
        subprocess.run([sys.executable, str(build)], check=True)
    except Exception as exc:                                   # noqa: BLE001
        print(f"[run] _pst build failed: {exc}. Using pure-Python fallback.")


CONFIG = {
    # input selection
    "input_mode":      INPUT_MODE,
    "input_csv":       INPUT_CSV,
    "pot_outputs_dir": POT_OUTPUTS_DIR,
    "station_ids":     STATION_IDS,
    "targets":         PST_TARGETS,
    "pst_datums":     PST_DATUMS,
    "dwl_root":       DWL_ROOT,
    "ntr_root":       NTR_ROOT,

    # PST parameters
    "storm_column":        STORM_COLUMN,
    "record_length_years": RECORD_LENGTH_YEARS,
    "events_per_year":     EVENTS_PER_YEAR,
    "use_measured_record": USE_MEASURED_RECORD,
    "record_dt_hours":     RECORD_DT_HOURS,
    "pot_inputs_dir":      POT_INPUTS_DIR,
    "threshold_min_percentile": BAND_FLOOR_PCT,
    "threshold_max_percentile": BAND_CEILING_PCT,
    "wmse_tolerance":      WMSE_TOLERANCE,
    "wmse_weight":         WMSE_WEIGHT,
    "min_exceedances":     MIN_EXCEEDANCES,
    "gpd_selection":       GPD_SELECTION,
    "gpd_fit_method":      GPD_FIT_METHOD,
    "best_estimate":       BEST_ESTIMATE,
    "gof_statistic":       GOF_STATISTIC,
    "gof_significance":    GOF_SIGNIFICANCE,
    "gpd_tiebreak":        GPD_TIEBREAK,
    "shape_clip_low":      SHAPE_CLIP_LOW,
    "shape_clip_high":     SHAPE_CLIP_HIGH,
    "stability_window":    STABILITY_WINDOW,
    "stability_tol":       STABILITY_TOL,
    "stability_gate":      STABILITY_GATE,
    "num_simulations":     NUM_SIMULATIONS,
    "random_seed":         RANDOM_SEED,
    "bootstrap_scope":     BOOTSTRAP_SCOPE,
    "resampling_design":   RESAMPLING_DESIGN,
    "endpoint_fraction":   ENDPOINT_FRACTION,
    "ci_interval":         CI_INTERVAL,
    "full_bootstrap_failure_rule": FULL_BOOTSTRAP_FAILURE_RULE,
    "y_axis_label":        Y_AXIS_LABEL,
    "target_ylabels":      TARGET_YLABELS,
    "plot_series":         PLOT_SERIES,
    "plot_threshold_diagnostics": PLOT_THRESHOLD_DIAGNOSTICS,
    "output_dir":          OUTPUT_DIR,
    "write_csv":           WRITE_CSV,
    "plots_dir":           PLOTS_DIR,
    "bootstrap": {
        "distribution": BOOTSTRAP_DISTRIBUTION,
        "truncation":   BOOTSTRAP_TRUNCATION,
    },
}


def _apply_cli(config: dict) -> dict:
    """Apply CLI overrides for headless/batch runs (no file edits needed).

    Positional arguments are one or more input POT Parquet or CSV paths; when given, PST
    runs in path mode on each (batch), overriding INPUT_MODE/STATION_IDS.
    """
    import argparse
    p = argparse.ArgumentParser(
        description="Run PST headless. With no arguments it uses the USER "
                    "OPTIONS above; pass input CSV paths to batch in path mode.")
    p.add_argument("inputs", nargs="*", type=Path,
                   help="One or more POT Parquet or CSV paths (absolute or relative). "
                        "Each is processed in path mode (batch).")
    args = p.parse_args()
    if args.inputs:
        config = dict(config)
        config["input_mode"] = "path"
        config["input_csvs"] = [Path(x).expanduser().resolve() for x in args.inputs]
    return config


def main():
    _ensure_cpp_extension()   # build _pst on first run if needed
    # Orchestrator entry lives in backend/python (added to sys.path above);
    # resolve it dynamically so there is no static import for the IDE to flag.
    from importlib import import_module
    import_module("api_probabilistic_simulation_technique").run(_apply_cli(CONFIG))

if __name__ == "__main__":
    main()
