"""orchestrator - end-to-end PST workflow runner.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Composes the bootstrap kernel, GPD-threshold selector, hazard-curve assembly,
I/O, and plotting layers into a single deterministic run. CyHAN v2 §1 places
all side-effect orchestration here; engines and helper modules are pure.

Public API
----------
  PSTResult              dataclass holding the run outputs in memory
  PSTOrchestrator        accepts a PSTConfig and exposes `.run() -> PSTResult`

Algorithm
---------
Step 1 - Load the POT column, resolve the effective record length, and
         compute the population intensity (lambda).
Steps 2 to 7 run in memory in ``pipeline.compute_pst``:
Step 2 - Sort descending; build Weibull-plotting-position empirical AERs.
Step 3 - Choose the GPD location μ via QDO-WMSE.
Step 4 - Split values into the GPD tail and the empirical bulk.
Step 5 - Bootstrap the GPD-tail exceedances (C++ kernel when available).
Step 6 - Fit GPD per realization and evaluate ICDF on the plot AER grid.
Step 7 - Splice GPD tail and empirical bulk into one hazard curve;
         interpolate to the 22-AER reporting grid. Under bootstrap scope
         "full" (default) the confidence limits come from the full bootstrap
         (all peaks resampled, μ re-selected and the GPD refit per replicate).
Step 8 - Save outputs (method version and scope in the metadata) and render
         the hazard-curve plot. Every run writes both bands,
         the reported CI in ``<base>_pst_hc_cl_tbl.parquet`` and the
         fixed-threshold band in ``<base>_pst_hc_cl_fixedmu_tbl.parquet``.
"""

from dataclasses import dataclass
from pathlib     import Path
from typing      import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config                 import PSTConfig
from .io                     import (
    annual_coverage_years, effective_record_length_years, read_pot_csv,
    read_pot_years, write_pst_outputs,
)
from .pipeline               import compute_pst
from .postproc               import HazardCurvePlotter, plot_qdo_diagnostics
from .sampling.full_bootstrap import (FullBand, PERCENTILES,
                                      replicate_quantiles)
from .solver                 import CPP_KERNEL_AVAILABLE
from .version                import method_version


def _carried_record_length(pot_path):
    """The exposure stamped on a peak file by the stage that measured it.

    Returns (years, basis, filename) or None when the file carries no stamp,
    which is the case for any peak file written before the chain began
    carrying it.
    """
    try:
        from pystorm_common import read_table_meta
        meta = read_table_meta(Path(pot_path)) or {}
    except Exception:                                       # noqa: BLE001
        return None
    years = meta.get("effective_record_years")
    if years in (None, ""):
        return None
    try:
        years = float(years)
    except (TypeError, ValueError):
        return None
    if not (years > 0):
        return None
    return (years, str(meta.get("effective_record_basis", "unstated")),
            Path(pot_path).name)


#: Footer keys of the detrended water level that state the reference epoch
#: its levels are expressed at (reference_epoch, _adjustment_m, _pivot_year,
#: _slope_per_year, _applied, ...). Copied, never computed, by PST.
_EPOCH_PREFIX = "reference_epoch"


def _reference_epoch_meta(pot_path, series_path) -> tuple:
    """The reference-epoch keys of the series the peaks came from.

    Read from the peak file's footer when the peaks stage carried them,
    else from the continuous series itself (``source_series_path``, else
    ``record_csv``) when PST resolved it, provided its name is the ``source_series`` the peak file names (so a
    series on another datum is never borrowed). Returns (keys, file read) or
    ({}, None) when neither carries them.
    """
    try:
        from pystorm_common import read_table_meta
    except Exception:                                       # noqa: BLE001
        return {}, None

    def _epoch_keys(path):
        try:
            meta = read_table_meta(Path(path)) or {}
        except Exception:                                   # noqa: BLE001
            return {}, {}
        return ({k: v for k, v in meta.items() if k.startswith(_EPOCH_PREFIX)},
                meta)

    keys, pot_meta = _epoch_keys(pot_path)
    if keys:
        return keys, Path(pot_path).name
    if series_path is None or not Path(series_path).is_file():
        return {}, None
    named = pot_meta.get("source_series")
    if named and Path(str(named)).name != Path(series_path).name:
        return {}, None
    keys, _ = _epoch_keys(series_path)
    return (keys, Path(series_path).name) if keys else ({}, None)


def _full_band_meta(fb: FullBand, aer_table) -> dict:
    """Scalar metadata of the full-bootstrap CI, for every output table."""
    ok = fb.replicates.status == 0
    mu_q = replicate_quantiles(fb.replicates.mu, ok) or {}
    return {
        "full_bootstrap_mean": "pointwise mean of successful full-record draws",
        "full_bootstrap_median": "pointwise median of successful full-record draws",
        "full_bootstrap_engine":           fb.engine,
        "full_bootstrap_replicates":       int(fb.n_replicates),
        "full_bootstrap_failures":         int(fb.n_failed),
        "full_bootstrap_failure_fraction": float(fb.failure_fraction),
        "full_bootstrap_failure_limit":    float(fb.failure_limit),
        "full_bootstrap_failure_rule":     fb.failure_rule,
        "full_bootstrap_resampling_design": fb.resampling_design,
        "ci_interval":                     fb.interval,
        "full_bootstrap_failures_by_status": "; ".join(
            f"{k}: {v}" for k, v in fb.failures_by_status.items()) or "none",
        "full_bootstrap_mu_p10":           mu_q.get(10, float("nan")),
        "full_bootstrap_mu_p50":           mu_q.get(50, float("nan")),
        "full_bootstrap_mu_p90":           mu_q.get(90, float("nan")),
        "ci_crossings_table":              int(fb.n_crossings_table),
        "ci_crossing_nodes":               fb.crossing_nodes(aer_table) or "none",
        "ci_crossing_rule": ("a limit that crosses the BE is set to the BE "
                             "and flagged; the raw percentile is kept in "
                             "CL<p>_RAW"),
        "ci_monotone":                     bool(fb.monotone_table
                                                and fb.monotone_plot),
    }


#: Run-level metadata keys that describe the full-bootstrap CI, not the
#: fixed-threshold band; left out of the fixed-threshold table's footer.
_CI_ONLY_META_PREFIXES = ("full_bootstrap_", "ci_")


def _fixedmu_meta(meta: dict, base_filename: str) -> dict:
    """Footer of ``<base>_pst_hc_cl_fixedmu_tbl.parquet``.

    The run's metadata (station, record length, location, rates, the run's
    method version and scope) plus what this band is and what it is for, so
    a reader cannot take it for the reported CI. Keys that describe the
    full-bootstrap CI are dropped.
    """
    out = {k: v for k, v in meta.items()
           if not k.startswith(_CI_ONLY_META_PREFIXES)}
    out.update({
        "band":                "fixed_threshold",
        "band_role": (
            "LEGACY fixed-threshold band kept only to reproduce earlier "
            "BHF specifications. It is not part of the current PST method."),
        "band_definition": (
            "10th/90th and 16th/84th percentiles of the smoothed bootstrap "
            "of the exceedances above the one GPD location selected on the "
            "observed peaks, spliced with the empirical bulk (zero width at "
            "and below that location)"),
        "band_method_version": method_version("tail"),
        "band_equals_scope":   "tail",
        "reported_ci_file":    f"{base_filename}_pst_hc_cl_tbl.parquet",
    })
    return out


def _full_band_columns(fb: FullBand):
    """Extra CL-table and CL-plot columns: raw percentiles and crossing flags."""
    tbl, plt_ = {}, {}
    for p in PERCENTILES:
        tbl[f"CL{p}_RAW"] = fb.table_raw[p]
        plt_[f"CL{p}_RAW"] = fb.plot_raw[p]
    for p in PERCENTILES:
        tbl[f"CL{p}_AT_BE"] = fb.table_flags[p]
        plt_[f"CL{p}_AT_BE"] = fb.plot_flags[p]
    return tbl, plt_


def _full_replicates_table(fb: FullBand, aer_table) -> pd.DataFrame:
    """One row per replicate: status, mu, n_exc, xi, sigma, table-node levels."""
    r = fb.replicates
    valid = ~np.isnan(aer_table)
    df = pd.DataFrame({"status": r.status.astype(np.int64), "mu": r.mu,
                       "n_exc": r.n_exc, "xi": r.xi, "sigma": r.sigma})
    for k, a in enumerate(np.asarray(aer_table)[valid]):
        df[f"AER_{a:g}"] = r.curves[:, k]
    return df


@dataclass
class PSTResult:
    """In-memory result bundle from one PST run."""
    gpd_threshold: float
    lambda_val:    float
    lambda_mu:     float
    aer_plot:      np.ndarray
    aer_table:     np.ndarray
    hc_plot_aer:   np.ndarray
    hc_plot_be:    np.ndarray
    hc_plot_cl10:  np.ndarray
    hc_plot_cl90:  np.ndarray
    hc_table_be:   np.ndarray
    hc_table_cl10: np.ndarray
    hc_table_cl90: np.ndarray
    ensemble:      np.ndarray
    used_cpp_kernel: bool
    # Diagnostics: the two ensemble summaries alongside the published estimate,
    # and which reporting nodes were HELD rather than fitted.
    hc_plot_boot_mean:   np.ndarray = None
    hc_plot_boot_median: np.ndarray = None
    initial_shape:  float = float("nan")
    initial_scale:  float = float("nan")
    best_estimate_source: str = "initial"
    # The inner limits, what the CI covers, and the method version.
    hc_table_cl16:  np.ndarray = None
    hc_table_cl84:  np.ndarray = None
    bootstrap_scope: str = "full"
    method_version:  str = ""
    # Under bootstrap_scope "full": the band, its raw percentiles, the
    # crossing flags, the failure accounting and the replicates.
    full_band:      Optional[FullBand] = None
    # The fixed-threshold band supplies the tail CI or the full run’s weights.
    hc_table_fixedmu_cl10: np.ndarray = None
    hc_table_fixedmu_cl90: np.ndarray = None
    hc_table_fixedmu_cl16: np.ndarray = None
    hc_table_fixedmu_cl84: np.ndarray = None


class PSTOrchestrator:
    """End-to-end PST runner.

    Parameters
    ----------
    config : PSTConfig
        Validated job request (immutable).
    """

    def __init__(self, config: PSTConfig) -> None:
        self.config = config

    # Effective record length
    @staticmethod
    def _resolve_record_length(cfg, n_pot: int) -> float:
        """Effective record length in years: carried if stamped, else measured.

        Prefer an explicit value, then the peak-file metadata, then valid
        sample count times the sampling interval. Gaps add no exposure.
        """
        if cfg.record_length_years is not None:
            print(f"[PST] effective record length (explicit) = "
                  f"{cfg.record_length_years:.2f} yr")
            return float(cfg.record_length_years)

        carried = _carried_record_length(cfg.input_csv)
        if carried is not None:
            years, basis, src = carried
            print(f"[PST] effective record length (carried) = {years:.2f} yr "
                  f"from {src}: {basis}")
            return float(years)

        if cfg.record_csv is not None:
            measured = effective_record_length_years(
                cfg.record_csv, cfg.record_column, cfg.record_dt_hours)
            if measured is not None:
                print(f"[PST] effective record length (measured) = "
                      f"{measured:.2f} yr  from {Path(cfg.record_csv).name} "
                      f"at {cfg.record_dt_hours:g} h/sample, gaps excluded")
                return float(measured)
            print(f"[PST] WARNING: could not measure the record length from "
                  f"{Path(cfg.record_csv).name}.")

        raise ValueError(
            "no effective record length is available. It is the number of "
            "valid observations times the sampling step, in years, and it "
            "cannot be inferred from the peak count: dividing n_pot by an "
            "assumed events_per_year returns that assumption, not a "
            "measurement, and any mismatch rescales every annual exceedance "
            "rate in the run. Re-run the peaks stage so the value is stamped "
            "on the peak file, or set record_csv to the continuous series, "
            "or set record_length_years explicitly if it is known "
            "independently.")

    def run(self) -> PSTResult:
        cfg = self.config
        print(f"[PST] Loading POT input: {cfg.input_csv}")
        values = read_pot_csv(cfg.input_csv, cfg.storm_column)
        if values.size == 0:
            raise ValueError(f"POT column '{cfg.storm_column}' has no values")

        # Effective record length: the exposure the POT sample was drawn over.
        n_pot = values.size
        record_length = self._resolve_record_length(cfg, n_pot)
        _carried = _carried_record_length(cfg.input_csv)
        _record_basis = (_carried[1] if _carried else
                         "dt x valid samples, gaps excluded")

        # POT rate λ_u: all peaks extracted above the POT threshold u.
        lambda_val = n_pot / record_length
        print(f"[PST] n_pot = {n_pot}; record_length = "
              f"{record_length:.4f} yr; lambda_u = {lambda_val:.4f} /yr")


        # Steps 2 to 7 - the hazard computation itself, pure and in memory
        # (pipeline.compute_pst): QDO location, tail/bulk split, smoothed
        # bootstrap, GPD ensemble, splice, table interpolation, and under
        # bootstrap_scope "full" the full bootstrap that sets the CI.
        print(f"[PST] Bootstrap backend: "
              f"{'C++ (_pst)' if CPP_KERNEL_AVAILABLE else 'pure Python'}")
        version = method_version(
            cfg.bootstrap_scope, best_estimate=cfg.best_estimate,
            resampling_design=cfg.resampling_design, ci_interval=cfg.ci_interval,
            failure_rule=cfg.full_bootstrap_failure_rule, endpoint_fraction=cfg.endpoint_fraction)
        print(f"[PST] bootstrap scope: {cfg.bootstrap_scope} (PST method {version})")
        peak_years = year_coverage = None
        if cfg.bootstrap_scope == "full" and cfg.resampling_design == "whole_year":
            # Whole-year design: the date of every peak and the per-year
            # exposure of the series the peaks came from. Neither is
            # inferred; a missing one stops the run.
            series = cfg.record_csv or cfg.source_series_path
            if series is None:
                raise ValueError(
                    "resampling_design 'whole_year' needs the continuous "
                    "series the peaks came from (record_csv or "
                    "source_series_path) for the per-year exposure.")
            peak_years = read_pot_years(cfg.input_csv, cfg.storm_column)
            year_coverage = annual_coverage_years(
                series, cfg.record_column, cfg.record_dt_hours)
            n_gap = sum(1 for c in year_coverage.values() if c <= 0.0)
            print(f"[PST] whole-year resampling: {len(year_coverage)} "
                  f"calendar years from {Path(series).name}, {n_gap} gap "
                  f"year(s) kept as gaps")
        if cfg.bootstrap_scope == "full":
            print(f"[PST] full-bootstrap options: design "
                  f"{cfg.resampling_design}, interval {cfg.ci_interval}, "
                  f"failure rule {cfg.full_bootstrap_failure_rule}")
        comp = compute_pst(values, record_length, cfg, peak_years=peak_years,
                           year_coverage=year_coverage)
        qdo = comp.qdo
        threshold = comp.threshold
        if qdo.selection_method == "mrl":
            print(f"[PST] GPD location mu = {threshold:.4f}  (selection: mrl "
                  f"[mean-residual-life]; recovered xi = "
                  f"{qdo.mrl_slope/(1+qdo.mrl_slope):+.3f})")
        elif qdo.selection_method == "gof":
            print(f"[PST] GPD location mu = {threshold:.4f}  (selection: gof "
                  f"[{qdo.gof_statistic.upper()} failure-to-reject @ "
                  f"{qdo.gof_significance:g}]; {qdo.selected_set_idx.size} "
                  f"non-rejected candidate(s))")
        else:
            set_name = ("stability plateau" if qdo.selection_method == "stability"
                        else "WMSE-tolerance set")
            print(f"[PST] GPD location mu = {threshold:.4f}  (selection: "
                  f"{qdo.selection_method}; {set_name}: {qdo.selected_set_idx.size} "
                  f"candidate(s); tie-break: {qdo.tiebreak})")
        if qdo.selection_warning:
            print(f"[PST] WARNING: {qdo.selection_warning}")
        lambda_mu    = comp.lambda_mu
        used_cpp     = comp.used_cpp
        ensemble     = comp.ensemble
        aer_plot     = comp.aer_plot
        aer_table    = comp.aer_table
        valid = int(np.sum(~np.isnan(ensemble).all(axis=1)))
        print(f"[PST] {comp.num_simulations} realizations from "
              f"{comp.pot_above_th.size} exceedances; valid GPD realizations: "
              f"{valid} / {comp.num_simulations}")
        print(f"[PST] initial GPD fit: xi = {comp.initial_shape:+.4f}, sigma = "
              f"{comp.initial_scale:.4f}")
        print(f"[PST] published best estimate: {cfg.best_estimate}")
        fb = comp.full_band
        if fb is not None:
            print(f"[PST] full bootstrap ({fb.engine}): {fb.n_replicates} "
                  f"replicates, {fb.n_failed} failed "
                  f"({fb.failure_fraction:.2%}; limit "
                  f"{fb.failure_limit:.0%}); CI limits that crossed the BE "
                  f"at table nodes: {fb.n_crossings_table}")
            if fb.n_crossings_table:
                print(f"[PST] WARNING: CI limits set to the BE and flagged at "
                      f"{fb.crossing_nodes(aer_table)}")
            if not (fb.monotone_table and fb.monotone_plot):
                print("[PST] WARNING: a full-bootstrap CI limit is not "
                      "monotone in AER; see ci_monotone in the metadata.")

        # Step 8 - save and plot.
        base_filename = self._derive_base_filename(cfg.input_csv)
        meta = {
            "module":               "probabilistic_simulation_technique",
            "source_pot":           Path(cfg.input_csv).name,
            "n_pot":                int(n_pot),
            # Same key the rest of the chain uses, so a consumer reads one
            # name wherever it looks. record_length_years is kept as the
            # legacy alias for readers written before the chain carried it.
            "effective_record_years": float(record_length),
            "effective_record_basis": _record_basis,
            "record_length_years":  float(record_length),
            "gpd_location_mu":      float(threshold),
            "lambda_mu_per_yr":     float(lambda_mu),
            # What the published CI covers, and under which method version.
            "pst_method_version":   comp.method_version,
            "bootstrap_scope":      comp.bootstrap_scope,
            "num_simulations":      int(comp.num_simulations),
        }
        # The reference epoch the levels are expressed at, as the detrended
        # water level states it, so a consumer of the curves can see it.
        epoch, epoch_file = _reference_epoch_meta(
            cfg.input_csv, cfg.source_series_path or cfg.record_csv)
        if epoch:
            meta.update(epoch)
            meta["reference_epoch_read_from"] = epoch_file
            print(f"[PST] reference epoch carried from {epoch_file}: "
                  f"{epoch.get('reference_epoch')} (applied: "
                  f"{epoch.get('reference_epoch_applied')})")
        # The companion band file is named on every table, so a consumer
        # holding the CI can find the fixed-threshold band and vice versa.
        meta["fixed_threshold_band_file"] = (
            f"{base_filename}_pst_hc_cl_fixedmu_tbl.parquet")
        fixedmu_meta = _fixedmu_meta(meta, base_filename)
        cl_table_extra = cl_plot_extra = replicates_table = None
        if fb is not None:
            meta.update(_full_band_meta(fb, aer_table))
            cl_table_extra, cl_plot_extra = _full_band_columns(fb)
            replicates_table = _full_replicates_table(fb, aer_table)
            r = fb.replicates
            counts = r.n_peaks if r.n_peaks is not None else np.full(r.status.size, n_pot)
            years = (r.record_length if r.record_length is not None
                     else np.full(r.status.size, record_length))
            rate = np.divide(counts, years, out=np.full(years.shape, np.nan), where=years > 0)
            maximum = counts / (counts + 1.0) * rate
            window = np.minimum(counts - r.n_exc, np.rint(cfg.endpoint_fraction * counts)).astype(int)
            short = (r.status == 0) & (maximum < 10.0)
            extended = short & (window >= 2)
            replicates_table["n_peaks"] = counts
            replicates_table["record_years"] = years
            replicates_table["max_empirical_aer"] = maximum
            replicates_table["endpoint_points"] = np.where(extended, window, 0)
            replicates_table["extrapolated_aer_10"] = extended
            meta.update({
                "full_bootstrap_endpoint_fraction": cfg.endpoint_fraction,
                "full_bootstrap_aer10_shortfalls": int(short.sum()),
                "full_bootstrap_aer10_extrapolated": int(extended.sum()),
            })
            print(f"[PST] AER 10: {extended.sum()} extrapolated, "
                  f"{(short & ~extended).sum()} held at the minimum, "
                  f"{(r.status == 0).sum()} successful draws")
        write_pst_outputs(
            write_csv     = cfg.write_csv,
            output_dir    = cfg.output_dir,
            base_filename = base_filename,
            ensemble      = ensemble,
            aer_plot      = aer_plot,
            aer_table     = aer_table,
            hc_table_be   = comp.hc_table_be,
            hc_table_cl10 = comp.hc_table_cl10,
            hc_table_cl90 = comp.hc_table_cl90,
            hc_plot_aer   = comp.hc_plot_aer,
            hc_plot_be    = comp.hc_plot_be,
            hc_plot_cl10  = comp.hc_plot_cl10,
            hc_plot_cl90  = comp.hc_plot_cl90,
            hc_table_cl16 = comp.hc_table_cl16,
            hc_table_cl84 = comp.hc_table_cl84,
            hc_plot_cl16  = comp.hc_plot_cl16,
            hc_plot_cl84  = comp.hc_plot_cl84,
            hc_plot_boot_mean     = comp.hc_plot_boot_mean,
            hc_plot_boot_median   = comp.hc_plot_boot_median,
            hc_table_boot_mean    = fb.table_mean if fb is not None else None,
            hc_table_boot_median  = fb.table_median if fb is not None else None,
            cl_table_extra        = cl_table_extra,
            cl_plot_extra         = cl_plot_extra,
            full_replicates       = replicates_table,
            fixedmu_table = {"CL10": comp.tail_table_cl10,
                             "CL90": comp.tail_table_cl90,
                             "CL16": comp.tail_table_cl16,
                             "CL84": comp.tail_table_cl84},
            fixedmu_meta  = fixedmu_meta,
            meta = meta,
        )
        print(f"[PST] Outputs written to {cfg.output_dir}")

        # Under "full" the CI spans the whole curve, bulk included, so it is
        # drawn on the published grid; under "tail" it exists only above mu.
        if fb is not None:
            band = (comp.hc_plot_aer, comp.hc_plot_cl10, comp.hc_plot_cl90,
                    "80% CI [10%, 90%]")
        else:
            band = (comp.aer_gpd, comp.gpd_cl10, comp.gpd_cl90,
                    "GPD 80% CI [10%, 90%]")
        self._render_plot(
            base_filename = base_filename,
            lambda_val    = lambda_val,
            threshold     = threshold,
            lambda_mu     = lambda_mu,
            aer_gpd       = comp.aer_gpd,
            gpd_be        = comp.gpd_be,
            band          = band,
            aer_below_th  = comp.aer_below_th,
            pot_below_th  = comp.pot_below_th,
            boot_mean     = fb.plot_mean if fb is not None else comp.gpd_mean,
            boot_median   = fb.plot_median if fb is not None else comp.gpd_median,
            full_scope   = fb is not None,
            aer_above_th  = comp.aer_above_th,
            pot_above_th  = comp.pot_above_th,
            plots_dir     = cfg.plots_dir,
            ylabel        = cfg.y_axis_label,
            series        = cfg.plot_series,
            title_tag     = cfg.title_tag,
        )

        # QDO GPD-location selection diagnostics (visual QA of Step 3).
        if cfg.plot_threshold_diagnostics:
            diag_path = Path(cfg.plots_dir) / f"{base_filename}_qdo_threshold.png"
            plot_qdo_diagnostics(qdo, diag_path, ylabel=cfg.y_axis_label)
            print(f"[PST] QDO diagnostics saved: {diag_path}")

        return PSTResult(
            gpd_threshold   = threshold,
            lambda_val      = lambda_val,
            lambda_mu       = lambda_mu,
            aer_plot        = aer_plot,
            aer_table       = aer_table,
            hc_plot_aer     = comp.hc_plot_aer,
            hc_plot_be      = comp.hc_plot_be,
            hc_plot_cl10    = comp.hc_plot_cl10,
            hc_plot_cl90    = comp.hc_plot_cl90,
            hc_table_be     = comp.hc_table_be,
            hc_table_cl10   = comp.hc_table_cl10,
            hc_table_cl90   = comp.hc_table_cl90,
            ensemble        = ensemble,
            used_cpp_kernel = used_cpp,
            hc_plot_boot_mean     = comp.hc_plot_boot_mean,
            hc_plot_boot_median   = comp.hc_plot_boot_median,
            initial_shape          = comp.initial_shape,
            initial_scale          = comp.initial_scale,
            best_estimate_source  = cfg.best_estimate,
            hc_table_cl16   = comp.hc_table_cl16,
            hc_table_cl84   = comp.hc_table_cl84,
            bootstrap_scope = comp.bootstrap_scope,
            method_version  = comp.method_version,
            full_band       = fb,
            hc_table_fixedmu_cl10 = comp.tail_table_cl10,
            hc_table_fixedmu_cl90 = comp.tail_table_cl90,
            hc_table_fixedmu_cl16 = comp.tail_table_cl16,
            hc_table_fixedmu_cl84 = comp.tail_table_cl84,
        )

    @staticmethod
    def _derive_base_filename(input_csv: Path) -> str:
        # Mirror v1 behavior: strip the trailing "_<token>" if present.
        stem = Path(input_csv).stem
        return stem.rsplit("_", 1)[0] if "_" in stem else stem

    @staticmethod
    def _render_plot(
        base_filename: str,
        lambda_val:    float,
        threshold:     float,
        lambda_mu:     float,
        aer_gpd:       np.ndarray,
        gpd_be:        np.ndarray,
        band,
        aer_below_th:  np.ndarray,
        pot_below_th:  np.ndarray,
        aer_above_th:  np.ndarray,
        pot_above_th:  np.ndarray,
        plots_dir:     Path,
        ylabel:        str,
        series,
        title_tag:     str = "",
        boot_mean:   np.ndarray = None,
        boot_median: np.ndarray = None,
        full_scope: bool = False,
    ) -> None:
        plots_dir = Path(plots_dir)
        plots_dir.mkdir(parents=True, exist_ok=True)
        out_path = plots_dir / f"{base_filename}_pst_hc.png"

        fig, ax  = plt.subplots(figsize=(10, 6))
        plotter  = HazardCurvePlotter(ax=ax, lambda_val=lambda_val)
        plotter.plot_hazard_curve(
            empirical_below = (aer_below_th, pot_below_th),
            empirical_above = (aer_above_th, pot_above_th),
            gpd_curve       = (aer_gpd, gpd_be),
            gpd_cb          = (band[1], band[2]),
            band_aer        = band[0],
            band_label      = band[3],
            gpd_threshold   = threshold,
            threshold_aer   = lambda_mu,
            boot_mean       = boot_mean,
            boot_median     = boot_median,
            summary_aer     = band[0] if full_scope else None,
            series          = series,
            ylabel          = ylabel,
            title_tag       = title_tag,
            output_path     = out_path,
        )
        plt.close(fig)
        print(f"[PST] Plot saved: {out_path}")
