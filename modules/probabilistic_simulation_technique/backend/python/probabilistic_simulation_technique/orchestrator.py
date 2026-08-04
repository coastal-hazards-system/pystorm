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
Step 2 - Sort descending; build Weibull-plotting-position empirical AERs.
Step 3 - Choose the GPD location μ via QDO-WMSE.
Step 4 - Split values into the GPD tail and the empirical bulk.
Step 5 - Bootstrap the GPD-tail exceedances (C++ kernel when available).
Step 6 - Fit GPD per realization and evaluate ICDF on the plot AER grid.
Step 7 - Splice GPD tail and empirical bulk into one hazard curve;
         interpolate to the 22-AER reporting grid.
Step 8 - Save outputs and render the hazard-curve plot.
"""

from dataclasses import dataclass
from pathlib     import Path
from typing      import Optional

import matplotlib.pyplot as plt
import numpy as np

from .config                 import PSTConfig
from .hazard                 import (
    make_aer_grids,
    fit_gpd_ensemble,
    fit_gpd_initial,
    assemble_hazard_curve,
    interpolate_to_table,
)
from .io                     import (
    effective_record_length_years, read_pot_csv, write_pst_outputs,
)
from .postproc               import HazardCurvePlotter, plot_qdo_diagnostics
from .sampling               import BootstrapGenerator, select_gpd_threshold_qdo
from .solver                 import CPP_KERNEL_AVAILABLE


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
    hc_plot_cb10:  np.ndarray
    hc_plot_cb90:  np.ndarray
    hc_table_be:   np.ndarray
    hc_table_cb10: np.ndarray
    hc_table_cb90: np.ndarray
    ensemble:      np.ndarray
    used_cpp_kernel: bool
    # Diagnostics: the two ensemble summaries alongside the published estimate,
    # and which reporting nodes were HELD rather than fitted.
    hc_plot_boot_mean:   np.ndarray = None
    hc_plot_boot_median: np.ndarray = None
    initial_shape:  float = float("nan")
    initial_scale:  float = float("nan")
    best_estimate_source: str = "bootstrap_mean"


class PSTOrchestrator:
    """End-to-end PST runner.

    Parameters
    ----------
    config : PSTConfig
        Validated job request (immutable).
    """

    def __init__(self, config: PSTConfig) -> None:
        self.config = config

    # ──────────────────────────────────────────────────────────────────────
    # Effective record length
    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def _resolve_record_length(cfg, n_pot: int) -> float:
        """Effective record length in years, by the precedence in PSTConfig.

        Explicit value, else measured from the continuous series, else the
        legacy derivation from ``events_per_year``. Only the middle path
        actually observes the exposure; the last is an operator assertion that
        nothing in PST's inputs can verify, so it warns.
        """
        if cfg.record_length_years is not None:
            print(f"[PST] effective record length (explicit) = "
                  f"{cfg.record_length_years:.2f} yr")
            return float(cfg.record_length_years)

        if cfg.record_csv is not None:
            measured = effective_record_length_years(
                cfg.record_csv, cfg.record_column, cfg.record_dt_hours)
            if measured is not None:
                print(f"[PST] effective record length (measured) = "
                      f"{measured:.2f} yr  from {Path(cfg.record_csv).name} "
                      f"at {cfg.record_dt_hours:g} h/sample, gaps excluded")
                derived = n_pot / cfg.events_per_year
                if derived > 0 and not (0.8 <= derived / measured <= 1.25):
                    print(f"[PST] NOTE: events_per_year ({cfg.events_per_year:g}) "
                          f"implies {derived:.1f} yr, which disagrees with the "
                          f"measured {measured:.2f} yr; the measured value is used.")
                return float(measured)
            print(f"[PST] WARNING: could not measure the record length from "
                  f"{Path(cfg.record_csv).name}; falling back to events_per_year.")

        derived = n_pot / cfg.events_per_year
        print(f"[PST] effective record length (derived) = n_pot / events_per_year "
              f"= {n_pot} / {cfg.events_per_year:g} = {derived:.2f} yr")
        print("[PST] WARNING: this assumes events_per_year matches the rate the "
              "POT stage trimmed to, which PST cannot verify. A mismatch "
              "rescales every annual exceedance rate. Set record_csv to measure "
              "the effective record length instead.")
        return float(derived)

    # ──────────────────────────────────────────────────────────────────────
    def run(self) -> PSTResult:
        cfg = self.config
        print(f"[PST] Loading POT input: {cfg.input_csv}")
        values = read_pot_csv(cfg.input_csv, cfg.storm_column)
        if values.size == 0:
            raise ValueError(f"POT column '{cfg.storm_column}' has no values")

        # Effective record length: the exposure the POT sample was drawn over.
        n_pot = values.size
        record_length = self._resolve_record_length(cfg, n_pot)

        # POT rate λ_u: all peaks extracted above the POT threshold u.
        lambda_val = n_pot / record_length
        print(f"[PST] n_pot = {n_pot}; record_length = "
              f"{record_length:.4f} yr; lambda_u = {lambda_val:.4f} /yr")


        # Step 2 - descending sort, empirical AERs (Weibull plotting positions).
        values_pot  = np.sort(values)[::-1]
        n           = values_pot.size
        weibull_aer = (np.arange(1, n + 1) / (n + 1)) * lambda_val

        # Step 3 - GPD location μ via QDO (a threshold re-optimized for the
        # distribution fit, distinct from the POT threshold u). Default method
        # gates on WMSE; "stability" (opt-in) gates on the ξ plateau.
        qdo = select_gpd_threshold_qdo(
            values_pot     = values_pot,
            weibull_aer    = weibull_aer,
            lambda_val     = lambda_val,
            record_length  = record_length,
            min_percentile = cfg.threshold_min_percentile,
            max_percentile = cfg.threshold_max_percentile,
            n_candidates   = cfg.n_threshold_candidates,
            min_exceedances = cfg.min_exceedances,
            shape_clip_low  = cfg.shape_clip_low,
            shape_clip_high = cfg.shape_clip_high,
            selection       = cfg.gpd_selection,
            tiebreak        = cfg.gpd_tiebreak,
            stability_window = cfg.stability_window,
            stab_tol        = cfg.stability_tol,
            tol             = cfg.wmse_tolerance,
            fit_method      = cfg.gpd_fit_method,
            gof_statistic   = cfg.gof_statistic,
            gof_significance = cfg.gof_significance,
        )
        threshold = qdo.best_threshold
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

        # Step 4 - split exceedances (> μ) / bulk (<= μ).
        exceed_mask  = values_pot > threshold
        pot_above_th = values_pot[exceed_mask]
        aer_above_th = weibull_aer[exceed_mask]   # empirical WPP above μ
        pot_below_th = values_pot[~exceed_mask]
        aer_below_th = weibull_aer[~exceed_mask]

        if pot_above_th.size < 2:
            raise RuntimeError(
                "Fewer than 2 POT values exceed the GPD location μ; cannot fit GPD."
            )

        # Exceedance rate at μ, λ_μ (drives the GPD-tail AER grid).
        lambda_mu = pot_above_th.size / record_length

        # Step 5 - bootstrap (C++ when available, Python otherwise).
        bootstrap = BootstrapGenerator(
            distribution = cfg.bootstrap.distribution,
            truncation   = cfg.bootstrap.truncation,
            seed         = cfg.random_seed,
        )
        used_cpp = bootstrap.use_cpp
        print(f"[PST] Bootstrap backend: {'C++ (_pst)' if used_cpp else 'pure Python'}")
        print(f"[PST] Generating {cfg.num_simulations} realizations from "
              f"{pot_above_th.size} exceedances ...")
        boot_matrix = bootstrap.generate(pot_above_th, cfg.num_simulations)

        # Step 6 - fit GPD per realization, evaluate on the plot AER grid.
        aer_table, aer_plot = make_aer_grids()
        ensemble, gpd_mean, gpd_median, gpd_cb10, gpd_cb90, aer_gpd_mask = fit_gpd_ensemble(
            boot_matrix     = boot_matrix,
            threshold       = threshold,
            aer_plot        = aer_plot,
            lambda_mu       = lambda_mu,
            shape_clip_low  = cfg.shape_clip_low,
            shape_clip_high = cfg.shape_clip_high,
            fit_method      = cfg.gpd_fit_method,
        )
        valid = int(np.sum(~np.isnan(ensemble).all(axis=1)))
        print(f"[PST] Valid GPD realizations: {valid} / {cfg.num_simulations}")

        # Initial fit to the observed exceedances. Always computed and exported for
        # comparison; published only when best_estimate == "initial". The
        # default publishes the across-realization mean instead.
        # Deterministic given the data and mu, unlike the ensemble mean.
        #
        # The admissibility bound constrains the FIT - the QDO scan, the initial fit
        # and every bootstrap realization alike - rather than being applied as a
        # ceiling on the assembled curve. Both were tried; constraining the fit
        # is the coherent one.
        #
        # Capping the curve keeps the ensemble undistorted, but a cap that
        # switches on at one AER is a KINK: the growth rate changes abruptly
        # where it engages (measured at 8761724 ntr: CB90 increments dropping
        # from +0.031 to +0.0096 across AER 0.0218, the rarest empirical point).
        # No choice of anchor removes that, because the discontinuity is in the
        # derivative, not the level. Constraining the fit instead keeps every
        # realization a genuine GPD, so every published curve is smooth.
        #
        # The usual objection - that clipping piles probability mass on one
        # shape and truncates the band - is an objection to an ARBITRARY bound.
        # Here the bound is a physical admissibility limit derived per site from
        # the extrapolation-ratio statement, so the constrained estimator IS the
        # target estimator and its bootstrap distribution is the right band. The
        # cost is that the bound's influence must be reported, not hidden: see
        # the binding diagnostics below.
        gpd_initial, initial_shape, initial_scale = fit_gpd_initial(
            exceedances     = pot_above_th,
            threshold       = threshold,
            aer_plot        = aer_plot,
            lambda_mu       = lambda_mu,
            shape_clip_low  = cfg.shape_clip_low,
            shape_clip_high = cfg.shape_clip_high,
            fit_method      = cfg.gpd_fit_method,
        )
        print(f"[PST] initial GPD fit: xi = {initial_shape:+.4f}, sigma = "
              f"{initial_scale:.4f}")
        gpd_be = gpd_initial if cfg.best_estimate == "initial" else gpd_mean
        print(f"[PST] published best estimate: {cfg.best_estimate}")

        # Step 7 - splice GPD tail + empirical bulk; interpolate to table grid.
        aer_gpd = aer_plot[aer_gpd_mask]

        hc_plot_aer, hc_plot_be, hc_plot_cb10, hc_plot_cb90 = assemble_hazard_curve(
            aer_gpd      = aer_gpd,
            gpd_be       = gpd_be,
            gpd_cb10     = gpd_cb10,
            gpd_cb90     = gpd_cb90,
            aer_below_th = aer_below_th,
            pot_below_th = pot_below_th,
        )
        _, hc_plot_boot_mean, _, _ = assemble_hazard_curve(
            aer_gpd=aer_gpd, gpd_be=gpd_mean, gpd_cb10=gpd_cb10,
            gpd_cb90=gpd_cb90, aer_below_th=aer_below_th,
            pot_below_th=pot_below_th)
        _, hc_plot_boot_median, _, _ = assemble_hazard_curve(
            aer_gpd=aer_gpd, gpd_be=gpd_median, gpd_cb10=gpd_cb10,
            gpd_cb90=gpd_cb90, aer_below_th=aer_below_th,
            pot_below_th=pot_below_th)

        hc_table_be, hc_table_cb10, hc_table_cb90 = interpolate_to_table(
            aer_table = aer_table,
            hc_aer    = hc_plot_aer,
            hc_be     = hc_plot_be,
            hc_cb10   = hc_plot_cb10,
            hc_cb90   = hc_plot_cb90,
        )

        # Step 8 - save and plot.
        base_filename = self._derive_base_filename(cfg.input_csv)
        write_pst_outputs(
            output_dir    = cfg.output_dir,
            base_filename = base_filename,
            ensemble      = ensemble,
            aer_plot      = aer_plot,
            aer_table     = aer_table,
            hc_table_be   = hc_table_be,
            hc_table_cb10 = hc_table_cb10,
            hc_table_cb90 = hc_table_cb90,
            hc_plot_aer   = hc_plot_aer,
            hc_plot_be    = hc_plot_be,
            hc_plot_cb10  = hc_plot_cb10,
            hc_plot_cb90  = hc_plot_cb90,
            hc_plot_boot_mean     = hc_plot_boot_mean,
            hc_plot_boot_median   = hc_plot_boot_median,
        )
        print(f"[PST] Outputs written to {cfg.output_dir}")

        self._render_plot(
            base_filename = base_filename,
            lambda_val    = lambda_val,
            threshold     = threshold,
            lambda_mu     = lambda_mu,
            aer_gpd       = aer_gpd,
            gpd_be        = gpd_be,
            gpd_cb10      = gpd_cb10,
            gpd_cb90      = gpd_cb90,
            aer_below_th  = aer_below_th,
            pot_below_th  = pot_below_th,
            gpd_boot_mean   = gpd_mean,
            gpd_median = gpd_median,
            aer_above_th  = aer_above_th,
            pot_above_th  = pot_above_th,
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
            hc_plot_aer     = hc_plot_aer,
            hc_plot_be      = hc_plot_be,
            hc_plot_cb10    = hc_plot_cb10,
            hc_plot_cb90    = hc_plot_cb90,
            hc_table_be     = hc_table_be,
            hc_table_cb10   = hc_table_cb10,
            hc_table_cb90   = hc_table_cb90,
            ensemble        = ensemble,
            used_cpp_kernel = used_cpp,
            hc_plot_boot_mean     = hc_plot_boot_mean,
            hc_plot_boot_median   = hc_plot_boot_median,
            initial_shape          = initial_shape,
            initial_scale          = initial_scale,
            best_estimate_source  = cfg.best_estimate,
        )

    # ──────────────────────────────────────────────────────────────────────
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
        gpd_cb10:      np.ndarray,
        gpd_cb90:      np.ndarray,
        aer_below_th:  np.ndarray,
        pot_below_th:  np.ndarray,
        aer_above_th:  np.ndarray,
        pot_above_th:  np.ndarray,
        plots_dir:     Path,
        ylabel:        str,
        series,
        title_tag:     str = "",
        gpd_boot_mean:   np.ndarray = None,
        gpd_median: np.ndarray = None,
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
            gpd_cb          = (gpd_cb10, gpd_cb90),
            gpd_threshold   = threshold,
            threshold_aer   = lambda_mu,
            boot_mean       = gpd_boot_mean,
            boot_median     = gpd_median,
            series          = series,
            ylabel          = ylabel,
            title_tag       = title_tag,
            output_path     = out_path,
        )
        plt.close(fig)
        print(f"[PST] Plot saved: {out_path}")
