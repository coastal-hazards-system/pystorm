"""pipeline - PST's hazard computation on an in-memory peak sample.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Steps 2 to 7 of the PST workflow, pure: no file is read or written and
nothing is plotted. ``PSTOrchestrator.run`` calls this after loading the peaks
and resolving the effective record length, then writes and plots what it
returns; a caller that already holds the peaks in memory (the coverage
simulation) calls it directly and gets the published numbers.

Algorithm
---------
Step 2 - Sort descending; Weibull-plotting-position AERs.
Step 3 - GPD location mu by QDO.
Step 4 - Split peaks into the GPD tail (> mu) and the empirical bulk.
Step 5 - Smoothed bootstrap of the exceedances above mu (C++ when built).
Step 6 - GPD per realization on the dense AER grid; initial fit. The best
         estimate (BE) comes from here under every bootstrap scope.
Step 7 - Splice tail and bulk; interpolate to the 22-node table. Under
         bootstrap scope "tail" the limits are the ensemble percentiles of
         Step 6 (zero width in the bulk). Under "full" (the default) they are
         the percentiles of the full bootstrap: by default each replicate draws
         calendar years, re-selects mu, refits and assembles
         its own curve (``sampling/full_bootstrap.py``).

The observed-record fit is the default BE. The fixed-threshold bootstrap
is retained for the legacy band (``tail_*``, ``fixedmu_triple``) and the
selectable legacy bootstrap-mean BE. The full bootstrap draws from the same
generator after that compatibility draw and uses the configured seed.

Public API
----------
  PSTComputation                         everything a run computes; its
                                         ci_triple and fixedmu_triple are
                                         the two bands as (BE, CL10, CL90)
  compute_pst(values, record_length, cfg, seed=..., num_simulations=None,
              engine="auto", n_threads=1) -> PSTComputation
"""

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .hazard import (assemble_hazard_curve, fit_gpd_ensemble, fit_gpd_initial,
                     interpolate_to_table, make_aer_grids)
from .sampling import BootstrapGenerator, select_gpd_threshold_qdo
from .sampling.full_bootstrap import (FullBand, qdo_settings, run_replicates,
                                      summarize_full_band)
from .sampling.whole_year import (generate_whole_year, jackknife_samples,
                                  run_replicates_ragged, year_blocks)
from .version import method_version

_FROM_CONFIG = object()


@dataclass
class PSTComputation:
    """One PST computation, in memory.

    The published curve is ``hc_table_be`` / ``hc_table_cl10`` / ... on the
    22-node table and ``hc_plot_*`` on the dense grid. ``tail_*`` hold the
    fixed-location exceedance-bootstrap limits whatever the scope (they ARE
    the published limits under "tail"); ``full_band`` is set under "full".

    Both bands come out of every computation:
    ``ci_triple`` is the reported confidence interval (CI) and
    ``fixedmu_triple`` the fixed-threshold precision band, each as
    (BE, CL10, CL90) on the 22-node table. Under "full" they differ; under
    "tail" they are the same arrays.
    """
    values_pot:    np.ndarray
    weibull_aer:   np.ndarray
    lambda_val:    float
    record_length: float
    qdo:           object
    threshold:     float
    lambda_mu:     float
    pot_above_th:  np.ndarray
    aer_above_th:  np.ndarray
    pot_below_th:  np.ndarray
    aer_below_th:  np.ndarray
    aer_table:     np.ndarray
    aer_plot:      np.ndarray
    aer_gpd:       np.ndarray
    ensemble:      np.ndarray
    gpd_be:        np.ndarray
    gpd_mean:      np.ndarray
    gpd_median:    np.ndarray
    gpd_cl10:      np.ndarray
    gpd_cl90:      np.ndarray
    initial_shape: float
    initial_scale: float
    hc_plot_aer:   np.ndarray
    hc_plot_be:    np.ndarray
    hc_plot_cl10:  np.ndarray
    hc_plot_cl90:  np.ndarray
    hc_plot_cl16:  np.ndarray
    hc_plot_cl84:  np.ndarray
    hc_plot_boot_mean:   np.ndarray
    hc_plot_boot_median: np.ndarray
    hc_table_be:   np.ndarray
    hc_table_cl10: np.ndarray
    hc_table_cl90: np.ndarray
    hc_table_cl16: np.ndarray
    hc_table_cl84: np.ndarray
    tail_table_cl10: np.ndarray
    tail_table_cl90: np.ndarray
    tail_table_cl16: np.ndarray
    tail_table_cl84: np.ndarray
    tail_plot_cl10:  np.ndarray
    tail_plot_cl90:  np.ndarray
    tail_plot_cl16:  np.ndarray
    tail_plot_cl84:  np.ndarray
    used_cpp:        bool
    num_simulations: int
    bootstrap_scope: str
    method_version:  str
    best_estimate_source: str
    full_band:       Optional[FullBand] = None

    @property
    def ci_triple(self):
        """(BE, CL10, CL90) of the reported CI on the 22-node table.

        The full-bootstrap CI under "full", the
        fixed-threshold band under "tail" (1.0.0). Written to
        ``<base>_pst_hc_cl_tbl.parquet``.
        """
        return self.hc_table_be, self.hc_table_cl10, self.hc_table_cl90

    @property
    def fixedmu_triple(self):
        """(BE, CL10, CL90) of the fixed-threshold band on the 22-node table.

        The smoothed bootstrap of the exceedances above the ONE location
        selected on the observed peaks (the PST method 1.0.0 band), from the
        same ensemble used by the legacy bootstrap-mean estimator. Bitwise
        equal to the CL10 and CL90 a "tail" run publishes, and kept in
        ``<base>_pst_hc_cl_fixedmu_tbl.parquet`` for earlier BHF specifications.
        """
        return self.hc_table_be, self.tail_table_cl10, self.tail_table_cl90


def compute_pst(values, record_length: float, cfg, *, seed=_FROM_CONFIG,
                num_simulations: Optional[int] = None, engine: str = "auto",
                n_threads: int = 1, peak_years=None,
                year_coverage=None) -> PSTComputation:
    """Run Steps 2 to 7 on ``values`` (the POT peaks) and return the curves.

    Parameters
    ----------
    values : array_like
        The POT peak magnitudes, any order.
    record_length : float
        Effective record length in years (the caller resolves it).
    cfg : PSTConfig
        Production settings; ``bootstrap_scope`` selects what the CI covers.
    seed : int or None
        Overrides ``cfg.random_seed`` when given.
    num_simulations : int or None
        Overrides ``cfg.num_simulations`` (realizations and replicates).
    engine : {"auto", "cpp", "python"}
        Full-bootstrap loop implementation ("auto" uses the kernel when it
        covers the settings).
    n_threads : int
        Threads for the kernel loop; 1 (default) keeps one fit on one core.
    peak_years : array_like or None
        Calendar year of each entry of ``values`` (same order). Required by
        ``cfg.resampling_design == "whole_year"``, unused otherwise.
    year_coverage : mapping or None
        Calendar year -> effective exposure in years (valid samples x dt) of
        the series the peaks came from; years of the span it omits are gap
        years. Required by "whole_year"; its total must equal
        ``record_length``.

    Raises
    ------
    RuntimeError
        Fewer than two peaks exceed the selected location.
    BandRefusedError
        Under "full", more replicates failed than
        ``cfg.full_bootstrap_failure_limit`` allows.
    """
    seed = cfg.random_seed if seed is _FROM_CONFIG else seed
    nsim = int(num_simulations or cfg.num_simulations)
    values = np.asarray(values, dtype=np.float64)
    record_length = float(record_length)
    qdo_kw = qdo_settings(cfg)
    whole_year = (cfg.bootstrap_scope == "full"
                  and cfg.resampling_design == "whole_year")
    years_pot = None
    if whole_year:
        if peak_years is None or year_coverage is None:
            raise ValueError(
                "resampling_design 'whole_year' needs the calendar year of "
                "every peak (peak_years) and the per-year exposure of the "
                "series they came from (year_coverage); neither is inferred.")
        peak_years = np.asarray(peak_years).astype(np.int64)
        if peak_years.shape != values.shape:
            raise ValueError(f"peak_years has {peak_years.size} entries for "
                             f"{values.size} peaks")
        total = float(sum(float(c) for c in year_coverage.values()))
        if not abs(total - record_length) <= 1e-3 * record_length:
            raise ValueError(
                f"the per-year exposure sums to {total:.4f} yr but the "
                f"record length is {record_length:.4f} yr; they must describe "
                "the same series.")
        # The same descending order Step 2 produces (equal values are
        # interchangeable, so the stable reverse argsort gives the same
        # sorted values bit for bit).
        years_pot = peak_years[np.argsort(values, kind="stable")[::-1]]

    # Step 2 - descending sort, empirical AERs (Weibull plotting positions).
    n_pot       = values.size
    lambda_val  = n_pot / record_length
    values_pot  = np.sort(values)[::-1]
    n           = values_pot.size
    weibull_aer = (np.arange(1, n + 1) / (n + 1)) * lambda_val

    # Step 3 - GPD location mu via QDO.
    qdo = select_gpd_threshold_qdo(
        values_pot    = values_pot,
        weibull_aer   = weibull_aer,
        lambda_val    = lambda_val,
        record_length = record_length,
        **qdo_kw,
    )
    threshold = qdo.best_threshold

    # Step 4 - split exceedances (> mu) / bulk (<= mu).
    exceed_mask  = values_pot > threshold
    pot_above_th = values_pot[exceed_mask]
    aer_above_th = weibull_aer[exceed_mask]
    pot_below_th = values_pot[~exceed_mask]
    aer_below_th = weibull_aer[~exceed_mask]
    if pot_above_th.size < 2:
        raise RuntimeError(
            "Fewer than 2 POT values exceed the GPD location μ; cannot fit GPD.")
    lambda_mu = pot_above_th.size / record_length

    # Step 5 - smoothed bootstrap of the exceedances.
    bootstrap = BootstrapGenerator(
        distribution = cfg.bootstrap.distribution,
        truncation   = cfg.bootstrap.truncation,
        seed         = seed,
    )
    boot_matrix = bootstrap.generate(pot_above_th, nsim)

    # Step 6 - fit GPD per realization on the plot AER grid; initial fit.
    aer_table, aer_plot = make_aer_grids()
    ensemble, gpd_mean, gpd_median, gpd_cl10, gpd_cl90, aer_gpd_mask = \
        fit_gpd_ensemble(
            boot_matrix     = boot_matrix,
            threshold       = threshold,
            aer_plot        = aer_plot,
            lambda_mu       = lambda_mu,
            shape_clip_low  = cfg.shape_clip_low,
            shape_clip_high = cfg.shape_clip_high,
            fit_method      = cfg.gpd_fit_method,
        )
    gpd_initial, initial_shape, initial_scale = fit_gpd_initial(
        exceedances     = pot_above_th,
        threshold       = threshold,
        aer_plot        = aer_plot,
        lambda_mu       = lambda_mu,
        shape_clip_low  = cfg.shape_clip_low,
        shape_clip_high = cfg.shape_clip_high,
        fit_method      = cfg.gpd_fit_method,
    )
    gpd_be = gpd_initial if cfg.best_estimate == "initial" else gpd_mean

    # Step 7 - splice GPD tail + empirical bulk; interpolate to the table.
    aer_gpd = aer_plot[aer_gpd_mask]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        gpd_cl16 = np.nanpercentile(ensemble[:, aer_gpd_mask], 16, axis=0)
        gpd_cl84 = np.nanpercentile(ensemble[:, aer_gpd_mask], 84, axis=0)

    hc_plot_aer, hc_plot_be, hc_plot_cl10, hc_plot_cl90 = assemble_hazard_curve(
        aer_gpd=aer_gpd, gpd_be=gpd_be, gpd_cl10=gpd_cl10, gpd_cl90=gpd_cl90,
        aer_below_th=aer_below_th, pot_below_th=pot_below_th)
    _, hc_plot_boot_mean, _, _ = assemble_hazard_curve(
        aer_gpd=aer_gpd, gpd_be=gpd_mean, gpd_cl10=gpd_cl10,
        gpd_cl90=gpd_cl90, aer_below_th=aer_below_th,
        pot_below_th=pot_below_th)
    _, hc_plot_boot_median, _, _ = assemble_hazard_curve(
        aer_gpd=aer_gpd, gpd_be=gpd_median, gpd_cl10=gpd_cl10,
        gpd_cl90=gpd_cl90, aer_below_th=aer_below_th,
        pot_below_th=pot_below_th)
    # The same splice with the inner limits in the outer limits' slots.
    _, _, hc_plot_cl16, hc_plot_cl84 = assemble_hazard_curve(
        aer_gpd=aer_gpd, gpd_be=gpd_be, gpd_cl10=gpd_cl16,
        gpd_cl90=gpd_cl84, aer_below_th=aer_below_th,
        pot_below_th=pot_below_th)

    hc_table_be, hc_table_cl10, hc_table_cl90 = interpolate_to_table(
        aer_table=aer_table, hc_aer=hc_plot_aer, hc_be=hc_plot_be,
        hc_cl10=hc_plot_cl10, hc_cl90=hc_plot_cl90)
    _, hc_table_cl16, hc_table_cl84 = interpolate_to_table(
        aer_table=aer_table, hc_aer=hc_plot_aer, hc_be=hc_plot_be,
        hc_cl10=hc_plot_cl16, hc_cl90=hc_plot_cl84)

    tail = dict(
        tail_table_cl10=hc_table_cl10, tail_table_cl90=hc_table_cl90,
        tail_table_cl16=hc_table_cl16, tail_table_cl84=hc_table_cl84,
        tail_plot_cl10=hc_plot_cl10, tail_plot_cl90=hc_plot_cl90,
        tail_plot_cl16=hc_plot_cl16, tail_plot_cl84=hc_plot_cl84)

    full_band = None
    if cfg.bootstrap_scope == "full":
        # Step 7 (full) - resample ALL peaks from the same generator, after
        # the Step 5 draw, then QDO, fit, assemble and interpolate per
        # replicate. Read at the valid table nodes and the published grid.
        valid = ~np.isnan(aer_table)
        eval_aer = np.concatenate([aer_table[valid], hc_plot_aer])
        options = dict(engine=engine, endpoint_fraction=cfg.endpoint_fraction, n_threads=n_threads)
        blocks = None
        if whole_year:
            # Whole-year design: calendar years drawn with replacement, so
            # the count, rate and record length vary by replicate.
            blocks = year_blocks(values_pot, years_pot, year_coverage)
            cols, lens = generate_whole_year(bootstrap, values_pot, blocks,
                                             nsim)
            reps = run_replicates_ragged(cols, lens, qdo_kw, aer_plot,
                                         eval_aer, **options)
        else:
            full_matrix = bootstrap.generate(values_pot, nsim)
            reps = run_replicates(full_matrix, weibull_aer, lambda_val,
                                  record_length, qdo_kw, aer_plot, eval_aer,
                                  **options)
        theta_hat = jack = None
        if cfg.ci_interval != "percentile":
            # The plug-in curve: the same estimator on the observed sample.
            plug = run_replicates_ragged([values_pot], [record_length], qdo_kw,
                                         aer_plot, eval_aer, **options)
            theta_hat = plug.curves[0]
            if cfg.ci_interval == "bca":
                jc, jl = jackknife_samples(values_pot, record_length,
                                           cfg.resampling_design, blocks)
                jack = run_replicates_ragged(jc, jl, qdo_kw, aer_plot,
                                             eval_aer, **options)
        full_band = summarize_full_band(
            reps, aer_table, hc_table_be, hc_plot_be,
            cfg.full_bootstrap_failure_limit, interval=cfg.ci_interval,
            failure_rule=cfg.full_bootstrap_failure_rule,
            theta_hat=theta_hat, jackknife=jack,
            resampling_design=cfg.resampling_design)
        hc_plot_boot_mean = full_band.plot_mean
        hc_plot_boot_median = full_band.plot_median
        hc_table_cl10, hc_table_cl90 = full_band.table[10], full_band.table[90]
        hc_table_cl16, hc_table_cl84 = full_band.table[16], full_band.table[84]
        hc_plot_cl10, hc_plot_cl90 = full_band.plot[10], full_band.plot[90]
        hc_plot_cl16, hc_plot_cl84 = full_band.plot[16], full_band.plot[84]

    return PSTComputation(
        values_pot=values_pot, weibull_aer=weibull_aer, lambda_val=lambda_val,
        record_length=record_length, qdo=qdo, threshold=threshold,
        lambda_mu=lambda_mu, pot_above_th=pot_above_th,
        aer_above_th=aer_above_th, pot_below_th=pot_below_th,
        aer_below_th=aer_below_th, aer_table=aer_table, aer_plot=aer_plot,
        aer_gpd=aer_gpd, ensemble=ensemble, gpd_be=gpd_be, gpd_mean=gpd_mean,
        gpd_median=gpd_median, gpd_cl10=gpd_cl10, gpd_cl90=gpd_cl90,
        initial_shape=initial_shape, initial_scale=initial_scale,
        hc_plot_aer=hc_plot_aer, hc_plot_be=hc_plot_be,
        hc_plot_cl10=hc_plot_cl10, hc_plot_cl90=hc_plot_cl90,
        hc_plot_cl16=hc_plot_cl16, hc_plot_cl84=hc_plot_cl84,
        hc_plot_boot_mean=hc_plot_boot_mean,
        hc_plot_boot_median=hc_plot_boot_median,
        hc_table_be=hc_table_be, hc_table_cl10=hc_table_cl10,
        hc_table_cl90=hc_table_cl90, hc_table_cl16=hc_table_cl16,
        hc_table_cl84=hc_table_cl84, used_cpp=bootstrap.use_cpp,
        num_simulations=nsim, bootstrap_scope=cfg.bootstrap_scope,
        method_version=method_version(
            cfg.bootstrap_scope, best_estimate=cfg.best_estimate,
            resampling_design=cfg.resampling_design, ci_interval=cfg.ci_interval,
            failure_rule=cfg.full_bootstrap_failure_rule, endpoint_fraction=cfg.endpoint_fraction),
        best_estimate_source=cfg.best_estimate, full_band=full_band, **tail)
