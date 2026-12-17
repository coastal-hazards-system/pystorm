"""curve - GPD ensemble construction, empirical-tail blending, AER interpolation.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Builds the hazard-curve ensemble from a bootstrap matrix of POT exceedances,
splices the GPD upper tail onto the empirical lower tail, and interpolates
the merged curve onto the standard 22-AER reporting grid.

Public API
----------
  make_aer_grids()
      Return (aer_table, aer_plot) - the standard 22-AER table and the dense
      plotting grid (log-spaced, 1e-3 .. 10).

  fit_gpd_ensemble(boot_matrix, threshold, aer_plot, lambda_mu,
                   shape_clip_low, shape_clip_high)
      Fit a GPD per bootstrap column and evaluate the ICDF at aer_plot.
      Returns (ensemble, gpd_mean, gpd_med, gpd_cl10, gpd_cl90, aer_gpd_mask).

  assemble_hazard_curve(aer_gpd, gpd_be, gpd_cl10, gpd_cl90,
                        aer_below_th, pot_below_th)
      Concatenate the GPD-tail and empirical-bulk segments to a single
      hazard curve (aer, be, cl10, cl90).

  interpolate_to_table(aer_table, hc_aer, hc_be, hc_cl10, hc_cl90)
      Log-AER interpolation onto the reporting grid; nodes the curve cannot
      cover stay NaN.
"""

import warnings
from typing import Tuple

import numpy as np
from scipy.stats import genpareto

from ..gpd_fit import fit_gpd_clipped, fit_gpd_clipped_columns


# 22-node reporting grid: annual exceedance rate [yr^-1]
# Ordered frequent to rare, spanning 10 yr^-1 down to 1e-6 yr^-1.
_AER_TABLE = np.array(
    [1e1, 5e0, 2e0, 1e0, 5e-1, 2e-1, 1e-1, 5e-2, 2e-2, 1e-2, 5e-3, 2e-3,
     1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5, 5e-6, 2e-6, 1e-6],
    dtype=np.float64,
)


def make_aer_grids() -> Tuple[np.ndarray, np.ndarray]:
    """Return (aer_table, aer_plot).

    aer_table : (22,) float64 - annual exceedance rate [yr^-1] from 10 down to
                1e-6. Nodes rarer than 1e-3 are masked to NaN: the fitted curve
                does not reach them, and a filled value there would
                read as an estimate.
    aer_plot  : (361,) float64 - dense log-decade grid from 10 down to 1e-3.
    """
    aer_table = _AER_TABLE.copy()
    aer_table[13:] = np.nan     # beyond the fitted span; see the docstring

    # Match the v1 sub-decade fill: 1/90 in log10, seven decades wide, trim to >=1e-3.
    d = 1 / 90
    v = 10 ** np.arange(1, -d, -d)
    chunks = [v]
    x = 10.0
    for _ in range(6):
        chunks.append(v[1:] / x)
        x *= 10.0
    aer_plot = np.concatenate(chunks)
    aer_plot = np.flip(aer_plot)
    aer_plot = aer_plot[270:]
    return aer_table, aer_plot


def fit_gpd_ensemble(
    boot_matrix:     np.ndarray,
    threshold:       float,
    aer_plot:        np.ndarray,
    lambda_mu:       float,
    shape_clip_low:  float,
    shape_clip_high: float,
    fit_method:      str = "mle",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit GPD per bootstrap column, evaluate at the GPD-relevant aer_plot mask.

    Parameters
    ----------
    boot_matrix : (n_pot, n_sims) float64
        Descending-sorted bootstrap realizations above the threshold.
    threshold : float
        GPD location parameter μ (held fixed; the QDO-optimized threshold).
    aer_plot : (n_aer_plot,) float64
        Dense plotting AER grid.
    lambda_mu : float
        Exceedance rate above μ, λ_μ (events / yr).
    shape_clip_low, shape_clip_high : float
        Luceño-style admissible bounds for the GPD shape parameter.

    Returns
    -------
    ensemble       : (n_sims, n_aer_plot) float64; NaN where AER >= lambda_mu
                     (outside the GPD-valid band) or where a fit failed.
    gpd_mean       : (n_aer_gpd,) float64 mean across realizations
    gpd_median     : (n_aer_gpd,) float64 median across realizations
    gpd_cl10       : (n_aer_gpd,) float64 10th-percentile bound
    gpd_cl90       : (n_aer_gpd,) float64 90th-percentile bound
    aer_gpd_mask   : (n_aer_plot,) bool - True where aer_plot < lambda_mu
    """
    n_pot, n_sims = boot_matrix.shape
    n_aer         = aer_plot.size

    aer_gpd_mask  = aer_plot < lambda_mu
    aer_gpd       = aer_plot[aer_gpd_mask]
    quantiles_gpd = 1.0 - aer_plot / lambda_mu  # only valid where mask is True

    ensemble = np.full((n_sims, n_aer), np.nan, dtype=np.float64)
    # Shared fit: ξ clipped to [shape_clip_low, shape_clip_high] and σ refit
    # when ξ is clipped - identical to the QDO objective's model. All columns
    # are fitted in ONE call (looped in C++ for "mle" when the kernel is
    # built); a column whose fit raises stays NaN, as before.
    shape, scale, ok = fit_gpd_clipped_columns(
        boot_matrix, threshold, shape_clip_low, shape_clip_high,
        method=fit_method)
    if np.any(ok):
        # One broadcast ppf call. genpareto.ppf is elementwise, so row j is
        # bit-identical to genpareto.ppf(quantiles_gpd, shape[j], ...).
        ensemble[ok, :] = genpareto.ppf(quantiles_gpd[None, :],
                                        shape[ok, None], loc=threshold,
                                        scale=scale[ok, None])

    sub = ensemble[:, aer_gpd_mask]
    if np.all(ok) and not np.isnan(sub).any():
        # Every realization fitted and none produced a NaN: the NaN-aware
        # reductions reduce to their plain forms, which give the same values
        # (same summation order, same order statistics) without the per-column
        # Python loop the NaN-aware median and percentile run.
        gpd_mean = np.mean(sub, axis=0)
        gpd_med  = np.median(sub, axis=0)
        gpd_cl90 = np.percentile(sub, 90, axis=0)
        gpd_cl10 = np.percentile(sub, 10, axis=0)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            gpd_mean = np.nanmean(sub,       axis=0)
            gpd_med  = np.nanmedian(sub,     axis=0)
            gpd_cl90 = np.nanpercentile(sub, 90, axis=0)
            gpd_cl10 = np.nanpercentile(sub, 10, axis=0)


    return ensemble, gpd_mean, gpd_med, gpd_cl10, gpd_cl90, aer_gpd_mask


def fit_gpd_initial(
    exceedances:     np.ndarray,
    threshold:       float,
    aer_plot:        np.ndarray,
    lambda_mu:       float,
    shape_clip_low:  float,
    shape_clip_high: float,
    fit_method:      str = "mle",
) -> Tuple[np.ndarray, float, float]:
    """Hazard curve from ONE GPD fitted to the observed exceedances.

    The INITIAL fit: a single GPD fitted to the exceedances as observed, before
    any resampling. It depends only on the data and the selected location, so
    it is deterministic - unlike the across-realization mean it does not move
    with the random seed or the number of realizations.

    Always computed and exported so it can be compared against the published
    curve; published itself only when ``best_estimate = "initial"``. Note it is
    computed from the OBSERVED sample while the confidence limits are the
    spread over RESAMPLES, so nothing in that construction forces it to lie
    inside its own interval.

    Returns
    -------
    (curve, shape, scale)
        ``curve`` is evaluated where ``aer_plot < lambda_mu``; ``shape`` and
        ``scale`` are the fitted GPD parameters, reported for diagnostics.
    """
    mask = aer_plot < lambda_mu
    shape, _loc, scale = fit_gpd_clipped(
        exceedances, threshold, shape_clip_low, shape_clip_high,
        method=fit_method)
    curve = genpareto.ppf(1.0 - aer_plot[mask] / lambda_mu, shape,
                          loc=threshold, scale=scale)
    return curve, float(shape), float(scale)


def assemble_hazard_curve(
    aer_gpd:      np.ndarray,
    gpd_be:       np.ndarray,
    gpd_cl10:     np.ndarray,
    gpd_cl90:     np.ndarray,
    aer_below_th: np.ndarray,
    pot_below_th: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Splice the GPD tail and empirical bulk into a single hazard curve.

    Empirical-bulk uncertainty is taken as zero (CL10 = CL90 = best estimate)
    per the v1 convention.
    """
    aer  = np.concatenate([aer_gpd,  aer_below_th])
    be   = np.concatenate([gpd_be,   pot_below_th])
    cl10 = np.concatenate([gpd_cl10, pot_below_th])
    cl90 = np.concatenate([gpd_cl90, pot_below_th])
    return aer, be, cl10, cl90


def interpolate_to_table(
    aer_table: np.ndarray,
    hc_aer:    np.ndarray,
    hc_be:     np.ndarray,
    hc_cl10:   np.ndarray,
    hc_cl90:   np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate the merged hazard curve onto the 22-node reporting grid.

    Interpolation is in log10(AER) space, where hazard curves are close to
    linear. Nodes the source curve cannot cover (NaN slots in ``aer_table``)
    stay NaN rather than being filled.
    """
    log_src  = np.log10(hc_aer)
    valid    = ~np.isnan(aer_table)
    log_tbl  = np.log10(aer_table[valid])

    out_be   = np.full_like(aer_table, np.nan)
    out_cl10 = np.full_like(aer_table, np.nan)
    out_cl90 = np.full_like(aer_table, np.nan)

    out_be  [valid] = np.interp(log_tbl, log_src, hc_be)
    out_cl10[valid] = np.interp(log_tbl, log_src, hc_cl10)
    out_cl90[valid] = np.interp(log_tbl, log_src, hc_cl90)

    return out_be, out_cl10, out_cl90
