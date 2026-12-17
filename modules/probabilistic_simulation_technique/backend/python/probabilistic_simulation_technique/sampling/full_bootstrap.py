"""full_bootstrap - the record's full sampling uncertainty (bootstrap scope "full").

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

The tail interval conditions on the observed threshold, so its empirical
bulk has zero width. The full bootstrap repeats the analysis for each draw:

  1. resample calendar years or a fixed number of peaks;
  2. compute Weibull AERs from the replicate count and exposure;
  3. re-run the QDO location search with the production settings;
  4. fit the GPD above that replicate's location with the production
     estimator;
  5. assemble the replicate's hazard curve exactly as the published curve is
     assembled (empirical bulk below its location, GPD above);
  6. interpolate it in log10(AER) at the evaluation points (the 22-node table
     and the published dense grid).

CL10, CL90, CL16 and CL84 are the across-replicate percentiles at each node.

Two implementations of steps 2 to 6, held to each other by the tests:
``replicates_python`` calls the production functions themselves per replicate
(the reference), and ``replicates_cpp`` runs the same loop in the ``_pst``
kernel (``backend/engines/PSTFullBootstrap.hpp``), batched over replicates
and single-threaded by default. The kernel covers the "wmse" and "stability"
selectors; "mrl" and "gof" run the reference.

Public API
----------
  STATUS_NAMES                       replicate status code -> meaning
  BandRefusedError                   too many replicates failed
  ReplicateSet                       per-replicate outputs
  FullBand                           the summarized, ordered band + diagnostics
  qdo_settings(cfg)                  the QDO keyword arguments of production
  replicates_python(...)             reference loop
  replicates_cpp(...)                kernel loop
  run_replicates(..., engine="auto")
  summarize_full_band(...)           percentiles, failure accounting, ordering
  INTERVALS, FAILURE_RULES           the CI options
  adjusted_levels(...)               BC / BCa percentile levels per point
  acceleration(jack_curves)          BCa acceleration from the jackknife
  column_quantiles(good, levels)     linear quantile at a level per point
  bound_failure_limit()              failed fraction with no bound left (0.10)

The replicates come from the fixed-count design here and from the
whole-year design in ``whole_year.py``; the band is read off them the same
way, by percentile (default), BC or BCa, under the "refuse" or
"bound" rule for failed replicates.
"""

import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from .. import solver as _solver
from ..gpd_fit import FIT_METHODS
from ..hazard.curve import assemble_hazard_curve, fit_gpd_initial
from .gpd_threshold import select_gpd_threshold_qdo

#: Replicate status codes (shared with PSTFullBootstrap.hpp).
STATUS_OK, STATUS_NO_LOCATION, STATUS_FIT_FAILED, STATUS_NON_FINITE = 0, 1, 2, 3
STATUS_NAMES = {
    STATUS_OK:          "ok",
    STATUS_NO_LOCATION: "no admissible GPD location",
    STATUS_FIT_FAILED:  "GPD fit failed or fewer than 2 peaks above mu",
    STATUS_NON_FINITE:  "assembled curve not finite",
}

#: The percentiles published as confidence limits, and which side each is.
PERCENTILES = (10, 90, 16, 84)
_LOWER = (10, 16)

#: How the limits are read off the replicates.
#:   "percentile" (default) - the across-replicate percentiles.
#:   "bc"  - bias-corrected percentile: the percentile levels are moved by
#:           z0 = Phi^-1(share of replicates below the plug-in curve), node
#:           by node (Efron 1981).
#:   "bca" - bias-corrected and accelerated: as "bc" plus the acceleration
#:           a from the delete-one jackknife of the same estimator (Efron
#:           1987; DiCiccio and Efron 1996).
INTERVALS = ("percentile", "bc", "bca")

#: What a failed replicate does to the band.
#:   "refuse" - failed replicates are excluded and counted; above
#:            the declared limit (full_bootstrap_failure_limit) the band is
#:            refused.
#:   "bound" (PST default) - failed replicates are kept as UNKNOWN values: each limit is
#:            the worst case over every value they could have taken (a lower
#:            limit as if every failure fell below the successes, an upper
#:            limit as if every failure fell above them; about level
#:            (q - f) / (1 - f) and q / (1 - f) of the successes, f the
#:            failed fraction), so the published band contains the band of
#:            the complete ensemble whatever the failed replicates would have
#:            given. The band is refused only where that bound does not exist
#:            (f >= q for a lower limit, f >= 1 - q for an upper one: 10
#:            percent for the 80 percent CI).
FAILURE_RULES = ("refuse", "bound")

_SEL_CODE = {"wmse": 0, "stability": 1}
_TIE_CODE = {"stability": 0, "lowest_mu": 1}
_FIT_CODE = {"mle": 0, "mom": 1, "lmom": 2}
_WEIGHT_CODE = {"inv_aer": 0, "log_inv_aer": 1}


class BandRefusedError(RuntimeError):
    """More replicates failed than the declared limit allows.

    The band would be the spread of a censored ensemble (only the records on
    which QDO and the fit succeed), so it is refused rather than published.
    """


@dataclass
class ReplicateSet:
    """Per-replicate outputs of the full bootstrap.

    curves : (n_rep, n_eval) replicate curve at the evaluation AERs; NaN rows
             where the replicate failed
    mu, xi, sigma : (n_rep,) selected location and the GPD fitted above it
    n_exc  : (n_rep,) exceedances above mu
    status : (n_rep,) uint8, see ``STATUS_NAMES``
    engine : "cpp" or "python"
    n_peaks, record_length : (n_rep,) each replicate's peak count and record
             length, set by the whole-year design (None under fixed count,
             where every replicate has the record's own)
    """
    curves: np.ndarray
    mu:     np.ndarray
    n_exc:  np.ndarray
    xi:     np.ndarray
    sigma:  np.ndarray
    status: np.ndarray
    engine: str
    n_peaks:       Optional[np.ndarray] = None
    record_length: Optional[np.ndarray] = None


def qdo_settings(cfg) -> dict:
    """The keyword arguments production passes to ``select_gpd_threshold_qdo``.

    One builder for the observed sample and every replicate, so the full
    bootstrap cannot drift from the published location search.
    """
    return dict(
        min_percentile   = cfg.threshold_min_percentile,
        max_percentile   = cfg.threshold_max_percentile,
        n_candidates     = cfg.n_threshold_candidates,
        min_exceedances  = cfg.min_exceedances,
        shape_clip_low   = cfg.shape_clip_low,
        shape_clip_high  = cfg.shape_clip_high,
        selection        = cfg.gpd_selection,
        tiebreak         = cfg.gpd_tiebreak,
        stability_window = cfg.stability_window,
        stab_tol         = cfg.stability_tol,
        tol              = cfg.wmse_tolerance,
        fit_method       = cfg.gpd_fit_method,
        gof_statistic    = cfg.gof_statistic,
        gof_significance = cfg.gof_significance,
        wmse_weight      = cfg.wmse_weight,
        stability_gate   = cfg.stability_gate,
    )


def _check_matrix(matrix, weibull_aer):
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError(f"matrix must be 2-D (n_pot, n_rep); got {m.shape}")
    aer = np.asarray(weibull_aer, dtype=np.float64).ravel()
    if aer.size != m.shape[0]:
        raise ValueError(
            f"weibull_aer has {aer.size} entries for {m.shape[0]} peaks")
    return m, aer


#  Reference loop: the production functions, one replicate at a time
def _evaluate_curve(log_eval, hc_aer, hc_val, n_peaks, n_empirical, fraction):
    """Interpolate in log rate, then extend from the last empirical height."""
    if not 0 <= fraction <= 1:
        raise ValueError("endpoint_fraction must be in [0, 1]")
    xp = np.log10(hc_aer)
    result = np.interp(log_eval, xp, hc_val)
    window = min(n_empirical, round(fraction * n_peaks))
    outside = log_eval > xp[-1]
    if window >= 2 and outside.any():
        x = xp[-window:] - xp[-1]
        y = hc_val[-window:] - hc_val[-1]
        # Sum in rank order to match the C++ kernel.
        sx, sy, xx, xy = np.cumsum([x, y, x * x, x * y], axis=1)[:, -1]
        den = xx - sx * sx / window
        if den > 0:
            slope = min(0.0, (xy - sx * sy / window) / den)
            result[outside] = hc_val[-1] + slope * (log_eval[outside] - xp[-1])
    return result


def replicates_python(matrix, weibull_aer, lambda_val: float,
                      record_length: float, qdo_kw: dict, aer_plot,
                      eval_aer, endpoint_fraction: float = 0.40) -> ReplicateSet:
    """Steps 2 to 6 for every column of ``matrix``, by the production code.

    Each replicate runs ``select_gpd_threshold_qdo``, the split at its
    location, ``fit_gpd_initial`` (one GPD fitted to its exceedances),
    ``assemble_hazard_curve`` and the log10(AER) ``numpy.interp`` that
    ``interpolate_to_table`` applies, in that order. A QDO failure or a fit
    failure is recorded in ``status`` and leaves the row NaN.
    """
    m, aer = _check_matrix(matrix, weibull_aer)
    aer_plot = np.asarray(aer_plot, dtype=np.float64)
    log_eval = np.log10(np.asarray(eval_aer, dtype=np.float64))
    n_rep = m.shape[1]
    curves = np.full((n_rep, log_eval.size), np.nan)
    mu = np.full(n_rep, np.nan)
    xi = np.full(n_rep, np.nan)
    sigma = np.full(n_rep, np.nan)
    n_exc = np.zeros(n_rep, dtype=np.int64)
    status = np.zeros(n_rep, dtype=np.uint8)
    for j in range(n_rep):
        col = np.ascontiguousarray(m[:, j])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                q = select_gpd_threshold_qdo(
                    values_pot=col, weibull_aer=aer, lambda_val=lambda_val,
                    record_length=record_length, **qdo_kw)
            except (ValueError, RuntimeError):
                status[j] = STATUS_NO_LOCATION
                continue
            threshold = q.best_threshold
            mask = col > threshold
            above = col[mask]
            mu[j], n_exc[j] = threshold, above.size
            if above.size < 2:
                status[j] = STATUS_FIT_FAILED
                continue
            lambda_mu = above.size / record_length
            try:
                curve, c, s = fit_gpd_initial(
                    exceedances=above, threshold=threshold, aer_plot=aer_plot,
                    lambda_mu=lambda_mu,
                    shape_clip_low=qdo_kw["shape_clip_low"],
                    shape_clip_high=qdo_kw["shape_clip_high"],
                    fit_method=qdo_kw["fit_method"])
            except Exception:                                   # noqa: BLE001
                status[j] = STATUS_FIT_FAILED
                continue
            xi[j], sigma[j] = c, s
            aer_gpd = aer_plot[aer_plot < lambda_mu]
            hc_aer, hc_val, _, _ = assemble_hazard_curve(
                aer_gpd=aer_gpd, gpd_be=curve, gpd_cl10=curve, gpd_cl90=curve,
                aer_below_th=aer[~mask], pot_below_th=col[~mask])
            if hc_val.size == 0 or not np.all(np.isfinite(hc_val)):
                status[j] = STATUS_NON_FINITE
                continue
            curves[j] = _evaluate_curve(
                log_eval, hc_aer, hc_val, col.size, col.size - above.size, endpoint_fraction)
            if not np.isfinite(curves[j]).all():
                status[j] = STATUS_NON_FINITE
                curves[j] = np.nan
    return ReplicateSet(curves, mu, n_exc, xi, sigma, status, "python")


#  Kernel loop
def cpp_supports(qdo_kw: dict) -> bool:
    """True when the kernel is built and implements these settings.

    For "mle" the kernel calls its own port of the fit (``PSTGpdFit.hpp``),
    which ``solver.CPP_GPD_FIT_AVAILABLE`` does not switch; the GPD fit
    equivalence is tested separately (``test_gpd_cpp_equivalence.py``).
    """
    return (_solver.full_bootstrap_kernel() is not None
            and qdo_kw["selection"] in _SEL_CODE
            and qdo_kw["fit_method"] in _FIT_CODE)


def replicates_cpp(matrix, weibull_aer, record_length: float, qdo_kw: dict,
                   aer_plot, eval_aer, n_threads: int = 1,
                   endpoint_fraction: float = 0.40) -> ReplicateSet:
    """Steps 2 to 6 for every column of ``matrix``, in the ``_pst`` kernel.

    Same contract and the same numbers as ``replicates_python`` (held to
    1e-10 by the tests). ``n_threads`` defaults to 1: the coverage simulation
    parallelizes across processes, and one PST fit stays on one core.
    """
    kernel = _solver.full_bootstrap_kernel()
    if kernel is None:
        raise RuntimeError("the _pst kernel with the full-bootstrap loop is "
                           "not built; use replicates_python")
    if qdo_kw["selection"] not in _SEL_CODE:
        raise ValueError(f"the kernel implements selection 'wmse' and "
                         f"'stability'; got {qdo_kw['selection']!r}")
    if qdo_kw["fit_method"] not in FIT_METHODS:
        raise ValueError(f"unknown fit_method {qdo_kw['fit_method']!r}")
    m, aer = _check_matrix(matrix, weibull_aer)
    aer_plot = np.ascontiguousarray(aer_plot, dtype=np.float64)
    eval_aer = np.asarray(eval_aer, dtype=np.float64)
    gate = qdo_kw["stability_gate"]
    if gate is not None and not (0.0 <= float(gate) < 1.0):
        raise ValueError(f"stability_gate must lie in [0, 1) or be None; "
                         f"got {gate!r}")
    curves, mu, n_exc, xi, sigma, status = kernel.full_bootstrap_replicates(
        np.ascontiguousarray(m), np.ascontiguousarray(aer),
        np.ascontiguousarray(np.log10(aer)), aer_plot,
        np.ascontiguousarray(np.log10(aer_plot)),
        np.ascontiguousarray(np.log10(eval_aer)),
        float(record_length), float(qdo_kw["min_percentile"]),
        float(qdo_kw["max_percentile"]), int(qdo_kw["n_candidates"]),
        int(qdo_kw["min_exceedances"]), float(qdo_kw["shape_clip_low"]),
        float(qdo_kw["shape_clip_high"]), _SEL_CODE[qdo_kw["selection"]],
        _TIE_CODE[qdo_kw["tiebreak"]], int(qdo_kw["stability_window"]),
        float(qdo_kw["stab_tol"]), float(qdo_kw["tol"]),
        _FIT_CODE[qdo_kw["fit_method"]], _WEIGHT_CODE[qdo_kw["wmse_weight"]],
        float("nan") if gate is None else float(gate), int(n_threads), float(endpoint_fraction))
    return ReplicateSet(curves, mu, n_exc, xi, sigma, status, "cpp")


def run_replicates(matrix, weibull_aer, lambda_val: float,
                   record_length: float, qdo_kw: dict, aer_plot, eval_aer,
                   engine: str = "auto", n_threads: int = 1,
                   endpoint_fraction: float = 0.40) -> ReplicateSet:
    """Dispatch: the kernel when it covers the settings, else the reference.

    ``engine`` is "auto", "cpp" (refuse to fall back) or "python".
    """
    if engine not in ("auto", "cpp", "python"):
        raise ValueError(f"engine must be 'auto', 'cpp' or 'python'; got {engine!r}")
    use_cpp = engine == "cpp" or (engine == "auto" and cpp_supports(qdo_kw))
    if use_cpp:
        return replicates_cpp(matrix, weibull_aer, record_length, qdo_kw,
                              aer_plot, eval_aer, n_threads=n_threads,
                              endpoint_fraction=endpoint_fraction)
    return replicates_python(matrix, weibull_aer, lambda_val, record_length,
                             qdo_kw, aer_plot, eval_aer, endpoint_fraction=endpoint_fraction)


#  Band: percentiles, failure accounting, ordering against the BE
@dataclass
class FullBand:
    """The full-bootstrap CI and everything needed to audit it.

    ``table`` and ``plot`` hold the PUBLISHED limits, keyed by percentile
    (10, 90, 16, 84), ordered against the best estimate (BE): a lower limit
    above the BE, or an upper limit below it, is set to the BE and FLAGGED in
    ``table_flags`` / ``plot_flags``; ``table_raw`` / ``plot_raw`` keep the
    across-replicate percentiles as computed. Nothing else is altered.
    """
    table_mean: np.ndarray
    plot_mean: np.ndarray
    table_median: np.ndarray
    plot_median: np.ndarray
    table_raw:   Dict[int, np.ndarray]
    table:       Dict[int, np.ndarray]
    table_flags: Dict[int, np.ndarray]
    plot_raw:    Dict[int, np.ndarray]
    plot:        Dict[int, np.ndarray]
    plot_flags:  Dict[int, np.ndarray]
    n_replicates: int
    n_failed:     int
    failure_fraction: float
    failure_limit:    float
    failures_by_status: Dict[str, int]
    monotone_table: bool
    monotone_plot:  bool
    engine: str
    replicates: ReplicateSet = field(repr=False, default=None)
    # How the limits were read off the replicates and what failures did.
    interval:     str = "percentile"
    failure_rule: str = "refuse"
    resampling_design: str = "fixed_count"
    # "bc" / "bca" only: the plug-in curve at the evaluation points, the
    # bias-correction z0 and acceleration a there, and the jackknife.
    theta_hat:  Optional[np.ndarray] = field(repr=False, default=None)
    z0:         Optional[np.ndarray] = field(repr=False, default=None)
    accel:      Optional[np.ndarray] = field(repr=False, default=None)
    jackknife:  Optional[ReplicateSet] = field(repr=False, default=None)

    @property
    def n_crossings_table(self) -> int:
        """Node-sides of the 22-node table where a limit crossed the BE."""
        return int(sum(int(np.sum(f)) for f in self.table_flags.values()))

    def crossing_nodes(self, aer_table) -> str:
        """Readable list of the table crossings, e.g. 'CL10@1;CL16@1'."""
        out = []
        for p, f in self.table_flags.items():
            for a in np.asarray(aer_table)[f]:
                out.append(f"CL{p}@{a:g}")
        return ";".join(out)


def _ordered(raw: np.ndarray, be: np.ndarray, lower: bool):
    """Order a limit against the BE; return (published, flag)."""
    with np.errstate(invalid="ignore"):
        flag = (raw > be) if lower else (raw < be)
    flag = flag & np.isfinite(raw) & np.isfinite(be)
    return np.where(flag, be, raw), flag


def _monotone(curves: Dict[int, np.ndarray], ascending_level: bool) -> bool:
    """Every published limit moves one way along its grid (NaN skipped)."""
    for v in curves.values():
        x = v[np.isfinite(v)]
        d = np.diff(x)
        if (ascending_level and np.any(d < 0)) or \
                (not ascending_level and np.any(d > 0)):
            return False
    return True


def bound_failure_limit() -> float:
    """The failed fraction at which the "bound" rule has no bound left.

    The worst case of a lower limit at level q needs f < q, of an upper limit
    f < 1 - q; over the published limits (10, 90, 16, 84) that is 0.10.
    """
    return min(min(p, 100 - p) for p in PERCENTILES) / 100.0


def acceleration(jack_curves: np.ndarray) -> np.ndarray:
    """BCa acceleration per evaluation point from delete-one jackknife curves.

    a = sum(d^3) / (6 * (sum(d^2))^1.5), d = mean - jackknife value, over the
    jackknife samples that succeeded (rows without NaN). Zero where the
    jackknife has no spread.
    """
    J = np.asarray(jack_curves, dtype=np.float64)
    J = J[np.all(np.isfinite(J), axis=1)]
    if J.shape[0] < 3:
        raise BandRefusedError(
            f"BCa: only {J.shape[0]} delete-one jackknife samples succeeded; "
            "the acceleration cannot be estimated")
    d = J.mean(axis=0) - J
    s2 = np.sum(d * d, axis=0)
    s3 = np.sum(d * d * d, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = s3 / (6.0 * s2 ** 1.5)
    return np.where(s2 > 0.0, a, 0.0)


def adjusted_levels(good: np.ndarray, theta_hat: np.ndarray,
                    accel: Optional[np.ndarray], q: float):
    """Bias-corrected (and accelerated) level for nominal level q, per point.

    z0 = Phi^-1(p0), p0 = (#{theta* < theta_hat} + #{theta* = theta_hat}/2)/B,
    held inside [1/(2B), 1 - 1/(2B)]; the level is
    Phi(z0 + (z0 + z_q) / (1 - a (z0 + z_q))), with a = 0 for "bc".
    Returns (levels, z0).
    """
    from scipy.special import ndtr, ndtri
    B = good.shape[0]
    below = (np.sum(good < theta_hat, axis=0)
             + 0.5 * np.sum(good == theta_hat, axis=0))
    p0 = np.clip(below / B, 0.5 / B, 1.0 - 0.5 / B)
    z0 = ndtri(p0)
    zq = ndtri(q)
    num = z0 + zq
    a = np.zeros_like(z0) if accel is None else np.asarray(accel)
    den = 1.0 - a * num
    lev = np.where(den > 0.0, ndtr(z0 + num / np.where(den > 0, den, 1.0)),
                   np.where(num > 0, 1.0, 0.0))
    return lev, z0


def column_quantiles(good: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """numpy.percentile's linear quantile, column by column at its own level.

    ``levels`` is (n_eval,) in [0, 1]; column k is read at ``levels[k]``.
    """
    s = np.sort(good, axis=0)
    B = s.shape[0]
    virt = (B - 1) * np.clip(levels, 0.0, 1.0)
    lo = np.floor(virt).astype(np.int64)
    hi = np.minimum(lo + 1, B - 1)
    g = virt - lo
    cols = np.arange(s.shape[1])
    a, b = s[lo, cols], s[hi, cols]
    return a + (b - a) * g


def summarize_full_band(reps: ReplicateSet, aer_table: np.ndarray,
                        table_be: np.ndarray, plot_be: np.ndarray,
                        failure_limit: float, *, interval: str = "percentile",
                        failure_rule: str = "refuse",
                        theta_hat: Optional[np.ndarray] = None,
                        jackknife: Optional[ReplicateSet] = None,
                        resampling_design: str = "fixed_count") -> FullBand:
    """Turn the replicate curves into the published CI.

    ``reps.curves`` columns are the valid table nodes (``aer_table`` not NaN,
    in table order) followed by the published dense grid. Under the default
    rule ("refuse") failed replicates are excluded and counted, and above
    ``failure_limit`` the band is refused; under "bound" they are kept as
    unknowns and the limits are their worst case (see ``FAILURE_RULES``).
    ``interval`` "bc" needs ``theta_hat`` (the plug-in curve at the same
    points); "bca" also needs the ``jackknife`` replicate set.
    """
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {INTERVALS}; got {interval!r}")
    if failure_rule not in FAILURE_RULES:
        raise ValueError(f"failure_rule must be one of {FAILURE_RULES}; "
                         f"got {failure_rule!r}")
    status = np.asarray(reps.status)
    ok = status == STATUS_OK
    n_rep = int(status.size)
    n_failed = int(n_rep - ok.sum())
    frac = n_failed / n_rep if n_rep else 1.0
    by_status = {STATUS_NAMES[int(s)]: int(np.sum(status == s))
                 for s in np.unique(status) if int(s) != STATUS_OK}
    if failure_rule == "bound":
        failure_limit = bound_failure_limit()
        if not (frac < failure_limit) or not ok.any():
            raise BandRefusedError(
                f"full bootstrap: {n_failed} of {n_rep} replicates failed "
                f"({frac:.1%}) ({by_status}). Under the bound rule a limit at "
                f"level q exists only while the failed fraction is below q "
                f"(and below 1 - q); at {failure_limit:.0%} or more the 80 "
                "percent CI has no bound and is refused.")
    elif not (frac <= failure_limit) or not ok.any():
        raise BandRefusedError(
            f"full bootstrap: {n_failed} of {n_rep} replicates failed "
            f"({frac:.1%}), above the declared limit of {failure_limit:.0%} "
            f"({by_status}). The CI is refused rather than taken from the "
            "records on which QDO and the fit happen to succeed.")

    valid = ~np.isnan(aer_table)
    n_tbl = int(valid.sum())
    good = reps.curves[ok]
    # Summaries use successful draws before any interval adjustments.
    mean = np.mean(good, axis=0)
    table_mean = np.full(aer_table.shape, np.nan)
    table_mean[valid] = mean[:n_tbl]
    median = np.median(good, axis=0)
    table_median = np.full(aer_table.shape, np.nan)
    table_median[valid] = median[:n_tbl]
    z0 = accel = None
    if interval == "percentile" and (failure_rule == "refuse" or n_failed == 0):
        pct = np.percentile(good, PERCENTILES, axis=0)      # (4, n_eval)
    else:
        if interval != "percentile":
            if theta_hat is None:
                raise ValueError(f"interval {interval!r} needs theta_hat")
            theta_hat = np.asarray(theta_hat, dtype=np.float64)
            if interval == "bca":
                if jackknife is None:
                    raise ValueError("interval 'bca' needs the jackknife")
                accel = acceleration(jackknife.curves)
        bound = failure_rule == "bound" and n_failed > 0
        n_ok = n_rep - n_failed
        rows = []
        for p in PERCENTILES:
            q = p / 100.0
            if interval == "percentile":
                lev = np.full(good.shape[1], q)
            else:
                lev, z0 = adjusted_levels(good, theta_hat, accel, q)
            if bound:
                # numpy's linear quantile of the COMPLETE ensemble sits at
                # virtual index (n_rep - 1) q; with every failure below the
                # successes that is index (n_rep - 1) q - n_failed among
                # them, with every failure above it is (n_rep - 1) q. Lower
                # limits take the first, upper limits the second.
                virt = (n_rep - 1) * lev
                if p in _LOWER:
                    virt = virt - n_failed
                lev = virt / max(n_ok - 1, 1)
                if np.any(lev < 0.0) or np.any(lev > 1.0):
                    raise BandRefusedError(
                        f"full bootstrap: {n_failed} of {n_rep} replicates "
                        f"failed ({frac:.1%}); under the bound rule the "
                        f"{interval} level of CL{p} leaves [0, 1] at some "
                        "points, so no bound exists there and the CI is "
                        "refused.")
            rows.append(column_quantiles(good, lev))
        pct = np.vstack(rows)

    table_raw, table, table_flags = {}, {}, {}
    plot_raw, plot, plot_flags = {}, {}, {}
    for k, p in enumerate(PERCENTILES):
        lower = p in _LOWER
        t = np.full(aer_table.shape, np.nan)
        t[valid] = pct[k, :n_tbl]
        table_raw[p] = t
        table[p], table_flags[p] = _ordered(t, table_be, lower)
        pr = pct[k, n_tbl:]
        plot_raw[p] = pr
        plot[p], plot_flags[p] = _ordered(pr, plot_be, lower)

    # Table nodes run frequent to rare (level rises along the table); the
    # dense grid runs rare to frequent (level falls along it).
    return FullBand(
        table_mean=table_mean, plot_mean=mean[n_tbl:],
        table_median=table_median, plot_median=median[n_tbl:],
        table_raw=table_raw, table=table, table_flags=table_flags,
        plot_raw=plot_raw, plot=plot, plot_flags=plot_flags,
        n_replicates=n_rep, n_failed=n_failed, failure_fraction=float(frac),
        failure_limit=float(failure_limit), failures_by_status=by_status,
        monotone_table=_monotone(table, ascending_level=True),
        monotone_plot=_monotone(plot, ascending_level=False),
        engine=reps.engine, replicates=reps, interval=interval,
        failure_rule=failure_rule, resampling_design=resampling_design,
        theta_hat=theta_hat, z0=z0, accel=accel, jackknife=jackknife)


def replicate_quantiles(x: np.ndarray, ok: np.ndarray,
                        qs=(10, 50, 90)) -> Optional[Dict[int, float]]:
    """Percentiles of a replicate diagnostic (e.g. mu) over the good rows."""
    v = np.asarray(x, dtype=np.float64)[ok]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    return {int(q): float(np.percentile(v, q)) for q in qs}
