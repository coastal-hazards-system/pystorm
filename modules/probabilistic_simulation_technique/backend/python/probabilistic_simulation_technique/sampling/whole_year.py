"""whole_year - whole-year (block) resampling design of the full bootstrap.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

The default whole-year design preserves clustering within each sampled
year and allows both peak counts and exposure to vary. The fixed-count
design holds the event rate constant.

  1. the record is cut into the calendar years of its span, each carrying
     its peaks and its effective exposure (valid samples x dt, in years);
     a year with no valid data is a gap year: it is kept as a block with no
     peaks and no exposure, so drawing it adds nothing to either;
  2. a replicate draws as many years as the span holds, with replacement;
     its peaks are the union of the drawn years' peaks (each smoothed with
     the production kernel, the same local order-statistic spacing and
     truncation as the fixed-count design) and its record length is the sum
     of the drawn years' exposures;
  3. the count, the rate n*/T*, the Weibull AERs, the empirical bulk, the
     QDO location and the GPD fit are all recomputed per replicate.

Peaks inside one year stay together, so within-year clustering is carried;
the count varies from replicate to replicate as the annual counts do.

Replicates differ in size, so the loop is the "ragged" form of the
fixed-count loop: ``replicates_ragged_python`` (the reference, calling
``replicates_python`` per replicate) and ``replicates_ragged_cpp`` (the
``_pst`` kernel, ``full_bootstrap_replicates_ragged``), held to each other by
the tests. The same ragged loop evaluates the plug-in curve and the
jackknife samples that the bias-corrected intervals need.

Public API
----------
  YearBlocks                         the record cut into calendar years
  year_blocks(values_pot, years_pot, year_coverage)
  generate_whole_year(gen, values_pot, blocks, n_rep) -> (columns, lengths)
  weibull_aer(n, record_length)      the production plotting positions
  run_replicates_ragged(columns, lengths, qdo_kw, aer_plot, eval_aer, ...)
  jackknife_samples(values_pot, record_length, design, blocks=None)
"""

from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import truncnorm

from .. import solver as _solver
from .full_bootstrap import (STATUS_NO_LOCATION, ReplicateSet, _FIT_CODE,
                             _SEL_CODE, _TIE_CODE, _WEIGHT_CODE,
                             replicates_python)

#: Resampling designs of the full bootstrap.
RESAMPLING_DESIGNS = ("fixed_count", "whole_year")


@dataclass(frozen=True)
class YearBlocks:
    """The record cut into the calendar years of its span.

    years      : (Y,) calendar years, ascending, every year of the span
    coverage   : (Y,) effective exposure of each year, in years (0 = gap year)
    peak_index : Y index arrays into the descending-sorted peak sample
    """
    years:      np.ndarray
    coverage:   np.ndarray
    peak_index: Tuple[np.ndarray, ...]

    @property
    def record_length(self) -> float:
        return float(np.sum(self.coverage))

    @property
    def n_gap_years(self) -> int:
        return int(np.sum(self.coverage <= 0.0))

    @property
    def counts(self) -> np.ndarray:
        return np.array([ix.size for ix in self.peak_index], dtype=np.int64)


def year_blocks(values_pot, years_pot, year_coverage: Mapping[int, float]
                ) -> YearBlocks:
    """Cut a descending-sorted peak sample into calendar-year blocks.

    ``years_pot`` gives the calendar year of each entry of ``values_pot``.
    ``year_coverage`` maps calendar year -> effective exposure in years; the
    span runs from its first to its last year, and a year of the span absent
    from the mapping is a gap year (exposure 0). A peak dated in a year with
    no exposure, or outside the span, is an error: it would be an event
    observed while nothing was recorded.
    """
    v = np.asarray(values_pot, dtype=np.float64)
    y = np.asarray(years_pot).astype(np.int64)
    if v.shape != y.shape:
        raise ValueError(f"values_pot ({v.size}) and years_pot ({y.size}) "
                         "must have the same length")
    if not year_coverage:
        raise ValueError("year_coverage is empty")
    cov = {int(k): float(c) for k, c in year_coverage.items()}
    if any((not np.isfinite(c)) or c < 0.0 for c in cov.values()):
        raise ValueError("year_coverage values must be finite and >= 0")
    years = np.arange(min(cov), max(cov) + 1, dtype=np.int64)
    coverage = np.array([cov.get(int(t), 0.0) for t in years])
    pos = {int(t): i for i, t in enumerate(years)}
    bad = sorted({int(t) for t in y if int(t) not in pos
                  or coverage[pos[int(t)]] <= 0.0})
    if bad:
        raise ValueError(
            f"peaks dated in years with no recorded exposure: {bad[:10]}. "
            "The per-year coverage must come from the series the peaks were "
            "extracted from.")
    slot = np.array([pos[int(t)] for t in y], dtype=np.int64)
    index = tuple(np.flatnonzero(slot == i) for i in range(years.size))
    return YearBlocks(years=years, coverage=coverage, peak_index=index)


def weibull_aer(n: int, record_length: float) -> np.ndarray:
    """Weibull plotting-position AERs of n peaks over ``record_length`` years.

    The same expression ``pipeline.compute_pst`` uses (Step 2), so a
    replicate's AERs are the ones its curve would be published with.
    """
    lam = n / record_length
    return (np.arange(1, n + 1) / (n + 1)) * lam


def _truncated_normal(rng, lo: float, hi: float, size: int) -> np.ndarray:
    """Standard normal truncated to [lo, hi], by rejection (as the C++ kernel).

    Same distribution as ``scipy.stats.truncnorm(lo, hi)``; rejection is
    used because it is an order of magnitude faster at the sizes a
    whole-year ensemble needs. Falls back to ``truncnorm`` when the
    acceptance probability is too small for rejection to be practical.
    """
    from scipy.special import ndtr
    acc = float(ndtr(hi) - ndtr(lo))
    if acc < 0.05:
        return truncnorm.rvs(lo, hi, size=size, random_state=rng)
    out = np.empty(size)
    filled = 0
    while filled < size:
        need = size - filled
        z = rng.standard_normal(int(need / acc * 1.1) + 16)
        z = z[(z >= lo) & (z <= hi)][:need]
        out[filled:filled + z.size] = z
        filled += z.size
    return out


def generate_whole_year(gen, values_pot, blocks: YearBlocks, n_rep: int
                        ) -> Tuple[List[np.ndarray], np.ndarray]:
    """Draw ``n_rep`` whole-year replicates with the generator's kernel.

    ``gen`` is the run's ``BootstrapGenerator`` (its random stream, kernel
    family and truncation). Each replicate draws Y years with replacement
    (Y = the span, gap years included), gathers their peaks, perturbs each
    by the production kernel (bandwidth = the observed sample's local
    order-statistic spacing, as in the fixed-count design) and sorts the
    result descending. Returns the replicate columns and their record
    lengths (sum of the drawn years' exposures).
    """
    pot = np.asarray(values_pot, dtype=np.float64)
    if pot.ndim != 1 or not np.isfinite(pot).all():
        raise ValueError("values_pot must be a finite vector")
    if pot.size != sum(ix.size for ix in blocks.peak_index):
        raise ValueError("values_pot must match the peak count in year blocks")
    if not np.all(np.diff(pot) <= 0):
        raise ValueError("values_pot must be sorted in descending order")
    rng = gen._rng
    delta = np.append(np.diff(pot), 0.0)      # the kernel's negated spacing
    lo, hi = gen.truncation
    Y = blocks.years.size
    n_rep = int(n_rep)
    # Draw order: every replicate's years first, then one kernel variate per
    # gathered peak, replicate after replicate.
    draws = rng.integers(low=0, high=Y, size=(n_rep, Y))
    lengths = np.array([float(np.sum(blocks.coverage[yi])) for yi in draws])
    idx_all = [np.concatenate([blocks.peak_index[i] for i in yi])
               for yi in draws]
    total = int(sum(ix.size for ix in idx_all))
    if gen.distribution is None or total == 0:
        z_all = np.zeros(total)
    elif gen.distribution == "gaussian":
        z_all = _truncated_normal(rng, lo, hi, total)
    else:
        z_all = rng.uniform(low=lo, high=hi, size=total)
    cols: List[np.ndarray] = []
    at = 0
    for idx in idx_all:
        z = z_all[at:at + idx.size]
        at += idx.size
        col = pot[idx] if gen.distribution is None else pot[idx] + delta[idx] * z
        cols.append(np.ascontiguousarray(np.sort(col)[::-1]))
    return cols, lengths


#  Ragged replicate loop (replicates of different sizes)
def _replicate_lengths(columns, lengths):
    """Require one exposure per replicate before pairing peaks and years."""
    values = np.asarray(lengths, dtype=np.float64)
    if values.shape != (len(columns),):
        raise ValueError("expected one record length per replicate")
    return np.ascontiguousarray(values)


def replicates_ragged_python(columns: Sequence[np.ndarray], lengths,
                             qdo_kw: dict, aer_plot, eval_aer,
                             endpoint_fraction: float = 0.40) -> ReplicateSet:
    """Reference: ``replicates_python`` on each replicate with its own n, T.

    A replicate with fewer than two peaks (or no exposure) has no location to
    search for and is recorded as STATUS_NO_LOCATION.
    """
    lengths = _replicate_lengths(columns, lengths)
    n_rep = len(columns)
    n_eval = np.asarray(eval_aer).size
    curves = np.full((n_rep, n_eval), np.nan)
    mu = np.full(n_rep, np.nan)
    xi = np.full(n_rep, np.nan)
    sigma = np.full(n_rep, np.nan)
    n_exc = np.zeros(n_rep, dtype=np.int64)
    status = np.zeros(n_rep, dtype=np.uint8)
    for j, col in enumerate(columns):
        n = int(np.asarray(col).size)
        T = float(lengths[j])
        if n < 2 or not (T > 0.0):
            status[j] = STATUS_NO_LOCATION
            continue
        aer = weibull_aer(n, T)
        r = replicates_python(np.asarray(col, dtype=np.float64)[:, None], aer,
                              n / T, T, qdo_kw, aer_plot, eval_aer, endpoint_fraction)
        curves[j], mu[j], n_exc[j] = r.curves[0], r.mu[0], r.n_exc[0]
        xi[j], sigma[j], status[j] = r.xi[0], r.sigma[0], r.status[0]
    return ReplicateSet(curves, mu, n_exc, xi, sigma, status, "python",
                        n_peaks=np.array([np.asarray(c).size for c in columns],
                                         dtype=np.int64),
                        record_length=lengths.copy())


def ragged_cpp_supported(qdo_kw: dict) -> bool:
    """True when the kernel carries the ragged loop and these settings."""
    k = _solver.full_bootstrap_kernel()
    return (k is not None and hasattr(k, "full_bootstrap_replicates_ragged")
            and qdo_kw["selection"] in _SEL_CODE
            and qdo_kw["fit_method"] in _FIT_CODE)


def replicates_ragged_cpp(columns: Sequence[np.ndarray], lengths,
                          qdo_kw: dict, aer_plot, eval_aer,
                          n_threads: int = 1, endpoint_fraction: float = 0.40) -> ReplicateSet:
    """The same loop in the ``_pst`` kernel (``full_bootstrap_replicates_ragged``).

    The AERs and their log10 are computed here with NumPy, replicate by
    replicate, exactly as the reference computes them, and handed to the
    kernel; everything after that is the fixed-count kernel's
    ``run_replicate``.
    """
    kernel = _solver.full_bootstrap_kernel()
    if kernel is None or not hasattr(kernel, "full_bootstrap_replicates_ragged"):
        raise RuntimeError("the _pst kernel with the ragged full-bootstrap "
                           "loop is not built; use the Python reference")
    if qdo_kw["selection"] not in _SEL_CODE:
        raise ValueError(f"the kernel implements selection 'wmse' and "
                         f"'stability'; got {qdo_kw['selection']!r}")
    lengths = _replicate_lengths(columns, lengths)
    sizes = np.array([np.asarray(c).size for c in columns], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    vals, aers = [], []
    for c, n, T in zip(columns, sizes, lengths):
        vals.append(np.asarray(c, dtype=np.float64))
        aers.append(weibull_aer(int(n), float(T)) if (n > 0 and T > 0)
                    else np.ones(int(n)))
    v = np.ascontiguousarray(np.concatenate(vals) if vals else np.empty(0))
    a = np.ascontiguousarray(np.concatenate(aers) if aers else np.empty(0))
    # Replicates with no exposure carry no peaks a fit could use; give them a
    # positive placeholder length so the kernel's argument check passes, and
    # record them as no-location below (the reference does the same).
    safe_T = np.where(lengths > 0.0, lengths, 1.0)
    aer_plot = np.ascontiguousarray(aer_plot, dtype=np.float64)
    gate = qdo_kw["stability_gate"]
    curves, mu, n_exc, xi, sigma, status = kernel.full_bootstrap_replicates_ragged(
        v, a, np.ascontiguousarray(np.log10(a)), offsets,
        np.ascontiguousarray(safe_T), aer_plot,
        np.ascontiguousarray(np.log10(aer_plot)),
        np.ascontiguousarray(np.log10(np.asarray(eval_aer, dtype=np.float64))),
        float(qdo_kw["min_percentile"]), float(qdo_kw["max_percentile"]),
        int(qdo_kw["n_candidates"]), int(qdo_kw["min_exceedances"]),
        float(qdo_kw["shape_clip_low"]), float(qdo_kw["shape_clip_high"]),
        _SEL_CODE[qdo_kw["selection"]], _TIE_CODE[qdo_kw["tiebreak"]],
        int(qdo_kw["stability_window"]), float(qdo_kw["stab_tol"]),
        float(qdo_kw["tol"]), _FIT_CODE[qdo_kw["fit_method"]],
        _WEIGHT_CODE[qdo_kw["wmse_weight"]],
        float("nan") if gate is None else float(gate), int(n_threads), float(endpoint_fraction))
    dead = ~(lengths > 0.0)
    if dead.any():
        status = status.copy()
        status[dead] = STATUS_NO_LOCATION
        curves[dead] = np.nan
        mu[dead] = np.nan
        n_exc[dead] = 0
        xi[dead] = np.nan
        sigma[dead] = np.nan
    return ReplicateSet(curves, mu, n_exc, xi, sigma, status, "cpp",
                        n_peaks=sizes, record_length=lengths.copy())


def run_replicates_ragged(columns, lengths, qdo_kw: dict, aer_plot, eval_aer,
                          engine: str = "auto", n_threads: int = 1,
                          endpoint_fraction: float = 0.40
                          ) -> ReplicateSet:
    """Dispatch the ragged loop: the kernel when it covers the settings."""
    if engine not in ("auto", "cpp", "python"):
        raise ValueError(f"engine must be 'auto', 'cpp' or 'python'; got {engine!r}")
    use_cpp = engine == "cpp" or (engine == "auto" and ragged_cpp_supported(qdo_kw))
    if use_cpp:
        return replicates_ragged_cpp(columns, lengths, qdo_kw, aer_plot,
                                     eval_aer, n_threads=n_threads,
                                     endpoint_fraction=endpoint_fraction)
    return replicates_ragged_python(columns, lengths, qdo_kw, aer_plot, eval_aer,
                                    endpoint_fraction=endpoint_fraction)


def jackknife_samples(values_pot, record_length: float, design: str,
                      blocks: Optional[YearBlocks] = None
                      ) -> Tuple[List[np.ndarray], np.ndarray]:
    """Delete-one samples matching the resampling unit, for the BCa acceleration.

    "fixed_count": leave one PEAK out; the record length is scaled by
    (n - 1) / n so the rate stays n_pot / T, as the fixed-count bootstrap
    holds it. "whole_year": leave one calendar YEAR out (its peaks and its
    exposure). The samples are unsmoothed and evaluated by the same ragged
    loop as the replicates.
    """
    v = np.asarray(values_pot, dtype=np.float64)
    T = float(record_length)
    if design == "fixed_count":
        n = v.size
        keep = np.ones(n, dtype=bool)
        cols, lens = [], np.full(n, T * (n - 1) / n)
        for i in range(n):
            keep[i] = False
            cols.append(np.ascontiguousarray(v[keep]))
            keep[i] = True
        return cols, lens
    if design == "whole_year":
        if blocks is None:
            raise ValueError("the whole-year jackknife needs the year blocks")
        Y = blocks.years.size
        slot = np.empty(v.size, dtype=np.int64)
        for i, ix in enumerate(blocks.peak_index):
            slot[ix] = i
        cols = [np.ascontiguousarray(v[slot != i]) for i in range(Y)]
        lens = np.array([float(np.sum(np.delete(blocks.coverage, i)))
                         for i in range(Y)])
        return cols, lens
    raise ValueError(f"design must be one of {RESAMPLING_DESIGNS}; got {design!r}")
