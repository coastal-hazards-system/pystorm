"""gpd_fit - the single GPD fitting primitive shared across PST.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Both the QDO location search (``sampling/gpd_threshold.py``) and the hazard
ensemble (``hazard/curve.py``) fit a Generalized Pareto distribution to
threshold exceedances. Centralizing that fit here guarantees they score and
predict with the *same* model.

The fit holds the location at the threshold (``floc``) and clips the shape ξ to
the admissible band. Two estimators are offered:

  "mle" (default) - maximum likelihood, computed by the Grimshaw-style
      profile of ``gpd_profile``. Reparameterizing by t = ξ/σ makes the GPD
      support condition the plain interval t > -1/max(excess), so the search
      cannot step outside the region where the likelihood is defined; a direct
      search on (ξ, σ) can, and when it does it stalls at a plausible-looking
      point that is not the maximum. When clipping bites, σ is refit with ξ
      held fixed, so the returned (ξ, σ) pair is a genuine constrained MLE
      rather than a clipped ξ paired with the stale σ.
  "mom"           - method of moments. From the excess mean m and variance v
      above ``floc``:  ξ = ½(1 − m²/v),  σ = m(1 − ξ); ξ is then clipped and σ
      recomputed at the clipped ξ. More robust for small samples / heavy
      quantization (no optimizer), at some efficiency cost.

      VARIANCE CONVENTION. v is the BESSEL-CORRECTED sample variance, divisor
      n − 1 (``ddof=1``). This is the Hosking-Wallis moment estimator, not the
      literal plug-in method of moments, which equates the population moments
      to the EMPIRICAL ones and so divides by n. The two differ by a term that
      is small but not zero: writing A = m²/v_n for the plug-in ratio,

          ξ̂(ddof=1) − ξ̂(ddof=0) = A / (2n) ≈ (1 − 2ξ) / (2n),

      i.e. this convention shifts ξ̂ UPWARD, by about 0.018 at n = 33 and
      0.0009 at n = 165, between one and ten percent of the estimator's own
      standard deviation. It is retained because that direction partly offsets
      the estimator's much larger downward shape bias (−0.10 to −0.26 over the
      same range), so the plug-in form would be slightly worse on the
      delivered level, not better. It is written down because "method of
      moments" is ordinarily read as the plug-in form, and a reader checking
      this fit against a textbook or another implementation needs to know
      which of the two is on the page.

      ξ̂ < ½ ALWAYS, whatever the sample: m and v are positive, so ½(1 − m²/v)
      cannot reach ½. The estimator therefore cannot represent a tail with an
      infinite variance, and its steadiness under resampling is partly that
      restriction rather than precision. See ``FIT_METHODS`` for the domain
      each estimator needs.
  "lmom"          - L-moments, equivalently probability-weighted moments. The
      TWO-parameter form, with the lower bound held at ``floc``: for POT that
      bound is known by construction, and estimating it instead (the
      three-parameter form, from τ₃) both wastes information and can return a
      bound below the threshold the exceedances were selected with. From the
      first two sample L-moments of the excesses, with τ = ℓ₂/ℓ₁,

          ξ = 2 − 1/τ,      σ = ℓ₁(1 − ξ).

      Closed form, so it cannot fail to converge, and its sampling variance is
      lower than the MLE's at the sample sizes POT leaves. It needs a finite
      MEAN (ξ < 1), a weaker requirement than MoM's finite variance (ξ < ½).
      It yields no likelihood, so no likelihood ratio, no information
      criterion, and no profile interval.

NOTATION WARNING, because the two conventions collide on the symbol ξ. In the
Hosking / L-moment literature the parameters are (ξ, α, κ) = (LOCATION, scale,
SHAPE); here, as in Coles and ``scipy.stats.genpareto``, ξ is the SHAPE and
κ = −ξ. Translating an L-moment routine literally therefore yields a
sign-flipped shape that stays entirely plausible while inverting the tail. The
test suite pins the sign against a known heavy-tailed sample.

Public API
----------
  fit_gpd_clipped(data, floc, shape_clip_low, shape_clip_high, method="mle")
      -> (shape, loc, scale)
  fit_gpd_clipped_columns(matrix, floc, shape_clip_low, shape_clip_high,
                          method="mle") -> (shape, scale, ok)
      ``fit_gpd_clipped`` on every column of a 2-D matrix (the bootstrap
      ensemble), in one call.
  fit_gpd_clipped_thresholds(values, thresholds, shape_clip_low,
                             shape_clip_high, method="mle") -> (shape, scale, ok)
      ``fit_gpd_clipped(values[values > th], th, ...)`` for every candidate
      location th (the QDO scan), in one call.

C++ PATH. For method "mle" all three run in the ``_pst`` kernel when it is
built (``solver.gpd_kernel()``) and return the same numbers as the Python
code here, which remains the fallback; the batched forms then loop in C++.
"mom" and "lmom" are closed forms and always run in Python.
"""

from typing import Tuple

import numpy as np

from scipy.optimize import minimize_scalar

from . import solver as _solver
from .gpd_profile import (XI_EXISTENCE_FLOOR, profile_fit,
                          scale_at_fixed_shape)


def _clean_excess(data, floc: float) -> np.ndarray:
    """Excesses above ``floc``, validated identically for every estimator.

    Keep only finite, strictly positive excesses for all three estimators.
    """
    y = np.asarray(data, dtype=np.float64).ravel() - float(floc)
    y = y[np.isfinite(y) & (y > 0.0)]
    if y.size < 2:
        raise ValueError(
            f"need at least 2 finite exceedances strictly above the location "
            f"{float(floc):g}; got {y.size}")
    return y


#: The estimators this module implements. ONE list, so registering a new
#: one cannot leave a second copy behind that silently refuses it.
FIT_METHODS = ("mle", "mom", "lmom")


def _validate_fit_method(method: str) -> None:
    """Raise unless ``method`` is an implemented estimator."""
    if method not in FIT_METHODS:
        raise ValueError(
            "fit_method must be one of "
            + ", ".join(repr(m) for m in FIT_METHODS)
            + f"; got {method!r}")


def _sample_lmoments(excess: np.ndarray) -> Tuple[float, float]:
    """First two UNBIASED sample L-moments of ``excess``, via PWM.

    The estimator is defined on the ASCENDING order statistics, so the input
    is sorted here rather than trusted: PST carries its exceedances in
    DESCENDING order, and feeding that ordering straight in silently returns
    a negative ℓ₂ and hence a nonsense shape.
    """
    x = np.sort(np.asarray(excess, dtype=np.float64).ravel())
    n = x.size
    j = np.arange(1, n + 1, dtype=np.float64)
    b0 = float(x.mean())
    b1 = float(np.sum(((j - 1.0) / (n - 1.0)) * x) / n)
    return b0, 2.0 * b1 - b0


def fit_gpd_clipped(
    data,
    floc:            float,
    shape_clip_low:  float,
    shape_clip_high: float,
    method:          str = "mle",
) -> Tuple[float, float, float]:
    """Fit a GPD with fixed location and clipped shape; "mle" (default) or "mom".

    Parameters
    ----------
    data : array_like
        Exceedances (all strictly greater than ``floc``).
    floc : float
        Fixed GPD location (the threshold / μ).
    shape_clip_low, shape_clip_high : float
        Admissible bounds for the GPD shape ξ.
    method : {"mle", "mom", "lmom"}
        Estimator. "mle" = maximum likelihood with constrained σ-refit when ξ is
        clipped; "mom" = method of moments (closed form from the excess
        mean/variance); "lmom" = two-parameter L-moments with the lower bound
        held at ``floc``. For both closed forms ξ is clipped and σ is
        recomputed at the clipped ξ.

    Returns
    -------
    (shape, loc, scale) : tuple of float
        ``shape`` is the clipped ξ; ``loc == floc``; ``scale`` is σ.

    Raises
    ------
    Exception
        "mle": propagates a failure of the profile fit (fewer than three usable
        exceedances) so the caller can skip the sample. The constrained σ-refit
        cannot fail: it is a bracketed root find on a monotone function.
        "mom": raises ValueError if the excess variance is non-positive
        (degenerate sample).
    """
    _validate_fit_method(method)

    if method == "lmom":
        excess = _clean_excess(data, floc)
        l1, l2 = _sample_lmoments(excess)
        if not (l1 > 0.0 and l2 > 0.0):
            raise ValueError(
                f"L-moment GPD fit needs positive L-moments; got "
                f"l1={l1:.4g}, l2={l2:.4g}")
        tau = l2 / l1
        c = 2.0 - 1.0 / tau                              # ξ = 2 − 1/τ
        c = max(min(c, shape_clip_high), shape_clip_low)  # clip
        scale = l1 * (1.0 - c)                            # σ = ℓ₁(1 − ξ)
        if not (scale > 0.0):
            raise ValueError(
                f"L-moment GPD fit gave a non-positive scale ({scale:.4g})")
        return float(c), float(floc), float(max(scale, 1e-12))

    if method == "mom":
        excess = _clean_excess(data, floc)
        m = float(np.mean(excess))
        v = float(np.var(excess, ddof=1)) if excess.size > 1 else 0.0
        if not (v > 0.0 and m > 0.0):
            raise ValueError("MoM GPD fit needs positive excess mean and variance")
        c = 0.5 * (1.0 - m * m / v)                       # ξ = ½(1 − m²/v)
        c = max(min(c, shape_clip_high), shape_clip_low)  # clip
        scale = m * (1.0 - c)                             # σ = m(1 − ξ)
        return c, float(floc), max(scale, 1e-12)

    kernel = _solver.gpd_kernel()
    if kernel is not None:
        c, scale = kernel.gpd_fit_mle_clipped(
            np.ascontiguousarray(data, dtype=np.float64).ravel(), float(floc),
            float(shape_clip_low), float(shape_clip_high))
        return float(c), float(floc), float(scale)

    excess = _clean_excess(data, floc)
    c, scale = profile_fit(excess)
    if shape_clip_low <= c <= shape_clip_high:
        # The unconstrained maximum already satisfies the constraint, so it is
        # the constrained maximum too. Nothing to solve.
        return float(c), float(floc), float(max(scale, 1e-12))

    # OTHERWISE SOLVE THE CONSTRAINED PROBLEM, rather than clipping the
    # unconstrained answer and refitting the scale under it. Clipping assumes
    # the profile is monotone between the unconstrained optimum and the bound,
    # so the best admissible shape must be the bound itself. That is usually
    # true and is not guaranteed, and where it fails the reported fit is not
    # the constrained maximum: measured against a bounded search it lost in
    # 94 of 200 samples at n = 10, and still lost occasionally at n = 30 and
    # n = 100 by as much as 43 in negative log-likelihood. The profile at
    # fixed shape is one dimension, so maximizing it over the admissible
    # interval directly costs little and removes the assumption.
    lo = float(max(shape_clip_low, XI_EXISTENCE_FLOOR))
    hi = float(shape_clip_high)
    if not (lo < hi):
        s_edge = scale_at_fixed_shape(excess, lo)
        return float(lo), float(floc), float(max(s_edge, 1e-12))

    def _profile_nll(xi: float) -> float:
        sg = scale_at_fixed_shape(excess, xi)
        if not (sg > 0.0):
            return np.inf
        z = 1.0 + xi * excess / sg
        if np.any(z <= 0.0):
            return np.inf
        n = excess.size
        if abs(xi) < 1.0e-12:
            return float(n * np.log(sg) + excess.sum() / sg)
        return float(n * np.log(sg) + (1.0 + 1.0 / xi) * np.log(z).sum())

    # Coarse sweep then refinement, and the ENDPOINTS are evaluated explicitly
    # because a constrained optimum very often sits exactly on one of them.
    grid = np.linspace(lo, hi, 129)
    vals = np.array([_profile_nll(x) for x in grid])
    j = int(np.argmin(vals))
    best_c, best_f = float(grid[j]), float(vals[j])
    a = float(grid[max(j - 1, 0)])
    b = float(grid[min(j + 1, grid.size - 1)])
    if a < b:
        r = minimize_scalar(_profile_nll, bounds=(a, b), method="bounded",
                            options={"xatol": 1.0e-10})
        if np.isfinite(r.fun) and r.fun < best_f:
            best_c, best_f = float(r.x), float(r.fun)
    return (float(best_c), float(floc),
            float(max(scale_at_fixed_shape(excess, best_c), 1e-12)))


#  Batched fits: one call per ensemble, one call per QDO scan
def fit_gpd_clipped_columns(
    matrix,
    floc:            float,
    shape_clip_low:  float,
    shape_clip_high: float,
    method:          str = "mle",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``fit_gpd_clipped`` on every column of ``matrix`` at location ``floc``.

    Returns
    -------
    (shape, scale, ok) : three (n_cols,) arrays
        ``ok[j]`` is False where ``fit_gpd_clipped`` raises for column j; its
        shape and scale are then NaN. Where it is True the pair equals
        ``fit_gpd_clipped(matrix[:, j], ...)`` exactly.
    """
    _validate_fit_method(method)
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError(f"matrix must be 2-D; got shape {m.shape}")
    kernel = _solver.gpd_kernel()
    if method == "mle" and kernel is not None:
        shape, scale, status = kernel.gpd_fit_mle_clipped_columns(
            np.ascontiguousarray(m), float(floc), float(shape_clip_low),
            float(shape_clip_high), 1)
        return shape, scale, status == 0
    n_cols = m.shape[1]
    shape = np.full(n_cols, np.nan)
    scale = np.full(n_cols, np.nan)
    ok = np.zeros(n_cols, dtype=bool)
    for j in range(n_cols):
        try:
            c, _loc, sc = fit_gpd_clipped(m[:, j], floc, shape_clip_low,
                                          shape_clip_high, method=method)
        except Exception:
            continue
        shape[j], scale[j], ok[j] = c, sc, True
    return shape, scale, ok


def fit_gpd_clipped_thresholds(
    values,
    thresholds,
    shape_clip_low:  float,
    shape_clip_high: float,
    method:          str = "mle",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``fit_gpd_clipped(values[values > th], th, ...)`` for each ``th``.

    Returns (shape, scale, ok) as ``fit_gpd_clipped_columns``, one entry per
    threshold.
    """
    _validate_fit_method(method)
    v = np.asarray(values, dtype=np.float64).ravel()
    th = np.asarray(thresholds, dtype=np.float64).ravel()
    kernel = _solver.gpd_kernel()
    if method == "mle" and kernel is not None:
        shape, scale, status = kernel.gpd_fit_mle_clipped_thresholds(
            np.ascontiguousarray(v), np.ascontiguousarray(th),
            float(shape_clip_low), float(shape_clip_high), 1)
        return shape, scale, status == 0
    shape = np.full(th.size, np.nan)
    scale = np.full(th.size, np.nan)
    ok = np.zeros(th.size, dtype=bool)
    for i, t in enumerate(th):
        try:
            c, _loc, sc = fit_gpd_clipped(v[v > t], t, shape_clip_low,
                                          shape_clip_high, method=method)
        except Exception:
            continue
        shape[i], scale[i], ok[i] = c, sc, True
    return shape, scale, ok
