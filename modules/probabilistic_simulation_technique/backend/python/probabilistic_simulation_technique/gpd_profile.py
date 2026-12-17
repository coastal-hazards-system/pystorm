"""gpd_profile - Grimshaw-style profile MLE for the Generalized Pareto.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

WHY THIS EXISTS. A general-purpose optimizer fitting (xi, sigma) directly has
to respect the GPD support condition 1 + xi*y/sigma > 0 at every observation.
For xi < 0 that region is a curved wedge in the parameter plane, and an
optimizer that steps outside it sees an infinite objective with no gradient to
follow, so it stalls wherever it happened to land. The symptom is not an error:
it is a plausible-looking fit that is not the maximum, which is the worst
failure mode a hazard curve can have.

THE REPARAMETERIZATION (Grimshaw 1993). Substituting t = xi/sigma turns
1 + xi*y_i/sigma into 1 + t*y_i, so the support condition becomes the plain
interval t > -1/max(y). No parameter value inside the interval can violate it.
Writing S(t) = sum log(1 + t*y_i), the shape that maximizes the likelihood at
fixed t is available in closed form, xi(t) = S(t)/n, and sigma = xi/t. What
remains is a ONE-dimensional search over t with the second parameter recovered
exactly rather than searched for.

THE PENALIZED EXTENSION. Adding a Gaussian shape penalty n0*xi^2/2, which is a
weakly informative prior on the shape with precision n0 in pseudo-observation
units, replaces the closed form by a cubic,

    n0*xi^3 + n*xi - S(t) = 0.

Its derivative 3*n0*xi^2 + n is strictly positive for n0 >= 0, so the real root
is unique and Newton from the n0 = 0 root converges immediately. At n0 = 0 the
cubic degenerates to n*xi = S(t), recovering the ordinary MLE identically, so
one code path serves both and the unpenalized default is not an approximation
of itself.

NOTE ON SCOPE. ``n0`` is a function argument only. It is NOT wired to the
configuration and defaults to zero everywhere in the module, so nothing in the
production path is penalized. The calibration that would justify a non-zero
value is not settled: the fitted shapes on the current roster are driven by
where the location lands, so the center such a penalty should shrink toward is
not yet established.

Public API
----------
  profile_fit(excess, n0=0.0)          -> (xi, sigma)
  scale_at_fixed_shape(excess, xi)     -> sigma

C++ PATH. Both functions run in the ``_pst`` kernel (``PSTGpdFit.hpp``) when
it is built, and fall back to the Python below otherwise. The kernel is a
port, not a second estimator: it resolves the same C runtime functions NumPy
uses, sums in NumPy's pairwise order and reproduces scipy's bounded Brent and
brentq, so it returns the same (xi, sigma) to the last bit on the samples the
module tests draw. Its one structural difference is speed: the 2,400-point
grid is screened with a fast logarithm of bounded error, and only the points
that could hold the minimum are evaluated exactly.

Reference
---------
Grimshaw, S.D. (1993) Computing maximum likelihood estimates for the
generalized Pareto distribution. Technometrics 35(2), 185-191.
"""

from typing import Tuple

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from . import solver as _solver

__all__ = ["profile_fit", "scale_at_fixed_shape", "XI_EXISTENCE_FLOOR"]

#: Below this shape NO maximum likelihood estimate EXISTS. As the fitted
#: upper endpoint sigma/|xi| approaches the largest observation the density
#: there diverges and the likelihood is unbounded, so a search that keeps
#: descending returns a boundary sequence, not an optimum: for y = (1,2,3)
#: it will happily report xi = -9.3 with the endpoint pinned at 3.0, and
#: report a lower negative log-likelihood the further it goes. The search
#: is therefore confined to the closure of the region where the estimate
#: exists, and a fit sitting exactly on this floor is a REPORT that the
#: unconstrained problem has no solution, not a fitted shape.
XI_EXISTENCE_FLOOR = -1.0

_TINY = 1.0e-12


#  Inner solve: the shape at a given t
def _shape_at(S, n: int, n0: float):
    """Root of n0*xi^3 + n*xi - S = 0; equals S/n when n0 is zero.

    Vectorized over S so the whole search grid is solved in one pass. The
    function is strictly increasing in xi, so the root is unique and Newton
    started from the unpenalized root cannot leave for another branch.
    """
    xi = np.asarray(S, dtype=np.float64) / n
    if n0 <= 0.0:
        return xi
    for _ in range(60):
        step = ((n0 * xi ** 3 + n * xi - S)
                / (3.0 * n0 * xi ** 2 + n))
        xi = xi - step
        if np.all(np.abs(step) < 1.0e-14):
            break
    return xi


#  The profile fit
def profile_fit(excess, n0: float = 0.0) -> Tuple[float, float]:
    """Maximum-likelihood (xi, sigma) for excesses over a fixed location.

    Runs in the C++ kernel when available (identical numbers), else in
    ``_profile_fit_python``. Parameters, return and errors are documented
    there.
    """
    kernel = _solver.gpd_kernel()
    if kernel is not None:
        y = np.ascontiguousarray(excess, dtype=np.float64).ravel()
        xi, sigma = kernel.gpd_profile_fit(y, float(n0))
        return float(xi), float(sigma)
    return _profile_fit_python(excess, n0)


def _profile_fit_python(excess, n0: float = 0.0) -> Tuple[float, float]:
    """Maximum-likelihood (xi, sigma) for excesses over a fixed location.

    Parameters
    ----------
    excess : array_like
        Strictly positive exceedances, i.e. peaks with the threshold already
        subtracted. Non-finite and non-positive values are dropped.
    n0 : float
        Precision of the Gaussian shape penalty n0*xi^2/2, in
        pseudo-observations. Zero, the default, is the ordinary MLE.

    Returns
    -------
    (xi, sigma) : tuple of float
        The shape in the Coles/scipy convention (positive is heavy tailed)
        and the scale. Both are finite and sigma is strictly positive.

    Raises
    ------
    ValueError
        Fewer than three usable exceedances.
    """
    y = np.asarray(excess, dtype=np.float64).ravel()
    y = y[np.isfinite(y) & (y > 0.0)]
    n = int(y.size)
    if n < 3:
        raise ValueError(f"need at least 3 positive exceedances, got {n}")
    y_max = float(y.max())
    y_mean = float(y.mean())

    def objective(t):
        """Negative profile log-likelihood; +inf outside the support."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        out = np.full(t.shape, np.inf)
        ok = (t > -1.0 / y_max + _TINY) & (np.abs(t) > 1.0e-10)
        if not np.any(ok):
            return out
        tt = t[ok]
        S = np.log1p(np.outer(tt, y)).sum(axis=1)
        xi = _shape_at(S, n, n0)
        sigma = xi / tt
        val = np.full(tt.shape, np.inf)
        good = (np.isfinite(xi) & np.isfinite(sigma) & (sigma > 0.0)
                & (np.abs(xi) > _TINY))
        val[good] = (n * np.log(sigma[good])
                     + (1.0 + 1.0 / xi[good]) * S[good]
                     + 0.5 * n0 * xi[good] ** 2)
        out[ok] = val
        return out

    # The exponential limit xi -> 0 is a legitimate optimum, not a
    # singularity to be avoided: its likelihood is finite and it must compete
    # on equal terms, because t = 0 is excluded from the search above.
    f_exponential = n * np.log(y_mean) + n

    # the search domain
    # NEGATIVE branch. Bounded below by EXISTENCE, not by the support: xi(t)
    # = S(t)/n falls without limit as t approaches -1/max(y), and below
    # XI_EXISTENCE_FLOOR the likelihood is unbounded, so any point there is a
    # boundary sequence rather than a maximum. The floor is converted into a
    # bound on t by solving S(t) = n * XI_EXISTENCE_FLOOR, which is a
    # bracketed solve on a strictly increasing function.
    def _S(x):
        return float(np.log1p(x * y).sum())

    t_support = -1.0 / y_max
    t_floor = t_support * (1.0 - 1.0e-12)
    target = n * XI_EXISTENCE_FLOOR
    if _S(t_floor) < target:
        try:
            t_floor = brentq(lambda x: _S(x) - target,
                             t_support * (1.0 - 1.0e-12), -1.0e-15,
                             xtol=1.0e-18, rtol=1.0e-15, maxiter=300)
        except (ValueError, RuntimeError):
            pass
    # Spaced to CONCENTRATE AT THAT BOUND, which is where a strongly bounded
    # tail puts its optimum. Spacing geometrically in |t| instead crowds the
    # points near zero and steps over the optimum entirely below about
    # xi = -0.5, producing a silently wrong fit rather than a failure.
    grid = 1200
    v = np.geomspace(1.0e-12, 1.0, grid)
    t_negative = t_floor * (1.0 - v)

    # Heavy tails can place the optimum above 8 / mean(y). Double the
    # upper endpoint until the grid minimum is interior.
    t_top = 8.0 / y_mean
    for _ in range(60):
        probe = np.geomspace(1.0e-8, t_top, 64)
        if np.argmin(objective(probe)) < probe.size - 1:
            break
        t_top *= 4.0
    t_positive = np.geomspace(1.0e-8, t_top, grid)

    t = np.concatenate([t_negative[t_negative < -1.0e-12], t_positive])

    f = objective(t)
    k = int(np.argmin(f))
    best_t, best_f = float(t[k]), float(f[k])

    # Refine inside the bracketing interval the grid identified.
    lo = float(t[max(k - 1, 0)])
    hi = float(t[min(k + 1, t.size - 1)])
    if lo < hi:
        r = minimize_scalar(lambda x: float(objective(np.array([x]))[0]),
                            bounds=(lo, hi), method="bounded",
                            options={"xatol": 1.0e-12})
        if np.isfinite(r.fun) and r.fun < best_f:
            best_t, best_f = float(r.x), float(r.fun)

    if (not np.isfinite(best_f)) or f_exponential < best_f:
        return 0.0, y_mean

    S = float(np.log1p(best_t * y).sum())
    xi = float(_shape_at(np.array([S]), n, n0)[0])
    sigma = float(xi / best_t)
    if not (np.isfinite(xi) and np.isfinite(sigma) and sigma > 0.0):
        return 0.0, y_mean
    return xi, sigma


#  Constrained scale, for a shape held fixed
def scale_at_fixed_shape(excess, xi: float) -> float:
    """The MLE of sigma with the shape pinned at ``xi``.

    Runs in the C++ kernel when available (identical numbers), else in
    ``_scale_at_fixed_shape_python``, which documents the method.
    """
    kernel = _solver.gpd_kernel()
    if kernel is not None:
        y = np.ascontiguousarray(excess, dtype=np.float64).ravel()
        return float(kernel.gpd_scale_at_fixed_shape(y, float(xi)))
    return _scale_at_fixed_shape_python(excess, xi)


def _scale_at_fixed_shape_python(excess, xi: float) -> float:
    """The MLE of sigma with the shape pinned at ``xi``.

    Used when the shape has been clipped to an admissible bound: the returned
    pair is then a genuine CONSTRAINED maximum rather than a clipped shape
    carrying the scale from the unconstrained fit.

    NOTE ON WHY THIS IS NOT THE PROFILE IDENTITY. It is tempting to reuse
    xi(t) = S(t)/n from ``profile_fit`` and solve it for t at the clipped
    shape. That is a DIFFERENT condition: the identity is the shape that
    maximizes the likelihood at fixed t, whereas what is needed here is the
    scale that maximizes it at fixed shape. The two agree only at the
    unconstrained optimum, which is precisely the point the clip has moved
    away from, so reusing the identity returns a scale that is close enough
    to look right and is not the constrained maximum. It is solved directly
    instead, as a bounded one-dimensional minimization of the negative log
    likelihood in log sigma, with the lower bound set by the support: for a
    negative shape the fitted upper endpoint sigma/|xi| must clear the
    largest observed excess.
    """
    y = np.asarray(excess, dtype=np.float64).ravel()
    y = y[np.isfinite(y) & (y > 0.0)]
    n = int(y.size)
    if n < 1:
        raise ValueError("no positive exceedances")
    y_max = float(y.max())
    y_mean = float(y.mean())
    if abs(xi) < 1.0e-10:
        return y_mean                      # exponential: sigma = mean excess

    def nll(log_sigma: float) -> float:
        sigma = np.exp(log_sigma)
        z = 1.0 + xi * y / sigma
        if np.any(z <= _TINY):
            return np.inf
        return float(n * log_sigma + (1.0 + 1.0 / xi) * np.log(z).sum())

    lo = (abs(xi) * y_max * (1.0 + 1.0e-12) if xi < 0.0
          else 1.0e-8 * max(y_mean, _TINY))
    hi = max(10.0 * y_max, 100.0 * y_mean, 10.0 * lo)
    r = minimize_scalar(nll, bounds=(np.log(lo), np.log(hi)),
                        method="bounded", options={"xatol": 1.0e-13})
    if r.success and np.isfinite(r.fun):
        sigma = float(np.exp(r.x))
        if np.isfinite(sigma) and sigma > 0.0:
            return sigma
    return max(y_mean * (1.0 - xi), _TINY)
