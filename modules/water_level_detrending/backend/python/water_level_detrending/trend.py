"""trend - seasonal-plus-trend regression with Cochrane-Orcutt AR(1) GLS.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Engine contract: DataFrame in, dataclass out. No I/O, no plotting.

Implements Steps 3-8 of the NOAA CO-OPS 053 (Zervas 2009) trend procedure on a
monthly-mean table (see ``monthly.monthly_means``):

  y_i = b*tau_i + sum_j m_j*D_ij [+ level-shift dummies] + eps_i

with tau centered time, D_ij the 12 calendar-month indicators (no separate
intercept - the monthly constants absorb the level and the mean seasonal cycle,
preserving datum invariance), and eps AR(1). The fit is OLS first (b_ols), then
Cochrane-Orcutt: quasi-difference over CONSECUTIVE month pairs only, refit,
re-estimate rho on the original-unit residuals, iterate to convergence. The
confidence interval comes from the converged GLS normal equations with
df = N* - p (N* = quasi-differenced rows, p = regression columns).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing      import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .monthly import month_index

# Practical AR(1) bound - |rho| at the boundary breaks quasi-differencing.
_RHO_CLIP = 0.99


@dataclass
class SeasonalTrendFit:
    """Converged CO-OPS 053 trend fit for one station record.

    Slopes are in value-units per year (m/yr for metric NOAA inputs); the
    ``*_mm`` convenience fields assume meters and report mm/yr.
    """
    slope:            float               # b-hat, converged GLS (units/yr)
    slope_ols:        float               # b-hat from the plain OLS pass
    se:               float               # se(b-hat) from the converged GLS fit
    ci_halfwidth:     float               # t_{0.975, df} * se
    dof:              int                 # N* - p
    rho:              float               # converged lag-1 residual autocorrelation
    rho_first:        float               # rho after the OLS pass (pre-iteration)
    iterations:       int                 # Cochrane-Orcutt passes run
    converged:        bool                # |delta rho| < tol within max_iter
    n_months:         int                 # months entering the fit (N)
    n_star:           int                 # consecutive quasi-differenced pairs (N*)
    t_center:         float               # tau origin: mean decimal year of the fit
    span_years:       float               # t_max - t_min of the fitted months
    monthly_constants: np.ndarray = field(default=None)  # m_j  [12] (units)
    shift_coeffs:     np.ndarray = field(default=None)   # level-shift dummies (units)
    residuals:        np.ndarray = field(default=None)   # original-unit residuals [N]
    quasi_residuals:  np.ndarray = field(default=None)   # GLS residuals [N*]
    quasi_month_index: np.ndarray = field(default=None)  # serial month of each starred row [N*]
    se_ols:           float = float("nan")   # se(b-hat) from the OLS pass
    se_ratio:         float = float("nan")   # se_gls / se_ols (achieved)
    se_ratio_theory:  float = float("nan")   # sqrt((1+rho)/(1-rho)) (expected)

    @property
    def slope_mm(self) -> float:
        """Trend in mm/yr, VALID ONLY when the fitted series is in meters.

        The fit carries no unit metadata, so this is a convenience for the
        metric case. For a series in other units, convert from ``slope``
        (which is always per year in the series' own units) instead.
        """
        return self.slope * 1000.0

    @property
    def ci_halfwidth_mm(self) -> float:
        """95% CI half-width in mm/yr, VALID ONLY for a metric series (see slope_mm)."""
        return self.ci_halfwidth * 1000.0

    @property
    def ci(self) -> Tuple[float, float]:
        """95% confidence interval on the slope (units/yr)."""
        return (self.slope - self.ci_halfwidth, self.slope + self.ci_halfwidth)


def _design_matrix(
    t:            np.ndarray,
    months:       np.ndarray,
    t_center:     float,
    shift_masks:  Sequence[np.ndarray],
) -> np.ndarray:
    """N x (13 + n_shifts) design: centered time, 12 month dummies, level shifts."""
    n = t.size
    p = 13 + len(shift_masks)
    X = np.zeros((n, p))
    X[:, 0] = t - t_center
    for j in range(12):
        X[:, 1 + j] = (months == j + 1).astype(float)
    for k, mask in enumerate(shift_masks):
        X[:, 13 + k] = mask.astype(float)
    return X


def _ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares coefficients via lstsq (rank-tolerant)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def _lag1_rho(resid: np.ndarray, consecutive: np.ndarray) -> float:
    """Lag-1 autocorrelation over CONSECUTIVE month pairs only.

    ``consecutive[i]`` is True when row ``i`` follows row ``i-1`` by exactly one
    calendar month; pairs spanning a gap are excluded so missing months do not
    corrupt the estimate. The denominator runs over the lagged members of the
    same pairs (a regression of e_i on e_{i-1}), so a gapped record does not
    bias rho toward zero; on a complete record this reduces to the classic
    sum(e_i*e_{i-1}) / sum(e_i^2).
    """
    idx = np.flatnonzero(consecutive)
    if idx.size == 0:
        return 0.0
    den = float(np.dot(resid[idx - 1], resid[idx - 1]))
    if den == 0.0:
        return 0.0
    num = float(np.dot(resid[idx], resid[idx - 1]))
    return float(np.clip(num / den, -_RHO_CLIP, _RHO_CLIP))


def fit_seasonal_trend(
    monthly:      pd.DataFrame,
    level_shifts: Optional[Sequence] = None,
    ar_tol:       float = 1e-4,
    ar_max_iter:  int = 25,
) -> SeasonalTrendFit:
    """Fit the CO-OPS 053 seasonal-plus-trend model with AR(1) GLS errors.

    Parameters
    ----------
    monthly : DataFrame
        Output of ``monthly_means``; only rows with ``complete == True`` enter
        the fit. Needs columns ``year, month, t, mean, complete``.
    level_shifts : sequence of datetime-like, optional
        Confirmed step discontinuities (gauge relocation, datum shift). Each
        adds an indicator column 1(t < shift) - CO-OPS 053 eq. (6), where the
        step function is 1 before the shift and 0 after - so the step is
        absorbed by a dummy instead of biasing the slope. The fitted
        coefficient is the pre-shift level relative to the post-shift one.
    ar_tol : float
        Cochrane-Orcutt convergence tolerance on |delta rho|.
    ar_max_iter : int
        Maximum Cochrane-Orcutt passes (2-4 typically suffice).

    Returns
    -------
    SeasonalTrendFit
        Converged slope, GLS confidence interval, AR(1) diagnostics, and the
        residual series needed by the Ljung-Box check.
    """
    m = monthly.loc[monthly["complete"]].reset_index(drop=True)
    n = len(m)
    if n < 24:
        raise ValueError(
            f"need at least 24 complete months to fit trend + seasonal cycle; got {n}")

    t       = m["t"].to_numpy(dtype=np.float64)
    y       = m["mean"].to_numpy(dtype=np.float64)
    months  = m["month"].to_numpy(dtype=np.int64)
    serial  = month_index(m)
    if np.unique(months).size < 12:
        raise ValueError("record does not cover all 12 calendar months; the "
                         "seasonal constants are unidentifiable")

    shifts = [pd.Timestamp(s) for s in (level_shifts or [])]
    shift_masks = []
    for s in shifts:
        t_shift = s.year + (s.dayofyear - 1) / 365.25
        # CO-OPS 053 eq. (6): f_i is 1 BEFORE the shift and 0 after, so the
        # fitted coefficient d carries the report's sign convention (the
        # pre-shift level relative to the post-shift one). Using the
        # complement would fit identically - the two differ by a constant,
        # which the monthly constants absorb - but would flip d's sign.
        mask = t < t_shift
        if mask.all() or not mask.any():
            raise ValueError(f"level shift {s.date()} lies outside the fitted record")
        shift_masks.append(mask)

    t_center = float(np.mean(t))
    X = _design_matrix(t, months, t_center, shift_masks)
    p = X.shape[1]

    # Consecutive-pair mask: row i follows row i-1 by exactly one month.
    consecutive = np.zeros(n, dtype=bool)
    consecutive[1:] = np.diff(serial) == 1
    n_star = int(consecutive.sum())
    if n_star <= p:
        raise ValueError(
            f"only {n_star} consecutive month pairs for {p} regression columns; "
            "the record is too fragmented for the AR(1) GLS fit")

    # ── Step 5: OLS pass ────────────────────────────────────────────────────
    beta_ols  = _ols(X, y)
    resid_ols = y - X @ beta_ols
    sigma2_ols = float(resid_ols @ resid_ols) / (n - p)
    XtX_inv    = np.linalg.pinv(X.T @ X)
    se_ols     = float(np.sqrt(sigma2_ols * XtX_inv[0, 0]))

    # ── Step 6: lag-1 autocorrelation over consecutive pairs ────────────────
    rho_first = _lag1_rho(resid_ols, consecutive)

    # ── Step 7: Cochrane-Orcutt iteration ───────────────────────────────────
    idx  = np.flatnonzero(consecutive)
    rho  = rho_first
    beta = beta_ols
    converged  = False
    iterations = 0
    for iterations in range(1, ar_max_iter + 1):
        ys = y[idx] - rho * y[idx - 1]
        Xs = X[idx] - rho * X[idx - 1]
        beta = _ols(Xs, ys)
        resid = y - X @ beta                        # original units, full record
        rho_new = _lag1_rho(resid, consecutive)
        if abs(rho_new - rho) < ar_tol:
            rho = rho_new
            converged = True
            break
        rho = rho_new

    # ── Step 8: GLS standard error and residuals at the converged rho ───────
    ys = y[idx] - rho * y[idx - 1]
    Xs = X[idx] - rho * X[idx - 1]
    beta = _ols(Xs, ys)
    resid_star = ys - Xs @ beta
    resid_full = y - X @ beta
    dof     = n_star - p
    sigma2  = float(resid_star @ resid_star) / dof
    XstXs_inv = np.linalg.pinv(Xs.T @ Xs)
    se      = float(np.sqrt(sigma2 * XstXs_inv[0, 0]))
    ci_half = float(stats.t.ppf(0.975, dof) * se)

    ratio_theory = float(np.sqrt((1 + rho) / (1 - rho))) if abs(rho) < 1 else float("inf")

    return SeasonalTrendFit(
        slope             = float(beta[0]),
        slope_ols         = float(beta_ols[0]),
        se                = se,
        ci_halfwidth      = ci_half,
        dof               = dof,
        rho               = rho,
        rho_first         = rho_first,
        iterations        = iterations,
        converged         = converged,
        n_months          = n,
        n_star            = n_star,
        t_center          = t_center,
        span_years        = float(t.max() - t.min()),
        monthly_constants = beta[1:13].copy(),
        shift_coeffs      = beta[13:].copy(),
        residuals         = resid_full,
        quasi_residuals   = resid_star,
        quasi_month_index = serial[idx],
        se_ols            = se_ols,
        se_ratio          = se / se_ols if se_ols > 0 else float("nan"),
        se_ratio_theory   = ratio_theory,
    )
