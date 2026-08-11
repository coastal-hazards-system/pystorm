"""diagnostics - Ljung-Box, record-length, epoch-datum, and published-trend checks.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Engine contract: arrays/frames in, plain results out. No I/O, no plotting.

Implements Steps 9-10 of the NOAA CO-OPS 053 (Zervas 2009) trend procedure:
residual whiteness beyond AR(1) (Ljung-Box on the quasi-differenced residuals),
the 30-year record floor (shorter records alias the 18.61-yr nodal cycle into
the slope), the epoch-datum zero-mean check, and the overlap comparison against
a published trend. All checks REPORT; none of them alters the fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing      import Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

# 18.61-yr lunar nodal cycle: Zervas (2009) requires >= 30 yr so the cycle
# averages out of the fitted slope instead of aliasing into it.
MIN_RECORD_YEARS = 30.0


@dataclass
class LjungBoxResult:
    """Ljung-Box portmanteau test on a (possibly gapped) monthly residual series."""
    q:      float     # Q statistic
    pvalue: float     # chi2 tail probability, df = lags
    lags:   int       # number of autocorrelation lags pooled
    n:      int       # residuals entering the test


def ljung_box(
    resid:        np.ndarray,
    serial_month: np.ndarray,
    lags:         int = 12,
) -> LjungBoxResult:
    """Month-aligned Ljung-Box test for residual structure beyond AR(1).

    Autocorrelations are computed only over pairs exactly ``k`` calendar months
    apart (via the serial month number), so record gaps cannot masquerade as
    correlation. Apply to the QUASI-DIFFERENCED residuals; a small p-value
    means AR(1) did not capture the error structure - revisit the QC step for
    undetected level shifts before trusting the confidence interval.

    Returns
    -------
    LjungBoxResult
        Q, p-value (chi2, df = lags), lags used, and the sample size.
    """
    e = np.asarray(resid, dtype=np.float64)
    s = np.asarray(serial_month, dtype=np.int64)
    if e.size != s.size:
        raise ValueError("resid and serial_month must be the same length")
    n = e.size
    if n <= lags + 1:
        raise ValueError(f"need more than lags+1={lags + 1} residuals, got {n}")

    den = float(np.dot(e, e))
    pos = {int(m): i for i, m in enumerate(s)}       # serial month -> row
    q = 0.0
    for k in range(1, lags + 1):
        num = 0.0
        for m, i in pos.items():
            j = pos.get(m - k)
            if j is not None:
                num += e[i] * e[j]
        r_k = num / den if den > 0 else 0.0
        q += r_k * r_k / (n - k)
    q *= n * (n + 2)
    return LjungBoxResult(q=float(q), pvalue=float(stats.chi2.sf(q, lags)),
                          lags=lags, n=n)


def record_span_years(monthly: pd.DataFrame) -> float:
    """Span (yr) of the complete months entering the fit; compare to MIN_RECORD_YEARS."""
    t = monthly.loc[monthly["complete"], "t"]
    return float(t.max() - t.min()) if len(t) else 0.0


def epoch_mean(
    monthly:    pd.DataFrame,
    ntde_start: float,
    ntde_end:   float,
) -> Tuple[float, int]:
    """Mean of the complete monthly means inside the NTDE (end year inclusive).

    A series truly on the epoch datum has mean ~ 0 here (Zervas 2009, Step 9).

    Returns
    -------
    mean : float   NaN when the epoch window holds no complete months
    n    : int     complete months inside the window
    """
    m = monthly.loc[monthly["complete"]]
    win = m[(m["t"] >= float(ntde_start)) & (m["t"] < float(ntde_end) + 1.0)]
    if len(win) == 0:
        return float("nan"), 0
    return float(win["mean"].mean()), int(len(win))


def trends_overlap(
    slope_mm:        float,
    ci_halfwidth_mm: float,
    published_mm:    float,
    published_err_mm: Optional[float],
) -> bool:
    """True when our 95% CI overlaps the published trend's 95% CI (Step 10).

    A missing published error is treated as a point value (overlap means the
    published trend falls inside our CI).
    """
    lo, hi = slope_mm - ci_halfwidth_mm, slope_mm + ci_halfwidth_mm
    err = float(published_err_mm or 0.0)
    return (published_mm - err) <= hi and (published_mm + err) >= lo
