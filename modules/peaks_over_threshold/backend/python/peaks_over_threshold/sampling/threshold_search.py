"""Select the highest threshold that meets the target event rate.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>
"""

from dataclasses import dataclass
from typing      import Optional

import numpy as np

from ..segmentation import segment_hydrograph, segment_peak_gap
from ..solver       import (
    CPP_KERNEL_AVAILABLE,
    find_threshold_for_target_cpp,
)


_SECONDS_PER_YEAR = 365.25 * 86400.0


@dataclass
class ThresholdSearchResult:
    threshold:        float
    peak_indices:     np.ndarray         # int64
    converged:        bool
    iterations:       int
    events_per_year:  float
    final_percentile: float
    used_cpp_kernel:  bool


class IterativeThresholdSearch:
    """Threshold-search dispatcher (C++ kernel preferred, Python fallback)."""

    def __init__(
        self,
        interevent_sec:         float,
        method:                 str,
        target_events_per_year: float,
        tolerance:              float = 0.25,
        start_percentile:       float = 75.0,
        step_size:              float = 0.01,
        max_iter:               Optional[int] = None,
        use_cpp:                bool = True,
        record_length_years:    Optional[float] = None,
    ) -> None:
        if method not in ("hydrograph", "peak_gap"):
            raise ValueError(
                f"method must be 'hydrograph' or 'peak_gap'; got {method!r}"
            )
        self.interevent_sec         = float(interevent_sec)
        self.method                 = method
        self.target_events_per_year = float(target_events_per_year)
        self.tolerance              = float(tolerance)
        self.start_percentile       = float(start_percentile)
        self.step_size              = float(step_size)
        self.max_iter               = max_iter
        # > 0 overrides the time-span duration with an effective record length.
        self.record_length_years    = record_length_years
        self.use_cpp                = use_cpp and CPP_KERNEL_AVAILABLE


    def run(self, values: np.ndarray, times_sec: np.ndarray) -> ThresholdSearchResult:
        v = np.ascontiguousarray(values,    dtype=np.float64).ravel()
        t = np.ascontiguousarray(times_sec, dtype=np.float64).ravel()
        if v.size != t.size:
            raise ValueError("values and times_sec must have the same length")
        if v.size < 2:
            raise ValueError("need at least two samples")
        if not (np.isfinite(v).all() and np.isfinite(t).all()):
            raise ValueError("samples and times must be finite")
        params = (self.interevent_sec, self.target_events_per_year, self.tolerance,
                  self.start_percentile, self.step_size, self.record_length_years or 0)
        if (not np.isfinite(params).all() or min(params[:2]) <= 0 or self.tolerance < 0
                or not 0 <= self.start_percentile < 100 or params[-1] < 0
                or self.step_size <= 0 or 100 + self.step_size == 100):
            raise ValueError("invalid threshold search settings")
        if not np.all(np.diff(t) >= 0):
            raise ValueError("times_sec must be sorted ascending")

        max_iter = self.max_iter
        if max_iter is None:
            max_iter = int(np.ceil((100.0 - self.start_percentile) / self.step_size))
        if not isinstance(max_iter, (int, np.integer)) or not 0 < max_iter <= 2147483647:
            raise ValueError("max_iter must be a positive 32-bit integer")

        if self.use_cpp:
            r = find_threshold_for_target_cpp(
                values                 = v,
                times_sec              = t,
                interevent_sec         = self.interevent_sec,
                method                 = self.method,
                target_events_per_year = self.target_events_per_year,
                tolerance              = self.tolerance,
                start_percentile       = self.start_percentile,
                step_size              = self.step_size,
                max_iter               = max_iter,
                record_length_years    = float(self.record_length_years or 0.0),
            )
            return ThresholdSearchResult(
                threshold        = float(r["threshold"]),
                peak_indices     = np.asarray(r["peak_indices"], dtype=np.int64),
                converged        = bool(r["converged"]),
                iterations       = int(r["iterations"]),
                events_per_year  = float(r["events_per_year"]),
                final_percentile = float(r["final_percentile"]),
                used_cpp_kernel  = True,
            )
        return self._run_python(v, t, max_iter)


    def _run_python(
        self,
        v:        np.ndarray,
        t:        np.ndarray,
        max_iter: int,
    ) -> ThresholdSearchResult:
        if self.record_length_years and self.record_length_years > 0.0:
            duration_years = float(self.record_length_years)   # effective record length
        else:
            duration_years = float(t[-1] - t[0]) / _SECONDS_PER_YEAR
            if duration_years <= 0.0:
                raise ValueError("time span must be positive")

        sorted_desc = np.sort(v)[::-1]
        n           = v.size
        segmenter   = (segment_hydrograph if self.method == "hydrograph"
                       else segment_peak_gap)

        # One-sided search: keep the HIGHEST-threshold state whose rate is still
        # >= target (mirrors the C++ kernel) - the most selective cut that still
        # yields the needed count, isolating the genuine extremes; the
        # orchestrator rank-trims the overshoot. We scan the full range and never
        # break early: the rate-vs-threshold curve can hump (dense low-threshold
        # exceedances merge into few events), so a low-threshold rate may dip
        # below target before the storm-level band.
        # Preserve the original grid positions for reproducible percentile ranks.
        grid = []
        pct = self.start_percentile
        for _ in range(max_iter):
            if pct >= 100:
                break
            grid.append(pct)
            pct += self.step_size

        best = ThresholdSearchResult(
            np.nan, np.empty(0, dtype=np.int64), False, 0, 0.0,
            self.start_percentile, False)
        previous = sorted_desc[0]
        for j in range(len(grid), 0, -1):
            pct = grid[j - 1]
            threshold = float(sorted_desc[int((1 - pct / 100) * (n - 1))])
            if threshold == previous:
                continue
            previous = threshold
            peaks = segmenter(v, t, np.flatnonzero(v > threshold), self.interevent_sec)
            if peaks.size <= best.peak_indices.size:
                continue
            rate = peaks.size / duration_years
            reached = rate >= self.target_events_per_year
            best = ThresholdSearchResult(
                threshold, peaks, reached and rate <= self.target_events_per_year + self.tolerance,
                j, rate, pct, False)
            if reached:
                break
        return best
