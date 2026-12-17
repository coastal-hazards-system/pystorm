"""config - pydantic models for the PST job request.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Defines the configuration surface for a single PST run. Values are validated
on construction; downstream code may assume types and ranges are honored.

Public API
----------
  BootstrapConfig            inner config block for the bootstrap stage
  PSTConfig                  top-level run request

Both models are immutable (frozen) after construction.
"""

from math import isfinite
from pathlib import Path
from typing  import Literal, Optional, Tuple

from pydantic import (BaseModel, ConfigDict, Field, field_validator,
                      model_validator)


class BootstrapConfig(BaseModel):
    """Parameters for the truncated-noise bootstrap of POT exceedances."""

    model_config = ConfigDict(frozen=True)

    # None resamples observed peaks without adding noise to break ties.
    distribution: Optional[Literal["gaussian", "uniform"]] = "gaussian"
    truncation:   Tuple[float, float]                      = (-1.0, 1.0)

    @field_validator("distribution", mode="before")
    @classmethod
    def _off_means_none(cls, v):
        """Accept None, and the strings "none"/"off", as "do not smooth"."""
        if v is None:
            return None
        if isinstance(v, str) and v.strip().lower() in ("none", "off", ""):
            return None
        return v

    @field_validator("truncation")
    @classmethod
    def _ordered_bounds(cls, v: Tuple[float, float]) -> Tuple[float, float]:
        lo, hi = v
        if not (isfinite(lo) and isfinite(hi)):
            raise ValueError("truncation bounds must be finite")
        if not (lo < hi):
            raise ValueError(f"truncation lower bound must be < upper bound; got ({lo}, {hi})")
        return v


class PlotSeriesConfig(BaseModel):
    """Per-series visibility toggles for the hazard-curve plot (all on)."""

    model_config = ConfigDict(frozen=True)

    empirical_below: bool = True   # empirical WPP below the GPD threshold
    empirical_above: bool = True   # empirical WPP above the GPD threshold
    gpd_mean:        bool = True   # GPD best-estimate (mean) curve
    gpd_cl:          bool = True   # GPD 10-90% confidence-limit band
    gpd_threshold:   bool = True   # GPD threshold cross (horizontal + vertical)
    # Ensemble summaries drawn alongside the published best estimate.
    # The MEDIAN (50% CL) is ON: its separation from the mean shows how skewed
    # the realization spread is at a given AER, which a symmetric-looking band
    # otherwise hides. Set False to suppress it.
    # The MEAN is OFF: it duplicates the published curve exactly whenever
    # best_estimate = "bootstrap_mean".
    gpd_boot_mean:   bool = False  # across-realization mean
    gpd_median: bool = True   # across-realization median (50% CL)


class PSTConfig(BaseModel):
    """Top-level PST job request.

    A run consumes a POT CSV at ``input_csv`` (column ``storm_column``) and
    writes the ensemble + hazard-curve tables to ``output_dir`` and the
    hazard-curve plot to ``plots_dir``.
    """

    # Reject misspelled launcher options before applying defaults.
    model_config = ConfigDict(frozen=True, extra="forbid")

    # I/O
    input_csv:   Path
    output_dir:  Path
    plots_dir:   Path
    # A CSV copy of each written table, for readers outside the pipeline. OFF
    # by default: Parquet carries the record length, peak count and GPD
    # location inside the file, a CSV carries none of them, and nothing in the
    # suite reads the CSV.
    write_csv:   bool = False
    storm_column: str = "value"

    # Population statistics
    # Use the explicit effective record length, then the POT footer, then
    # measure the continuous series in record_csv if it is available.
    record_length_years: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    record_csv:          Optional[Path]  = None
    record_column:       Optional[str]   = None   # None -> the value column
    record_dt_hours:     float = Field(default=1.0, gt=0, allow_inf_nan=False)
    # The continuous series the peaks were extracted from (the file the peak
    # file's footer names as source_series), used for per-year exposure in whole-year
    # resampling and for the reference-epoch keys copied into output footers.
    source_series_path:  Optional[Path]  = None
    # Accepted for compatibility. Exposure must be supplied or measured.
    events_per_year:     float = Field(default=10.0, gt=0)

    # Bootstrap / Monte Carlo
    num_simulations: int        = Field(default=1000, gt=0)
    random_seed:     Optional[int] = None
    bootstrap:       BootstrapConfig = Field(default_factory=BootstrapConfig)
    # Step 5: Bootstrap the whole hazard-curve procedure for the CI.
    # "tail" reproduces the legacy CI conditional on the observed threshold.
    bootstrap_scope: Literal["full", "tail"] = "full"
    # The "refuse" rule excludes failures and refuses the CI above this limit.
    full_bootstrap_failure_limit: float = Field(default=0.05, ge=0.0, lt=1.0)
    # Step 5: Resample calendar years, with gaps kept as gaps, so counts and
    # rates can vary. "fixed_count" holds both fixed. Whole-year resampling
    # needs peak dates and per-year exposure from record_csv or source_series_path.
    resampling_design: Literal["fixed_count", "whole_year"] = "whole_year"
    # Read limits as percentiles, bias-corrected percentiles ("bc"), or
    # bias-corrected and accelerated percentiles ("bca").
    ci_interval: Literal["percentile", "bc", "bca"] = "percentile"
    # Step 5: Treat failures as unknowns and bound each limit over their
    # possible values. The 80 percent CI is refused at 10 percent failures.
    full_bootstrap_failure_rule: Literal["refuse", "bound"] = "bound"

    # GPD location selection (Quantile Delta Optimization, QDO-WMSE)
    # Selection band = empirical PERCENTILES of the POT values (data quantiles),
    # not of the magnitude range - robust to outliers. μ is scanned/selected
    # between these. The count floor (min_exceedances) is the principled upper
    # cap; the ceiling percentile is a secondary, interpretable guardrail.
    threshold_min_percentile: float = Field(default=50.0, ge=0.0, le=100.0)
    threshold_max_percentile: float = Field(default=95.0, ge=0.0, le=100.0, validate_default=True)
    n_threshold_candidates:   int   = Field(default=50,   gt=1)
    # Fraction of the robust WMSE range accepted above the minimum score.
    wmse_tolerance:           float = Field(default=0.05, ge=0.0)
    # Rarity weight inside the WMSE score (events with AER < 1 only):
    #   "inv_aer"     (DEFAULT) w = 1/AER, the incumbent.
    #   "log_inv_aer"           w = log(1/AER); same ordering of importance,
    #                           far gentler scale, so no single order
    #                           statistic can dominate the objective.
    # The score normalizes by the weight sum, so the log base cancels.
    wmse_weight: Literal["inv_aer", "log_inv_aer"] = "inv_aer"
    # Minimum exceedances a candidate μ must retain to be selectable - guards
    # against over-fitting the sparse tail (absolute-magnitude WMSE → 0 there).
    min_exceedances:          int   = Field(default=30,   ge=1)
    # GPD-location selection method:
    #   "wmse"      (DEFAULT) - WMSE-tolerance set + tie-break (see wmse_tolerance).
    #   "stability" (opt-in)  - flat-ξ threshold-stability plateau (robust
    #                           ξ-dispersion), lower-clip guarded.
    #   "mrl"       (opt-in)  - automated mean-residual-life (Langousis 2016,
    #                           eqs 4-6): lowest in-band threshold where the
    #                           mean-excess curve goes linear.
    #   "gof"       (opt-in)  - Choulakian-Stephens failure-to-reject: lowest
    #                           in-band threshold where the GPD fit is not
    #                           rejected by the A²/W² EDF test (Langousis §2.3).
    gpd_selection:    Literal["wmse", "stability", "mrl", "gof"] = "wmse"
    # GPD fit estimator (selection + hazard ensemble):
    #   "mle"  (DEFAULT) maximum likelihood, by the Grimshaw-style profile.
    #   "mom"  method of moments; closed form, needs a finite variance (xi < 1/2).
    #   "lmom" L-moments / probability-weighted moments; closed form, needs only
    #          a finite mean (xi < 1). Lower variance than MLE at the sample
    #          sizes POT leaves, at some asymptotic efficiency cost, and it
    #          cannot fail to converge. It supplies NO likelihood, so it is
    #          unavailable to anything that needs one.
    gpd_fit_method:   Literal["mle", "mom", "lmom"] = "mle"
    # GoF-method knobs ("gof" only): EDF statistic and significance level.
    gof_statistic:    Literal["ad", "cvm"] = "ad"
    gof_significance: float = Field(default=0.05, gt=0.0, lt=1.0)
    #   gpd_tiebreak     - arbiter within the chosen set: "stability" (min robust
    #                      ξ-dispersion, ties → lowest μ) or "lowest_mu".
    #   stability_window - ± candidates for the robust (MAD) ξ-dispersion.
    #   stability_tol    - ξ-dispersion tolerance defining the stability plateau.
    gpd_tiebreak:     Literal["stability", "lowest_mu"] = "stability"
    stability_window: int   = Field(default=3, ge=1)
    stability_tol:    float = Field(default=0.02, ge=0.0)
    # Exclude dispersions above floor + (1 - gate) * (robust_max - floor).
    # Zero retains the Tukey cutoff. None disables the gate.
    stability_gate:   Optional[float] = Field(default=0.10, ge=0.0, lt=1.0)

    # Step 6: Publish the observed-record GPD fit spliced with the empirical
    # bulk. "bootstrap_mean" reproduces the earlier best estimate.
    best_estimate: Literal["initial", "bootstrap_mean"] = "initial"

    # GPD shape clipping (OFF by default)
    # Clipping concentrates estimates at the bounds and can narrow the CI.
    # None disables one side. Defaults use infinities directly because field
    # validators run only on supplied values unless validate_default is set.
    shape_clip_low:  Optional[float] = -float("inf")
    shape_clip_high: Optional[float] = float("inf")

    @field_validator("shape_clip_low", mode="before")
    @classmethod
    def _no_low_bound(cls, v):
        """None -> -inf: no lower bound on the GPD shape."""
        return -float("inf") if v is None else v

    @field_validator("shape_clip_high", mode="before")
    @classmethod
    def _no_high_bound(cls, v):
        """None -> +inf: no upper bound on the GPD shape."""
        return float("inf") if v is None else v

    @model_validator(mode="after")
    def _clip_bounds_ordered(self):
        """Reject empty or inverted shape intervals before fitting."""
        if not (self.shape_clip_low < self.shape_clip_high):
            raise ValueError(
                f"shape_clip_low ({self.shape_clip_low}) must be strictly "
                f"below shape_clip_high ({self.shape_clip_high}); the pair "
                "looks swapped. Use None on either side for no bound.")
        return self

    # Plotting
    y_axis_label: str = "Response Magnitude"
    title_tag:    str = ""                     # e.g. "8761724 (dwl)", appended to the figure title
    plot_series:  PlotSeriesConfig = Field(default_factory=PlotSeriesConfig)
    plot_threshold_diagnostics: bool = True   # render the QDO μ-selection plot

    @field_validator("threshold_max_percentile")
    @classmethod
    def _max_above_min(cls, v, info):
        lo = info.data.get("threshold_min_percentile")
        if lo is not None and not (lo < v):
            raise ValueError(
                f"threshold_max_percentile ({v}) must be > threshold_min_percentile ({lo})"
            )
        return v
