# probabilistic_simulation_technique

*Probabilistic Simulation Technique (PST) for coastal hazard curves with full-bootstrap confidence intervals.*

**PyStorm package v1.0.0**. The package version identifies the software release.
The separate `pst_method_version` in output metadata identifies the statistical
procedure. The default whole-year analysis uses method 1.2.0.

## Run PST

Install PyStorm from the repository root and run the peaks-over-threshold
module first. Set the stations, targets, and vertical datums in the launcher.

```bash
cd modules/probabilistic_simulation_technique
python run_probabilistic_simulation_technique.py
```

## Overview

PST turns a Peaks-Over-Threshold (POT) peak sample into a hazard curve: the
response magnitude as a function of its Annual Exceedance Rate (AER), with a
confidence band. The upper tail is a fitted Generalized Pareto Distribution
(GPD); the frequent range is carried empirically; the two are spliced into one
continuous curve.

The Monte Carlo loop that produces the confidence band runs in C++
(`backend/engines/PSTBootstrap.hpp`, exposed as `_pst`), and so does the
maximum-likelihood GPD fit (`backend/engines/PSTGpdFit.hpp`): every bootstrap
realization of one ensemble, and every candidate location of the QDO scan, is
fitted in a single call. The full-bootstrap replicate loop that sets the
confidence interval (QDO, fit, curve assembly and interpolation per replicate)
is in C++ too (`backend/engines/PSTFullBootstrap.hpp`). A pure-Python fallback runs when the kernel is not
built. The launcher builds the kernel on first run; a kernel built before the
GPD fit was added still imports and keeps the Python fit, so rebuild it with
`python backend/engines/build.py` to get the C++ fit.

## Method

Notation: μ = GPD location, ξ = shape, σ = scale.

### 1. Population rate

Divide the number of POT peaks by the effective record length in years.
PST uses an explicit duration, the peak file metadata, or valid observations
multiplied by the sampling interval. Missing observations add no exposure.
The run stops when exposure cannot be determined.

### 2. Empirical AER

Sort the peaks descending (rank i = 1 is the largest). Each peak gets an
unconditional AER_i = (i / (n_pot + 1)) × λ_u (Weibull plotting position).

### 3. GPD location μ

The launcher searches the 75th through 99th empirical percentiles. At
least 30 peaks must exceed the selected threshold, with at least two
distinct values. Tied peaks equal to the threshold stay in the empirical
distribution. A record may fail these checks even with 120 peaks.

The default selector uses weighted mean squared error and a shape stability
check. Other selectors are `stability`, `mrl` and `gof`. The launcher uses
the method of moments (`mom`). L-moments (`lmom`) and profile maximum
likelihood (`mle`) are also available.

### 4. Tail and bulk split

Peaks above μ feed the GPD tail; peaks at or below μ are kept as empirical points.
The exceedance rate at μ is λ_μ = n_exc / record_length.

### 5. Whole-year bootstrap for the confidence interval

PST method 1.2.0 uses one bootstrap for the reported 80 percent confidence interval
(CI). Each replicate draws calendar years with replacement and retains gap
years with zero peaks and zero exposure. PST recomputes exposure, peak count
and Weibull AERs, re-selects the GPD threshold by QDO, refits the GPD, and
splices it with that replicate's empirical bulk. The result is evaluated on
the reporting grid. Whole-year resampling requires dated peaks and the
continuous source series for per-year exposure. Station mode finds the
source series automatically when the POT footer names it.

The 10th and 90th percentiles provide the plotted CI. PST treats failed
replicates as unknowns and bounds each limit over their possible values
(`FULL_BOOTSTRAP_FAILURE_RULE = "bound"`). At 10 percent failures the
80 percent CI has no finite bound and PST refuses it. The tables also
report CL16 and CL84. When a limit crosses the best estimate, PST sets it
to the best estimate and records the raw limit and crossing flag. A fixed
`RANDOM_SEED` makes the CI reproducible. The C++ replicate loop is tested
against the Python reference in `sampling/full_bootstrap.py`.

For PST method 1.1.0, explicitly set `BOOTSTRAP_SCOPE = "full"`,
`BEST_ESTIMATE = "bootstrap_mean"`, `RESAMPLING_DESIGN = "fixed_count"`,
`CI_INTERVAL = "percentile"`, and `FULL_BOOTSTRAP_FAILURE_RULE = "refuse"`.
The fixed-count design keeps the peak count and exposure constant. The
"refuse" rule excludes failed replicates and refuses the CI when the failure
share exceeds the configured limit (5 percent by default). For PST method 1.0.0,
select `BOOTSTRAP_SCOPE = "tail"` and `BEST_ESTIMATE = "bootstrap_mean"`.
Its CI is conditional on the observed threshold, with zero width in the bulk.

The full-bootstrap alternatives also include bias-corrected (`"bc"`) and
bias-corrected and accelerated (`"bca"`) percentiles.

### 6. Hazard-curve assembly

The GPD tail (AER < λ_μ) is spliced onto the empirical bulk (AER ≥ λ_μ) and
interpolated in log-AER onto a fixed 22-point reporting grid spanning AER from 10
down to 1e-6 yr^-1. (PST reports in AER
throughout.)

## Inputs

Station mode reads CSV or Parquet peak files under
`peaks_over_threshold/data/outputs/<station>/`. For example, the peak file
`dwl_8518750_m_MSL_pot.csv` pairs with `dwl_8518750_m_MSL.parquet`
under `peaks_over_threshold/data/inputs/processed/8518750/`.
Use path mode for an explicit input or to resolve an ambiguous match.

The default `BOOTSTRAP_SCOPE = "full"` and `RESAMPLING_DESIGN = "whole_year"`
require a date for each peak and annual coverage from the continuous series.
For external data supply `record_csv` in the API configuration. Use
`BOOTSTRAP_SCOPE = "tail"` for a fixed empirical curve and uncertainty
only above the selected threshold. Both modes require effective record length.

### Published best estimate

`BEST_ESTIMATE = "initial"` publishes the estimator applied to the observed
record. PST selects the QDO threshold on the observed peaks, fits one GPD
above it, and splices the fitted tail with the empirical bulk. The best
estimate is independent of the seed and replicate count.

`"bootstrap_mean"` selects the legacy fixed-threshold bootstrap mean.
The mean and median remain available in the dense BE table and as optional
plot series.

### Reporting grid

The grid runs from 10 down to 1e-6 yr^-1, but the fit only supports rates down
to 1e-3. Nodes rarer than that are reported as **NaN**: there is nothing past
the fitted span to support a number, and a held or extrapolated value would
read as an estimate.

## Outputs

Data files go to `data/outputs/<station>/` (path mode: `data/outputs/`); plots go
to the shared `data/outputs/plots/`.

| File | Contents |
|------|----------|
| `<base>_pst.parquet` | bootstrap GPD ensemble on the dense AER grid |
| `<base>_pst_hc_be_tbl.parquet` | best estimate (BE) on the 22-node grid (NaN beyond AER 1e-3) |
| `<base>_pst_hc_cl_tbl.parquet` | **the reported confidence interval (CI)**: `AER`, `CL10`, `CL90`, `CL16`, `CL84` on the 22-node grid. The default is the whole-year full-bootstrap CI (PST 1.2.0). |
| `<base>_pst_hc_cl_fixedmu_tbl.parquet` | **legacy fixed-threshold band** for earlier BHF specifications. Its values equal the CL table a `"tail"` run publishes. |
| `<base>_pst_hc_be_plt.parquet` | BE on the dense plotting grid, with the bootstrap mean and median |
| `<base>_pst_hc_cl_plt.parquet` | the reported CI on the dense plotting grid |
| `<base>_pst_full.parquet` | `"full"` scope only: one row per replicate (status, μ, n_exc, ξ, σ, level at each table node) |
| `plots/<base>_pst_hc.png` | hazard-curve plot (empirical points, GPD BE and the reported CI, μ cross) |
| `plots/<base>_qdo_threshold.png` | selection diagnostics (panels depend on `GPD_SELECTION`) |

`WRITE_CSV = True` adds a CSV copy beside each table; the Parquet tables are
the exchange format.

The reported CI is in `_cl_tbl`. The fixed-threshold table is retained only
so earlier BHF specifications reproduce. Its footer identifies it as legacy
and links to the reported CI. Every table names the companion file in
`fixed_threshold_band_file`.

Every table carries `pst_method_version` and `bootstrap_scope` in its
metadata; under `"full"` the CI tables also carry the replicate count, the
failure count, fraction, causes and limit, the 10/50/90 percentiles of the
replicate μ, and the BE crossings (`ci_crossings_table`, `ci_crossing_nodes`)
and `ci_monotone`. The CI tables then add `CL<p>_RAW` and `CL<p>_AT_BE` for
p = 10, 90, 16, 84.

## Programmatic use

From the module directory, the launcher exposes the same configuration used
for station runs. Provide the source series for a dated external record.

```python
from run_probabilistic_simulation_technique import CONFIG
from api_probabilistic_simulation_technique import run

result = run(dict(CONFIG, input_mode="path", input_csv="example_pot.csv",
                  record_csv="example.parquet"))
```
