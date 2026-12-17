# Choosing the best estimate

Use the observed fit as the default point estimate. The threshold search
and GPD fit apply directly to the observed peaks and produce one reproducible
tail with a specific threshold, scale and shape. The empirical curve completes
the frequent end. Changing the bootstrap seed leaves this estimate unchanged.

The pointwise bootstrap mean and median describe how the fitted curve varies
when sampling the record again. In full mode each draw reselects its threshold
and rebuilds the empirical portion. Tail mode holds the threshold fixed.
A summary across fits need not correspond to any single GPD. The legacy
`BEST_ESTIMATE = "bootstrap_mean"` uses the fixed-threshold mean even when
the plotted summaries use full draws.

Averaging can reduce variance, especially when threshold selection changes
between samples. The median is less sensitive to a few extreme estimates.
Neither guarantees smaller bias. The bootstrap mean minus the observed
estimate estimates the bootstrap shift. Replacing the estimate with that
mean adds the shift, so this choice does not generally correct bias.
Use the same loss criterion and target rate when comparing estimators.

## Comparison with known levels

For each shape ξ, generate 300 complete 44-year records. Pair shapes with
NumPy default_rng([seed, 44, 1]) for seeds 0 through 299. Independent annual
counts follow a negative binomial distribution with n = 10 and p = 1/3
(mean 20, variance 60). Each height has probability 3/20 of being 0.5 m
plus a GPD excess with scale 0.15 m and shape ξ. Otherwise draw uniformly
from 0.5 − 17/14 to 0.5 m. Retain the largest 440 peaks in each record.
Use 500 whole-year draws per record with its seed.

At AER a the true tail level in meters is
`0.5 + (0.15/ξ) × [(a/3)^(-ξ) − 1]`. Each cell gives signed bias / root
mean squared error in meters. Negative bias means underestimation.

| ξ | AER (1/year) | Observed fit | Bootstrap mean | Bootstrap median |
|---:|---:|---:|---:|---:|
| -0.1 | 1 | -0.001 / 0.021 | -0.003 / 0.021 | -0.003 / 0.021 |
| -0.1 | 0.1 | -0.007 / 0.041 | -0.010 / 0.041 | -0.010 / 0.042 |
| -0.1 | 0.01 | -0.001 / 0.094 | -0.020 / 0.090 | -0.016 / 0.090 |
| -0.1 | 0.001 | +0.025 / 0.195 | -0.010 / 0.169 | -0.010 / 0.173 |
| 0.1 | 1 | -0.002 / 0.026 | -0.003 / 0.026 | -0.004 / 0.026 |
| 0.1 | 0.1 | -0.009 / 0.082 | -0.013 / 0.081 | -0.016 / 0.081 |
| 0.1 | 0.01 | -0.059 / 0.251 | -0.099 / 0.247 | -0.095 / 0.245 |
| 0.1 | 0.001 | -0.138 / 0.619 | -0.233 / 0.586 | -0.241 / 0.569 |
| 0.25 | 1 | -0.002 / 0.030 | -0.003 / 0.030 | -0.004 / 0.030 |
| 0.25 | 0.1 | -0.005 / 0.141 | -0.010 / 0.141 | -0.018 / 0.137 |
| 0.25 | 0.01 | -0.211 / 0.551 | -0.279 / 0.549 | -0.280 / 0.542 |
| 0.25 | 0.001 | -0.784 / 1.719 | -0.989 / 1.652 | -1.014 / 1.646 |

At 0.001/year both summaries reduced root mean squared error in these
scenarios. For positive shapes they also underestimated the true level by
more on average. These 900 records illustrate a tradeoff. They cannot
identify the most accurate estimate at a particular gauge.

## Why St. Petersburg has asymmetric limits

The NAVD88 detrended record at 8726520 contained 789 peaks over 78.912 valid
years. The largest peak was 2.027 m on September 27, 2024. The second was
1.469 m in 1985. At AER 0.001/year the observed fit gave 2.808 m. The full
bootstrap mean was 2.483 m and the median was 2.579 m. The 10th and 90th
percentiles were 1.671 and 3.238 m. Percentile limits need not be equidistant
from either the observed fit or the median.

| Copies of 2024 | Draws | Median level at 0.001/year (m) |
|---|---:|---:|
| None | 369 | 1.803 |
| One | 371 | 2.735 |
| Two or more | 260 | 3.085 |

All 100 lowest estimates omitted 2024. Resampling changes the entire year,
so this comparison cannot isolate the effect of a single storm. Extending
the empirical end to 10/year does not change the rare end of the curve.

## Frequent endpoint at Key West

In the MSL example, 1,116 peaks spanned 114 calendar blocks and 111.56 valid
years. In 490 of 1,000 draws the sample event rate fell below 10/year.
Another 15 fell short at the final Weibull plotting position. Extending
those 505 curves changed the 10th percentile at 10/year from 0.447990 to
0.444846 m. The 90th stayed at 0.450760 m. The [workflow](../README.md#frequent-end-of-full-bootstrap-curves)
reports the remaining coverage limitation.
