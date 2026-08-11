# Water Level Detrending (WLD)

The single home of the sea-level detrending workflow in PyStorm. For each tide
gauge, WLD fits the relative sea-level trend `b` [mm/yr] with a 95% confidence
interval following NOAA CO-OPS Technical Report 053 (Zervas 2009), subtracts
that trend from the hourly record, and writes the detrended water level, the
trend line, the monthly means, a trend report, and diagnostic figures.

Sibling modules point here instead of hosting their own detrending code: the
`peaks_over_threshold` (POT) module imports the WLD engines for its `detrend`
stage, and `probabilistic_simulation_technique` (PST) consumes the detrended
(dwl) series the chain produces.

## Method (CO-OPS 053)

1. **QC.** Load the hourly series; NaN gaps are preserved, never interpolated.
   Confirmed step discontinuities (relocation, datum shift) can be absorbed
   with level-shift dummies.
2. **Monthly means.** Average hourly heights per calendar month (GMT), drop
   months holding less than `MIN_VALID_DAYS` days of valid data (default 28;
   CO-OPS 053 uses complete months), and stamp each retained month at its
   decimal-year midpoint.
3. **Center time.** `tau_i = t_i - mean(t)`. The NTDE origin `t0` enters only
   at detrending, never in the fit.
4. **Design matrix.** `N x 13`: one trend column `tau` plus 12 calendar-month
   indicators, no separate intercept - the monthly constants absorb the level
   and the mean seasonal cycle, preserving datum invariance:
   `y_i = b*tau_i + sum_j m_j*D_ij + eps_i`.
5. **OLS fit** for `b_ols` and residuals. The twelve constants split as
   `m_j = m_bar + s_j`: `m_bar` is the record level and `s_j` the average
   seasonal cycle. Subtracting only `s_j` gives the *deseasonalized* series
   (`y - m_j + m_bar`), which keeps the datum and is what the trend-fit
   figure plots; it is a view of the fit, never an input to it.
6. **Lag-1 autocorrelation** of the residuals over *consecutive* month pairs
   only (pairs across a gap are excluded).
7. **Cochrane-Orcutt GLS.** Quasi-difference consecutive pairs, refit,
   re-estimate `rho`, iterate to convergence (typically 2-4 passes).
8. **Confidence interval.** `se(b)` from the converged GLS normal equations,
   `df = N* - 13`; report `b +/- t_0.975 * se`. Sanity check:
   `se_GLS / se_OLS ~ sqrt((1+rho)/(1-rho))`.
9. **Diagnostics.** Ljung-Box on the quasi-differenced residuals, record span
   >= 30 yr (18.61-yr nodal cycle), NTDE monthly-mean average ~ 0.
10. **External check.** Compare `b` against NOAA's published trend for the
    station (CO-OPS derived-product API); overlapping 95% CIs is the expected
    result.

The four discretionary choices (month-completeness floor, seasonal
parameterization, AR order, `t0`) are recorded in every trend report.

## Run

```
cd modules/water_level_detrending
pip install -r requirements.txt
python run_water_level_detrending.py
```

Edit the USER OPTIONS block in `run_water_level_detrending.py` first. Two
modes, one knob (`MODE`):

- `station` (default): batch over `STATION_IDS` against the managed store
  `WL_SOURCE_DIR` (WLD's own `data/inputs/raw/`; WLD owns the raw gauge
  store, and downstream modules point here - POT sees WLD, never the
  reverse).
  Acquisition is AUTOMATIC and spec-driven: the spec is (`DATUM`,
  `DOWNLOAD_UNITS`, `END_YEAR`), and a station file whose embedded metadata
  complies with all three is reused, while anything else (missing file,
  missing metadata, different datum or units, coverage short of `END_YEAR`)
  is downloaded. There is no download switch.
- `path`: one explicit hourly series file (`INPUT_CSV`); never downloads.

WLD is also the home of the NOAA downloader (`io/noaa_download.py`; POT's
download stage imports it). Datum availability is checked per gauge against
NOAA's established-datums listing, and a gauge where the requested datum is
not established (e.g. NAVD88 at San Juan, PR) falls back to MSL for that
gauge only. Downloads are saved as Parquet with the datum and units actually
served embedded in the file metadata, and figures/reports label whatever the
file says (this matters because NOAA's data API silently returns values even
for an unsupported datum instead of erroring). Legacy CSV downloads with
`.meta.json` sidecars remain readable.

## Outputs

Series files are Parquet with the datum, units, and processing provenance
embedded in the file footer (single-file data + metadata; read them with
`water_level_detrending.io.read_series`, or plain `pandas.read_parquet` when
only the values matter). Filenames carry the unit + datum tag so runs with
different combinations save side by side.

### Units and datums

Every file a run writes is in the units and vertical datum you selected
(`DOWNLOAD_UNITS`, `DATUM`), with that tag in its name, so different
selections sit side by side rather than overwriting each other.

Changing the selection does not necessarily mean re-downloading. A units
change is a scale factor and a datum change is the constant separating the
two datums at that station, both exact, so if the store already holds the
gauge on any datum covering the span, WLD **derives** the requested one
locally (logged as "exact conversion, no download") instead of pulling a
century of hourly data again. The station's published datum table travels in
the file metadata, fetched at download and topped up automatically for series
that predate it; a datum the gauge does not publish raises rather than being
guessed. `io.convert_series(df, meta, value_cols, units=..., datum=...)` does
the same transform in memory for code that needs another datum on the fly
(companion columns like counts and completeness are left alone).

`scripts/verify_datum_conversions.py` proves this against ground truth: for
each gauge and target datum it downloads a year directly from NOAA on that
datum and compares hour by hour. Current result across the seven stored
gauges: **19 conversions, worst difference 4.4e-16 m** (MSL, NAVD88, MLLW,
MHHW), with NAVD88 correctly refused at the two gauges where it is not
established (Grand Isle 8761724, San Juan 9755371).

The offsets themselves are NOAA's, not ours: the tidal datums (MSL, MLLW,
MHHW) come from their tidal analysis of the gauge record over the NTDE, and
NAVD88 from geodetic levelling to the station bench marks. All are published
relative to the station datum (STND = 0), so a conversion is the difference
of two published elevations.

| Path (under `data/outputs/`) | Contents |
|---|---|
| `<station>/monthly_means_<station>_<unit>_<datum>.parquet` | monthly means + completeness table |
| `<station>/trend_report_<station>_<unit>_<datum>.json` | `b`, CI, `rho`, diagnostics, choices |
| `<station>/dwl_<station>_<unit>_<datum>.parquet` | detrended hourly water level |
| `<station>/trend_<station>_<unit>_<datum>.parquet` | trend line at each timestamp |
| `plots/trend_fit_<station>_<unit>_<datum>.png` | monthly means + fitted trend |
| `plots/dwl_<station>_<unit>_<datum>.png` | measured vs detrended series |

## Validation

`scripts/validate_noaa_trends.py` fits the six PyStorm test gauges and
compares `b` against NOAA's published trends over the matching record spans;
see `docs/Water_Level_Detrending_Whitepaper.md` for the results and the full
method discussion.

## Layout

```
water_level_detrending/
├── run_water_level_detrending.py        launcher (USER OPTIONS)
├── ENGINE_MANIFEST.toml
├── backend/python/
│   ├── api_water_level_detrending.py    orchestrator entry (run(config))
│   └── water_level_detrending/
│       ├── config.py                    WLDConfig (pydantic)
│       ├── monthly.py                   Steps 1-2: QC'd monthly means
│       ├── trend.py                     Steps 3-8: OLS -> Cochrane-Orcutt GLS
│       ├── diagnostics.py               Steps 9-10: Ljung-Box, span, epoch, overlap
│       ├── detrend.py                   trend application, NTDE utilities
│       ├── io/                          series CSV I/O, NOAA dpapi client
│       ├── postproc/                    figures
│       └── orchestrator.py              file-level workflow
├── scripts/validate_noaa_trends.py      six-gauge validation vs NOAA
├── docs/Water_Level_Detrending_Whitepaper.md
└── tests/
```
