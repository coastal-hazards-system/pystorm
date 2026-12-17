# Peaks over threshold (POT) 1.0.0

Both POT and PST use The Battery, Duck, Dauphin Island, Galveston,
Rockport, San Juan, Grand Isle, Key West (8724580) and St. Petersburg
(8726520). Rockport joins the POT launcher along with the two Florida gauges.

## Workflow

1. Run `python run_peaks_over_threshold.py` from this folder. The default
   stages use the repository's water_level_detrending module to download
   hourly NOAA observations and predictions on a common datum. Check the
   actual datum in the metadata. If NOAA lacks the requested datum the
   downloader uses MSL. For both DWL datums run with DATUM set to MSL,
   then NAVD88. To reuse matching raw files omit the download stage.
2. Fit the monthly sea-level trend or supply DETREND_SLOPE. Reference the
   adjusted level to the station epoch, then subtract the interpolated
   prediction to obtain the non-tidal residual. Keep separate DWL peaks per
   datum and one NTR peak file per station. The common offset cancels.
   Review the trend and coverage before using the results.

   **Prepared series.** Skip steps 1–2 by passing CSV or Parquet paths to
   the launcher with matching DATETIME_COL and VALUE_COL. For a prepared
   batch, call `api_peaks_over_threshold.run` with `stages=["pot"]` in the
   configuration dictionary, station_ids, dwl_root, ntr_root, pot_datums,
   output_dir and plots_dir. Each root contains station subfolders.
   Use `pot_overwrite=True` to recompute cached extractions.
3. Sort timestamps. Require two finite samples at distinct times. Reject
   duplicate valid timestamps. Use the source exposure when available or
   divide valid sample count times the sampling interval in hours by 8,766.
4. Test the percentile grid from high to low. Defaults span 75 to below 100
   in steps of 0.01. Count only samples strictly above the candidate level.
5. In hydrograph mode, a gap greater than 48 hours between exceedances begins
   a new event. Keep the first maximum per group. In peak_gap mode, drop a
   sample if the preceding exceedance is less than 48 hours earlier and at
   least as high.
6. Select the highest level reaching 10 events per year. A rate through
   10.25 qualifies as converged. If no level reaches 10, keep the largest
   event count, preferring the higher threshold on ties, and flag the result.
   A constant record has no exceedances.
7. Keep at most the rounded target count (at least one if available), ranked
   by height, then restore chronological order. Check the retained count
   separately from the search rate.
8. Review `data/outputs/<station>/*_pot.parquet` and `data/outputs/plots/`.
   Parquet includes the source, exposure, settings and convergence status.
   Keep source series available for PST whole-year resampling. Explicit
   CSV inputs also produce a CSV copy by default. Set write_csv to control
   that copy. Use the [PST workflow](../probabilistic_simulation_technique/README.md)
   to calculate the hazard curves.

## Implementation

POTConfig validates each request. POTOrchestrator manages input, output and
plotting. IterativeThresholdSearch dispatches to the optional C++17 kernel or
the NumPy implementation. Build explicitly with
`python backend/engines/cpp/build.py`. The launcher also checks for an
extension matching the current Python interpreter.
