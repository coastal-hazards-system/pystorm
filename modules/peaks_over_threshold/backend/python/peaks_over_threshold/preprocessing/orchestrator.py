"""orchestrator - run the selected NTR-pipeline stages with I/O and plots.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Wraps the preprocessing engines (download / detrend / ntr) with file reads,
writes, and diagnostic plots, executing only the stages requested in
``PreprocessConfig.stages``. The download and detrend engines live in the
sibling ``water_level_detrending`` (WLD) module - the datum-aware NOAA
downloader and the NOAA CO-OPS 053 monthly GLS trend fit + subtraction - and
are imported lazily when those stages run (the launcher puts WLD's backend on
``sys.path``). The POT stage itself is run by the module orchestrator
(``api_peaks_over_threshold``); this class stops at the NTR CSV and reports
the path so POT can consume it.

Public API
----------
  PreprocessResult       paths produced by the chain
  PreprocessOrchestrator accepts PreprocessConfig, exposes ``.run()``
"""

from dataclasses import dataclass
from pathlib     import Path
from typing      import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config   import PreprocessConfig
from ..postproc import TimeSeriesPlotter, PALETTE
from pystorm_common import save_figure
from .ntr       import estimate_ntr


def _wld():
    """Import the sibling water_level_detrending package.

    WLD is the home of both the NOAA downloader (datum-aware, sidecar
    metadata) and the detrending engines; the download and detrend stages
    reach it through this hook. The launcher (and the tests' conftest) put
    ``modules/water_level_detrending/backend/python`` on ``sys.path``; a clear
    error beats an ImportError deep in the stage when that wiring is missing.
    """
    try:
        import water_level_detrending as wld
    except ImportError as exc:
        raise ImportError(
            "the POT download/detrend stages point to the "
            "water_level_detrending (WLD) module; "
            "modules/water_level_detrending/backend/python must be on "
            "sys.path (the launcher adds it automatically)") from exc
    return wld


def _fmt_year(y: float) -> str:
    """Compact year label: ``1983`` for whole years, ``2012.42`` otherwise."""
    return f"{int(y)}" if float(y).is_integer() else f"{y:g}"


@dataclass
class PreprocessResult:
    """Paths produced by the preprocessing chain (None where not run).

    Series files are Parquet with embedded PyStorm metadata (datum, units,
    provenance); legacy CSV downloads are still accepted as inputs.
    """
    raw_wl_path:    Optional[Path] = None
    raw_tide_path:  Optional[Path] = None
    detrended_path: Optional[Path] = None
    trend_path:     Optional[Path] = None
    ntr_path:       Optional[Path] = None


class PreprocessOrchestrator:
    """Run download -> detrend -> ntr for the requested stages."""

    def __init__(self, config: PreprocessConfig) -> None:
        self.cfg = config

    # ──────────────────────────────────────────────────────────────────────
    def run(self) -> PreprocessResult:
        cfg = self.cfg
        sid = cfg.station_id
        raw, proc, plots = Path(cfg.raw_dir), Path(cfg.processed_dir), Path(cfg.plots_dir)

        wld = _wld()
        # Raw files are located by their EMBEDDED metadata (units + datum are
        # part of the name, so one gauge can hold several datums side by
        # side); processed outputs inherit the same tag.
        res = PreprocessResult(
            raw_wl_path   = wld.io.find_series(raw, "water_level", sid)
                            or raw / f"water_level_{sid}.parquet",
            raw_tide_path = wld.io.find_series(raw, "tide_prediction", sid)
                            or raw / f"tide_prediction_{sid}.parquet",
        )
        full_units = cfg.units + (f", {cfg.vdatum}" if cfg.vdatum else "")

        # ── Stage: download (engine lives in the WLD module) ───────────────
        if "download" in cfg.stages:
            wld = _wld()
            # Resolve the datum ONCE per gauge and use it for both products,
            # so water level and tide stay on the same datum. A datum not
            # established at this gauge falls back to MSL (this gauge only).
            datum_used, datum_lbl, fell_back = wld.resolve_datum(sid, cfg.datum)
            if fell_back:
                print(f"[preprocess] download - datum "
                      f"{wld.datum_label(cfg.datum)} not established at {sid}; "
                      f"using {datum_lbl} for this gauge")
            print(f"[preprocess] download - station {sid}, "
                  f"{cfg.start_year}-{cfg.end_year}, datum {datum_lbl}")
            years = range(cfg.start_year, cfg.end_year + 1)
            res.raw_wl_path = wld.download_noaa_wl_data(
                sid, years, "hourly_height", raw,
                datum=datum_used, time_zone=cfg.time_zone, units=cfg.download_units,
                datum_requested=cfg.datum,
            )
            res.raw_tide_path = wld.download_noaa_wl_data(
                sid, years, "predictions", raw,
                datum=datum_used, time_zone=cfg.time_zone, units=cfg.download_units,
                interval=cfg.tide_interval,   # "h" → hourly tide, matches the WL grid
                datum_requested=cfg.datum,
            )
            # A product that returned nothing is a run failure, not something to
            # carry forward as None and crash on several stages later.
            missing = [name for name, path in
                       (("observed water level", res.raw_wl_path),
                        ("tide predictions",     res.raw_tide_path)) if path is None]
            if missing:
                raise RuntimeError(
                    f"station {sid}: NOAA download returned no usable data for "
                    + " and ".join(missing)
                    + ". Check the station id and that the product exists for it; "
                      "if the log shows repeated 403 responses the endpoint was "
                      "throttling, and re-running will usually succeed.")

        wl_detrended_df: Optional[pd.DataFrame] = None

        wl_meta: Optional[dict] = None

        # ── Stage: detrend (engines live in the WLD module) ────────────────
        if "detrend" in cfg.stages:
            print("[preprocess] detrend - water_level_detrending (CO-OPS 053)")
            wl_path = (wld.io.find_series(raw, "water_level", sid)
                       or res.raw_wl_path)
            res.raw_wl_path = wl_path
            wl_df, wl_meta = wld.io.read_series(
                wl_path, cfg.datetime_col, cfg.wl_value_col)
            # Processed names carry the source's units + datum.
            tag = self._series_tag(wl_meta, cfg)
            res.detrended_path = proc / f"dwl_{sid}_{tag}.parquet"
            res.trend_path     = proc / f"trend_{sid}_{tag}.parquet"

            if cfg.detrend_slope is not None:
                slope_yr  = float(cfg.detrend_slope)
                slope_src = "user override"
            else:
                monthly = wld.monthly_means(wl_df)
                fit     = wld.fit_seasonal_trend(monthly)
                slope_yr  = fit.slope
                slope_src = "fitted"
                print(f"[preprocess] detrend - b {fit.slope:+.5f} +/- "
                      f"{fit.ci_halfwidth:.5f} {cfg.units}/yr (95% CI), "
                      f"rho {fit.rho:.3f}, {fit.n_months} months")

            center = wld.resolve_center((cfg.ntde_start, cfg.ntde_end))
            wl_detrended_df, trend_df = wld.apply_detrend(wl_df, slope_yr, center)
            # Derived series inherit the raw file's provenance (datum, units)
            # plus the detrending applied - metadata travels with the data.
            base_meta = dict(wl_meta) if wl_meta else {"station_id": sid}
            base_meta.update({
                "source_file":    wl_path.name,
                "slope_per_year": slope_yr,
                "slope_source":   slope_src,
                "pivot":          str(center),
                "ntde":           [cfg.ntde_start, cfg.ntde_end],
            })
            headers = {"datetime": cfg.datetime_col, "value": "Water Level"}
            wld.io.write_series_parquet(
                wl_detrended_df.rename(columns=headers), res.detrended_path,
                {**base_meta, "processing": "detrended"})
            wld.io.write_series_parquet(
                trend_df.rename(columns=headers), res.trend_path,
                {**base_meta, "processing": "trend_line"})
            print(f"[preprocess] detrend - slope {slope_yr:+.4f} {cfg.units}/yr "
                  f"({slope_src}); wrote {res.detrended_path.name}")
            # Epoch mean of the MEASURED series - the datum check, drawn on
            # the figure (reuses the monthly means when the fit computed them).
            monthly_for_epoch = monthly if cfg.detrend_slope is None else \
                wld.monthly_means(wl_df)
            epoch_m, _ = wld.epoch_mean(monthly_for_epoch,
                                        cfg.ntde_start, cfg.ntde_end)
            self._plot_detrend(wl_df, wl_detrended_df, trend_df, full_units, plots, sid,
                               tag=tag, epoch_mean=epoch_m,
                               ntde_range=(cfg.ntde_start, cfg.ntde_end))

        # ── Stage: ntr ─────────────────────────────────────────────────────
        if "ntr" in cfg.stages:
            print("[preprocess] ntr - NTR = detrended WL - interpolated tide")
            if wl_detrended_df is None:
                dwl_path = (wld.io.find_series(proc, "dwl", sid)
                            or res.detrended_path)
                if dwl_path is None or not Path(dwl_path).is_file():
                    raise FileNotFoundError(
                        f"station {sid}: no detrended series to build the NTR "
                        f"from under {proc}; run the detrend stage first")
                res.detrended_path = dwl_path
                wl_detrended_df, wl_meta = wld.io.read_series(
                    dwl_path, cfg.datetime_col, "Water Level")
            tide_df, _ = wld.io.read_series(
                res.raw_tide_path, cfg.datetime_col, cfg.tide_value_col)
            ntr_full = estimate_ntr(wl_detrended_df, tide_df)
            ntr_meta = dict(wl_meta) if wl_meta else {"station_id": sid}
            ntr_meta["processing"] = "ntr"
            res.ntr_path = proc / f"ntr_{sid}_{self._series_tag(wl_meta, cfg)}.parquet"
            wld.io.write_series_parquet(
                ntr_full.rename(columns={"datetime": cfg.datetime_col,
                                         "ntr": "NTR"}),
                res.ntr_path, ntr_meta)
            print(f"[preprocess] ntr - wrote {res.ntr_path.name}")
            self._plot_ntr(ntr_full, full_units, plots, sid)

        return res

    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def _series_tag(meta, cfg) -> str:
        """``<unit>_<datum>`` tag from a series' metadata, config as fallback."""
        meta = meta or {}
        unit  = meta.get("unit_label", cfg.units)
        datum = meta.get("datum_label", cfg.vdatum)
        return f"{unit}_{datum}" if datum else str(unit)

    # ──────────────────────────────────────────────────────────────────────
    def _plot_detrend(self, measured, detrended, trend, units, plots_dir, sid,
                      tag, ntde_range, epoch_mean=None):
        plots_dir = Path(plots_dir); plots_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 5))
        p = TimeSeriesPlotter(ax, "datetime", "value", ylabel="Water Level",
                              units=units, title="Time Series Detrending (PyStorm-POT)")
        p.plot(measured,  label="Measured",  color=PALETTE["measured"])
        p.plot(detrended, label="Detrended", color=PALETTE["series"])
        # Draw the trend AT THE SERIES LEVEL (measured = detrended + trend),
        # not as a zero-based increment: on a datum whose series is not
        # ~zero-mean (NAVD88) a zero-based line floats off the data.
        level = float(detrended["value"].mean(skipna=True))
        shifted = trend.assign(value=level + trend["value"])
        p.plot(shifted, label="Linear Trend", color=PALETTE["trend"], linestyle="--")
        # Datum verification: the measured series' mean over the tidal epoch,
        # which should equal 0 on MSL (or the published separation on another
        # datum). The detrended series is NOT zero-mean over the record.
        if epoch_mean is not None and np.isfinite(epoch_mean):
            ax.axhline(epoch_mean, color=PALETTE["ref"], linestyle="--", linewidth=1,
                       label=f"{_fmt_year(ntde_range[0])}-{_fmt_year(ntde_range[1])} "
                             f"mean: {epoch_mean:+.3f} {str(units).split(',')[0].strip()}")
        else:
            ax.axhline(0, color=PALETTE["ref"], linestyle="--", linewidth=1,
                       label="0 = datum")

        # t0, the NTDE center the trend pivots about (CO-OPS 053).
        t0 = _wld().ntde_midpoint_timestamp(ntde_range)
        ax.axvline(t0, color=PALETTE["midpoint"], linestyle=":", linewidth=2,
                   label=f"t0 = NTDE center "
                         f"({_fmt_year(ntde_range[0])}-{_fmt_year(ntde_range[1])})")

        p.finalize()
        out = plots_dir / f"dwl_{sid}_{tag}.png"
        save_figure(fig, out, close=True)
        print(f"[preprocess] plot saved: {out}")

    def _plot_ntr(self, ntr_full, units, plots_dir, sid):
        plots_dir = Path(plots_dir); plots_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 5))
        p = TimeSeriesPlotter(ax, "datetime", "ntr", ylabel="Non-Tidal Residual",
                              units=units, title="Non-Tidal Residual, NTR (PyStorm-POT)")
        p.plot(ntr_full, label="NTR", color=PALETTE["series"])
        p.finalize()
        out = plots_dir / f"ntr_{sid}.png"
        save_figure(fig, out, close=True)
        print(f"[preprocess] plot saved: {out}")
