"""orchestrator - run the CO-OPS 053 detrending workflow with I/O and plots.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Wraps the pure engines (monthly means, seasonal-trend GLS fit, diagnostics,
detrend application) with file reads, writes, figures, and the optional NOAA
published-trend check, in the Step 1-10 order of Zervas (2009). Engines stay
I/O-free; everything on disk is written here.

Public API
----------
  WLDResult          paths + fit + diagnostics produced by a run
  WLDOrchestrator    accepts WLDConfig, exposes ``.run()``
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib     import Path
from typing      import Optional

import numpy as np
import pandas as pd

from .config      import WLDConfig
from .io          import (UNIT_LABELS, datum_code, datum_label,
                          download_noaa_wl_data, fetch_published_trend,
                          read_series, resolve_datum, resolve_series_path,
                          write_series_parquet)
from .monthly     import monthly_means
from .trend       import SeasonalTrendFit, fit_seasonal_trend
from .diagnostics import (MIN_RECORD_YEARS, epoch_mean, ljung_box,
                          record_span_years, trends_overlap)
from .detrend     import apply_detrend, resolve_center
from .postproc    import plot_detrend, plot_trend_fit


@dataclass
class WLDResult:
    """Everything a run produced (None where a step did not apply)."""
    station_id:     str
    slope_per_year: float                      # applied slope (fitted or imposed)
    slope_source:   str                        # "fitted (CO-OPS 053 GLS)" | "user override"
    fit:            Optional[SeasonalTrendFit] = None
    diagnostics:    dict = field(default_factory=dict)
    noaa:           Optional[dict] = None      # published-trend comparison (Step 10)
    monthly_path:   Optional[Path] = None      # monthly means (Parquet + meta)
    report_json:    Optional[Path] = None
    detrended_path: Optional[Path] = None      # dwl series (Parquet + meta)
    trend_path:     Optional[Path] = None      # trend line (Parquet + meta)
    trend_fit_png:  Optional[Path] = None
    detrend_png:    Optional[Path] = None


class WLDOrchestrator:
    """Run QC -> monthly means -> GLS trend -> diagnostics -> detrend."""

    def __init__(self, config: WLDConfig) -> None:
        self.cfg = config

    # ──────────────────────────────────────────────────────────────────────
    def run(self) -> WLDResult:
        cfg = self.cfg
        sid = cfg.station_id
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        res = WLDResult(
            station_id     = sid,
            slope_per_year = float("nan"),
            slope_source   = ("user override" if cfg.slope_per_year is not None
                              else "fitted (CO-OPS 053 GLS)"),
        )

        # ── Step 0: source acquisition ─────────────────────────────────────
        # Station mode (wl_source_dir): spec-driven and automatic - reuse an
        # existing file only when its metadata complies with (datum, units,
        # end_year). Path mode (wl_csv): the file is user-supplied; never
        # download.
        if cfg.wl_source_dir is not None:
            wl_path = self._acquire(sid)
        else:
            wl_path = resolve_series_path(cfg.wl_csv) or Path(cfg.wl_csv)

        # ── Step 1: load the QC'd hourly series ────────────────────────────
        print(f"\n[wld] [1] Loading series - station {sid}")
        wl_df, meta = read_series(wl_path, cfg.datetime_col, cfg.value_col)

        # Labels follow the DATA: the file metadata records the datum and
        # units actually served; the config values are fallbacks for external
        # files that carry no metadata.
        units_label, vdatum_label = cfg.units, cfg.vdatum
        if meta is not None:
            units_label  = meta.get("unit_label",
                                    UNIT_LABELS.get(meta.get("units"), cfg.units))
            vdatum_label = meta.get("datum_label", cfg.vdatum)
        metric = units_label == "m"
        self._units_label, self._vdatum_label = units_label, vdatum_label

        # Output names carry the units + datum, so runs on different datums
        # (or units) coexist instead of overwriting each other - matching the
        # plot naming. The names can only be formed once the served datum is
        # known, hence here rather than at construction.
        tag = f"{units_label}_{vdatum_label}" if vdatum_label else units_label
        res.monthly_path   = out_dir / f"monthly_means_{sid}_{tag}.parquet"
        res.report_json    = out_dir / f"trend_report_{sid}_{tag}.json"
        res.detrended_path = out_dir / f"dwl_{sid}_{tag}.parquet"
        res.trend_path     = out_dir / f"trend_{sid}_{tag}.parquet"

        n_valid = int(wl_df["value"].notna().sum())
        print(f"    Source : {wl_path.name}  ({len(wl_df)} rows, "
              f"{n_valid} valid, {units_label}, {vdatum_label})")

        # Metadata every derived product inherits: the source file's embedded
        # provenance, or config-derived labels for an external file.
        base_meta = dict(meta) if meta else {
            "station_id": sid, "unit_label": units_label,
            "datum_label": vdatum_label,
        }
        base_meta["source_file"] = wl_path.name

        # ── Step 2: monthly means with the completeness floor ──────────────
        monthly = monthly_means(wl_df, min_valid_days=cfg.min_valid_days)
        monthly_fit = self._restrict_fit_window(monthly)
        kept    = int(monthly_fit["complete"].sum())
        print(f"[wld] [2] Monthly means - kept {kept} of {len(monthly_fit)} months "
              f"(floor {cfg.min_valid_days:g} valid days)")
        write_series_parquet(monthly, res.monthly_path, {
            **base_meta, "processing": "monthly_means",
            "min_valid_days": cfg.min_valid_days,
        })

        # ── Steps 3-8: seasonal-plus-trend fit with AR(1) GLS ──────────────
        fit: Optional[SeasonalTrendFit] = None
        if cfg.slope_per_year is not None:
            res.slope_per_year = float(cfg.slope_per_year)
            print(f"[wld] [3] Fit skipped - imposed slope "
                  f"{self._fmt_slope(res.slope_per_year)} (user override)")
        else:
            fit = fit_seasonal_trend(
                monthly_fit,
                level_shifts=cfg.level_shifts,
                ar_tol=cfg.ar_tol, ar_max_iter=cfg.ar_max_iter,
            )
            res.fit = fit
            res.slope_per_year = fit.slope
            print(f"[wld] [3] GLS trend fit - b {self._fmt_slope(fit.slope)} "
                  f"+/- {self._fmt_slope(fit.ci_halfwidth, signed=False)} "
                  f"(95% CI), rho {fit.rho:.3f}, {fit.iterations} CO pass(es)"
                  + ("" if fit.converged else "  [NOT CONVERGED]"))
            print(f"    OLS b  : {self._fmt_slope(fit.slope_ols)}, "
                  f"se ratio {fit.se_ratio:.2f} "
                  f"(theory {fit.se_ratio_theory:.2f})")

        # ── Step 9: diagnostics ────────────────────────────────────────────
        res.diagnostics = self._diagnostics(monthly_fit, fit, meta)
        self._check_epoch_matches_station(meta, res.slope_per_year)

        # ── Step 10: external check against the published NOAA trend ──────
        if cfg.compare_noaa and fit is not None:
            if metric:
                res.noaa = self._noaa_check(sid, fit)
            else:
                print("[wld]     NOAA check skipped - series units are not "
                      "metric (published trends are mm/yr)")

        # ── Apply: subtract the trend pivoted at the chosen center ─────────
        center = resolve_center((cfg.ntde_start, cfg.ntde_end))
        detrended_df, trend_df = apply_detrend(wl_df, res.slope_per_year, center)
        fit_meta = {
            **base_meta,
            "slope_per_year": res.slope_per_year,
            "slope_source":   res.slope_source,
            "pivot":          str(center),
            "ntde":           [cfg.ntde_start, cfg.ntde_end],
        }
        headers = {"datetime": cfg.datetime_col, "value": "Water Level"}
        write_series_parquet(detrended_df.rename(columns=headers),
                             res.detrended_path,
                             {**fit_meta, "processing": "detrended"})
        write_series_parquet(trend_df.rename(columns=headers),
                             res.trend_path,
                             {**fit_meta, "processing": "trend_line"})
        print(f"[wld] [4] Detrended - slope {self._fmt_slope(res.slope_per_year)} "
              f"({res.slope_source}), pivot t0 = {center.date()} "
              f"(NTDE center); wrote {res.detrended_path.name}")

        # ── Figures + report ───────────────────────────────────────────────
        # Labels derived in Step 0: sidecar metadata when present, config
        # fallbacks otherwise. The datum joins the units in the y-axis label.
        full_units = units_label + (f", {vdatum_label}" if vdatum_label else "")
        if fit is not None:
            res.trend_fit_png = plot_trend_fit(
                monthly_fit, fit, sid, full_units, cfg.plots_dir)
        res.detrend_png = plot_detrend(
            wl_df, detrended_df, trend_df, sid, full_units, cfg.plots_dir,
            ntde_range=(cfg.ntde_start, cfg.ntde_end),
            epoch_mean=res.diagnostics.get("epoch_mean"),
            epoch_expected=res.diagnostics.get("epoch_mean_expected"))
        self._write_report(res, center)
        print(f"[wld] [5] Report written - {res.report_json.name}")
        return res

    # ──────────────────────────────────────────────────────────────────────
    def _acquire(self, sid: str) -> Path:
        """Spec-driven automatic acquisition from the managed station store.

        The spec is (datum, download_units, end_year). An existing station
        file whose embedded metadata complies with all three is reused;
        anything else - missing file, missing metadata, different datum or
        units, coverage short of end_year - triggers a download. A datum not
        established at this gauge is satisfied by its fallback (the compliant
        outcome of that request).
        """
        cfg = self.cfg
        from .io import find_series, read_download_meta, read_parquet_meta

        # Search by metadata, not by name: files from before the naming
        # convention (and fallback-datum files) are still found. Prefer a file
        # matching the spec's units + datum, so a store holding several datums
        # does not re-download one it already has.
        folder = Path(cfg.wl_source_dir) / sid
        spec_unit = UNIT_LABELS.get(cfg.download_units, cfg.download_units)
        existing = (find_series(folder, "water_level", sid,
                                unit_label=spec_unit,
                                datum_label=datum_label(cfg.datum))
                    or find_series(folder, "water_level", sid))
        meta = None
        if existing is not None:
            meta = (read_parquet_meta(existing) if existing.suffix == ".parquet"
                    else read_download_meta(existing))

        spec_code = datum_code(cfg.datum)
        resolved  = None                       # (code, label, fell_back), lazy
        reason    = None
        if meta is None:
            reason = "no file" if existing is None else "file has no metadata"
        elif meta.get("units") != cfg.download_units:
            reason = f"units {meta.get('units')!r}, spec {cfg.download_units!r}"
        elif not meta.get("years") or int(meta["years"][1]) < int(cfg.end_year):
            end = (meta.get("years") or ["?", "?"])[1]
            reason = f"coverage ends {end}, spec needs {cfg.end_year}"
        elif (meta.get("datum") != spec_code
              and meta.get("datum_requested") != spec_code):
            # The requested datum may not be established at this gauge; the
            # compliant outcome of the request is then the fallback datum.
            resolved = resolve_datum(sid, cfg.datum, cfg.datum_fallback)
            if meta.get("datum") != resolved[0]:
                reason = (f"datum {meta.get('datum_label')}, spec "
                          f"{datum_label(cfg.datum)}")

        if reason is None:
            print(f"[wld] [0] Using {existing.name} - complies with spec "
                  f"(datum {meta.get('datum_label')}, {meta.get('units')}, "
                  f"through {meta['years'][1]})")
            # Series stored before the datum table existed get it topped up,
            # so every gauge WLD touches can be converted to any established
            # datum without another download.
            from .io import ensure_datums
            ensure_datums(existing, sid)
            return existing

        if existing is not None:
            print(f"[wld] [0] {existing.name} does not comply with the spec "
                  f"({reason})")
        if resolved is None:
            resolved = resolve_datum(sid, cfg.datum, cfg.datum_fallback)
        code, label, fell_back = resolved

        # A units/datum mismatch alone does not need the network: both are
        # exact transforms of a stored series that covers the span. Deriving
        # beats re-downloading a century of hourly data, and the result is
        # bit-identical to what NOAA would serve (verified per gauge by
        # scripts/verify_datum_conversions.py).
        derived = self._derive_from_store(sid, folder, label, spec_unit)
        if derived is not None:
            return derived

        # A spec change lands under its own name (units + datum are part of
        # the filename), so the stored series is never clobbered.
        if existing is not None:
            print(f"[wld] [0] Downloading (no stored series can supply "
                  f"{spec_unit}/{label})")
        if fell_back:
            print(f"[wld] [0] Datum {datum_label(cfg.datum)} not established "
                  f"at {sid}; using {label} (this gauge only)")
        print(f"[wld] [0] Downloading hourly heights - station {sid}, "
              f"datum {label}, {cfg.start_year}-{cfg.end_year}")
        got = download_noaa_wl_data(
            sid, range(cfg.start_year, cfg.end_year + 1), "hourly_height",
            folder, datum=code, units=cfg.download_units,
            datum_requested=cfg.datum)
        if got is None:
            raise RuntimeError(
                f"station {sid}: NOAA download returned no usable data; "
                "check the station id and year range")
        return got

    def _check_epoch_matches_station(self, meta: Optional[dict],
                                     slope_per_year: float) -> None:
        """Warn when the configured NTDE differs from the station's published one.

        t0 comes from the configured epoch, so an epoch that is not the
        station's displaces the detrended series off its datum by
        b * (published_center - t0) - silently, and by more than the epoch
        check's tolerance at a fast-rising gauge.
        """
        cfg = self.cfg
        published = ((meta or {}).get("datums") or {}).get("epoch")
        if not published:
            return
        try:
            lo, hi = (float(x) for x in str(published).split("-"))
        except ValueError:
            return
        if (lo, hi) == (float(cfg.ntde_start), float(cfg.ntde_end)):
            return
        offset = abs(float(slope_per_year) * ((lo + hi) / 2
                                              - (cfg.ntde_start + cfg.ntde_end) / 2))
        print(f"    WARNING: configured NTDE {cfg.ntde_start:g}-{cfg.ntde_end:g} "
              f"is not this station's published epoch ({published}); the "
              f"detrended series sits ~{offset:.3f} "
              f"{getattr(self, '_units_label', 'm')} off the epoch datum")

    def _derive_from_store(self, sid: str, folder: Path, datum_label_target: str,
                           unit_label_target: str) -> Optional[Path]:
        """Satisfy the spec by converting a stored series, or None if impossible.

        Any stored water-level series that covers the requested span can be
        re-expressed in the target units and datum exactly (scale factor +
        published datum separation), so the network is only needed when no
        such series exists.
        """
        cfg = self.cfg
        from .io import convert_series, ensure_datums, read_parquet_meta, series_name

        for cand in sorted(Path(folder).glob(f"water_level_{sid}*.parquet")):
            meta = read_parquet_meta(cand) or {}
            years = meta.get("years")
            if not years or int(years[1]) < int(cfg.end_year):
                continue
            if meta.get("datum_label") != datum_label_target and not meta.get("datums"):
                ensure_datums(cand, sid)
                meta = read_parquet_meta(cand) or {}
            try:
                df = pd.read_parquet(cand)
                value_cols = [c for c in df.columns
                              if str(c).strip().lower() in ("water level", "prediction")]
                if not value_cols:
                    continue
                out, meta_out = convert_series(
                    df, meta, value_cols,
                    units=unit_label_target, datum=datum_label_target)
            except (ValueError, KeyError):
                continue        # not convertible (datum not established, etc.)

            meta_out["derived_from"]    = cand.name
            meta_out["datum_requested"] = datum_code(cfg.datum)
            dest = Path(folder) / series_name("water_level", sid,
                                              unit_label_target, datum_label_target)
            write_series_parquet(out, dest, meta_out)
            print(f"[wld] [0] Derived {dest.name} from {cand.name} "
                  f"(exact conversion, no download)")
            return dest
        return None

    def _to_mm(self, value_per_year: float) -> float:
        """Convert a rate in the SERIES' units to mm/yr.

        ``SeasonalTrendFit.slope_mm`` assumes metres, so anything reported in
        mm must pass through here - a foot-referenced series would otherwise
        be published as mm/yr while carrying ft/yr x 1000.
        """
        unit = getattr(self, "_units_label", "m")
        metres = value_per_year * 0.3048 if unit == "ft" else value_per_year
        return metres * 1000.0

    def _fmt_slope(self, slope_per_year: float, signed: bool = True) -> str:
        """Slope display text: mm/yr for metric series, units/yr otherwise."""
        sign = "+" if signed else ""
        if getattr(self, "_units_label", "m") == "m":
            return f"{slope_per_year * 1000.0:{sign}.2f} mm/yr"
        return f"{slope_per_year:{sign}.5f} {self._units_label}/yr"

    def _restrict_fit_window(self, monthly: pd.DataFrame) -> pd.DataFrame:
        """Clip the monthly table to the configured fit window (if any)."""
        cfg = self.cfg
        m = monthly
        if cfg.fit_start_year is not None:
            m = m[m["t"] >= float(cfg.fit_start_year)]
        if cfg.fit_end_year is not None:
            m = m[m["t"] <= float(cfg.fit_end_year)]
        return m.reset_index(drop=True)

    def _expected_epoch_mean(self, meta: Optional[dict]) -> float:
        """Epoch mean a correctly-datumed series should show, in its own units.

        Zero on MSL (the epoch mean IS the MSL datum). On any other datum the
        series sits at the published separation from MSL, so testing against
        zero would condemn a perfectly good NAVD88 or MLLW series.
        """
        datum = getattr(self, "_vdatum_label", None)
        if not datum or datum == "MSL":
            return 0.0
        table = ((meta or {}).get("datums") or {}).get("values") or {}
        if "MSL" not in table or datum not in table:
            return float("nan")            # unknown: check is not meaningful
        expected_m = table["MSL"] - table[datum]
        return (expected_m / 0.3048 if getattr(self, "_units_label", "m") == "ft"
                else expected_m)

    def _diagnostics(self, monthly: pd.DataFrame,
                     fit: Optional[SeasonalTrendFit],
                     meta: Optional[dict] = None) -> dict:
        """Step 9 checks: Ljung-Box, record span, epoch-datum mean."""
        cfg = self.cfg
        diag: dict = {}

        span = record_span_years(monthly)
        diag["record_span_years"] = span
        diag["record_span_ok"]    = span >= MIN_RECORD_YEARS

        emean, n_epoch = epoch_mean(monthly, cfg.ntde_start, cfg.ntde_end)
        expected = self._expected_epoch_mean(meta)
        diag["epoch_mean"]          = emean
        diag["epoch_mean_expected"] = expected
        diag["epoch_months"]        = n_epoch
        diag["epoch_mean_ok"]       = (not np.isfinite(emean)
                                       or not np.isfinite(expected)
                                       or abs(emean - expected) <= cfg.epoch_mean_tol)

        if fit is not None:
            lb = ljung_box(fit.quasi_residuals, fit.quasi_month_index,
                           lags=cfg.ljung_box_lags)
            diag["ljung_box_q"]      = lb.q
            diag["ljung_box_pvalue"] = lb.pvalue
            diag["ljung_box_lags"]   = lb.lags

        msgs = []
        if not diag["record_span_ok"]:
            msgs.append(f"record span {span:.1f} yr < {MIN_RECORD_YEARS:.0f} yr; "
                        "the 18.61-yr nodal cycle can alias into the slope")
        if np.isfinite(emean) and not diag["epoch_mean_ok"]:
            unit = getattr(self, "_units_label", cfg.units)
            datum = getattr(self, "_vdatum_label", cfg.vdatum)
            target = (f"{expected:+.3f} (the published {datum} offset from MSL)"
                      if expected else "0")
            msgs.append(f"NTDE monthly-mean average {emean:+.3f} {unit} differs "
                        f"from the expected {target} by more than "
                        f"{cfg.epoch_mean_tol} - series may not be on the "
                        "epoch datum")
        if n_epoch == 0:
            msgs.append("no complete months inside the NTDE window; epoch "
                        "check unavailable")
        if fit is not None and diag["ljung_box_pvalue"] < 0.05:
            msgs.append(f"Ljung-Box p {diag['ljung_box_pvalue']:.3f} < 0.05: "
                        "residual structure beyond AR(1); check for undetected "
                        "level shifts (Step 1)")
        diag["warnings"] = msgs

        lb_txt = (f"Ljung-Box p {diag['ljung_box_pvalue']:.3f}, "
                  if fit is not None else "")
        epoch_txt = f", epoch mean {emean:+.3f}" if np.isfinite(emean) else ""
        print(f"[wld]     Diagnostics - {lb_txt}span {span:.1f} yr{epoch_txt}")
        for m in msgs:
            print(f"    WARNING: {m}")
        return diag

    def _noaa_check(self, sid: str, fit: SeasonalTrendFit) -> Optional[dict]:
        """Step 10: fetch NOAA's published trend and report CI overlap."""
        try:
            pub = fetch_published_trend(sid)
        except Exception as exc:                                   # noqa: BLE001
            print(f"    WARNING: NOAA published-trend check unavailable ({exc})")
            return None
        overlap = trends_overlap(fit.slope_mm, fit.ci_halfwidth_mm,
                                 pub["trend_mm_per_yr"], pub["ci95_mm_per_yr"])
        pub["overlap"] = overlap
        span = (f"{pub['start'].year}-{pub['end'].year}"
                if pub["start"] is not None and pub["end"] is not None else "n/a")
        print(f"[wld]     NOAA check - published "
              f"{pub['trend_mm_per_yr']:+.2f} +/- {pub['ci95_mm_per_yr']:.2f} mm/yr "
              f"({span}); CIs {'overlap' if overlap else 'DO NOT overlap'}")
        if not overlap:
            print("    WARNING: fitted and published CIs do not overlap - "
                  "check completeness handling, unmodeled steps, or the fit "
                  "window before trusting the fit (Step 10)")
        return pub

    def _write_report(self, res: WLDResult, center: pd.Timestamp) -> None:
        """Trend report JSON: the deliverable numbers + the discretionary choices."""
        cfg = self.cfg
        fit = res.fit
        report = {
            "station_id":    res.station_id,
            "units":         getattr(self, "_units_label", cfg.units),
            "vdatum":        getattr(self, "_vdatum_label", cfg.vdatum),
            "datum_requested": cfg.datum,
            "slope_source":  res.slope_source,
            "slope_per_year":       res.slope_per_year,
            "slope_units":          f"{getattr(self, '_units_label', cfg.units)}/yr",
            "slope_mm_per_yr":      self._to_mm(res.slope_per_year),
            "detrend_center_t0":    str(center),
            # The four discretionary choices, stated explicitly (Zervas 2009).
            "choices": {
                "min_valid_days":          cfg.min_valid_days,
                "seasonal_parameterization": "12 calendar-month constants "
                                             "(no separate intercept)",
                "ar_order":                1,
                "t0_ntde":                 [cfg.ntde_start, cfg.ntde_end],
            },
            "fit_window": {"start": cfg.fit_start_year, "end": cfg.fit_end_year},
            "level_shifts": list(cfg.level_shifts),
            "diagnostics":  res.diagnostics,
        }
        if fit is not None:
            report["fit"] = {
                # All mm/yr figures pass through _to_mm so a non-metric series
                # is converted rather than mislabelled.
                "slope_mm_per_yr":      self._to_mm(fit.slope),
                "ci95_halfwidth_mm":    self._to_mm(fit.ci_halfwidth),
                "ci95_mm":              [self._to_mm(fit.slope - fit.ci_halfwidth),
                                         self._to_mm(fit.slope + fit.ci_halfwidth)],
                "slope_ols_mm_per_yr":  self._to_mm(fit.slope_ols),
                "se_mm_per_yr":         self._to_mm(fit.se),
                "dof":                  fit.dof,
                "rho":                  fit.rho,
                "co_iterations":        fit.iterations,
                "co_converged":         fit.converged,
                "n_months":             fit.n_months,
                "n_quasi_differenced":  fit.n_star,
                "span_years":           fit.span_years,
                "se_ratio":             fit.se_ratio,
                "se_ratio_theory":      fit.se_ratio_theory,
                "monthly_constants":    fit.monthly_constants.tolist(),
                "shift_coeffs":         fit.shift_coeffs.tolist(),
            }
        if res.noaa is not None:
            report["noaa_published"] = {
                k: (str(v) if isinstance(v, pd.Timestamp) else v)
                for k, v in res.noaa.items()
            }
        res.report_json.parent.mkdir(parents=True, exist_ok=True)
        res.report_json.write_text(
            json.dumps(report, indent=2, default=_json_default), encoding="utf-8")


def _json_default(obj):
    """Serialize numpy scalars/arrays and Timestamps for the report JSON."""
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp, Path)):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj)}")
