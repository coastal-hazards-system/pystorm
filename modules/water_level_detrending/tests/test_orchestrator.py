"""test_orchestrator - end-to-end WLD run on a synthetic record.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Validates: (1) config construction and the fit-window clip; (2) a full
orchestrator run (no network) writes the monthly means, trend report, dwl and
trend Parquet files (with embedded metadata) and figures; (3) the
slope-override path skips the fit but still detrends; (4) the api batch entry
resolves per-station values against the managed store; (5) spec-driven
acquisition reuses a compliant station file and re-downloads a non-compliant
one (download monkeypatched, no network).
"""

import json

import numpy as np
import pandas as pd

import water_level_detrending.orchestrator as wld_orch
from water_level_detrending import WLDConfig, WLDOrchestrator
from water_level_detrending.io import read_parquet_meta, write_series_parquet

SECONDS_PER_YEAR = 365.2425 * 24 * 3600.0


def _synthetic_frame(slope=0.005, years=40, seed=0):
    """Hourly water-level frame in the NOAA layout, spanning the NTDE."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("1980-01-01", periods=int(years * 8766), freq="h")
    sec = t.to_numpy("datetime64[s]").astype("int64").astype(float)
    mid = pd.Timestamp("1992-07-02").timestamp()        # ~ NTDE 1983-2001 midpoint
    x = (sec - mid) / SECONDS_PER_YEAR
    doy = t.dayofyear.to_numpy()
    y = (slope * x + 0.08 * np.sin(2 * np.pi * doy / 365.25)
         + rng.normal(0, 0.05, len(t)))
    return pd.DataFrame({"Date Time": t, "Water Level": y})


def _write_synthetic_csv(path, **kw):
    """Metadata-less CSV (external file, path mode)."""
    _synthetic_frame(**kw).to_csv(path, index=False)
    return path


def _station_meta(sid, end_year=2026, datum="MSL", units="metric"):
    """Compliant station-file metadata for the default acquisition spec."""
    return {
        "station_id": sid, "product": "hourly_height",
        "datum": datum, "datum_label": datum, "datum_requested": datum,
        "units": units, "unit_label": {"metric": "m", "english": "ft"}[units],
        "time_zone": "GMT", "years": [1980, end_year], "retrieved": "2026-08-10",
    }


def _write_station_parquet(src_dir, sid, meta=None, **kw):
    """Managed-store station file with embedded metadata."""
    out = src_dir / sid / f"water_level_{sid}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    return write_series_parquet(_synthetic_frame(**kw), out,
                                meta if meta is not None else _station_meta(sid))


def _config(tmp_path, csv, **overrides):
    base = dict(
        station_id="0000000", wl_csv=csv,
        output_dir=tmp_path / "out", plots_dir=tmp_path / "plots",
        ntde_start=1983, ntde_end=2001,
        compare_noaa=False,                # tests never touch the network
    )
    base.update(overrides)
    return WLDConfig(**base)


def test_full_run_writes_outputs(tmp_path):
    csv = _write_synthetic_csv(tmp_path / "wl.csv")
    res = WLDOrchestrator(_config(tmp_path, csv)).run()

    assert res.fit is not None and res.fit.converged
    assert abs(res.fit.slope - 0.005) < 5e-4
    for p in (res.monthly_path, res.report_json, res.detrended_path,
              res.trend_path, res.trend_fit_png, res.detrend_png):
        assert p is not None and p.is_file()

    report = json.loads(res.report_json.read_text())
    assert report["choices"]["min_valid_days"] == 28.0
    assert report["fit"]["co_converged"] is True
    assert report["diagnostics"]["record_span_ok"] is True

    # Detrended series: Parquet with provenance metadata and no residual slope.
    meta = read_parquet_meta(res.detrended_path)
    assert meta["processing"] == "detrended"
    assert abs(meta["slope_per_year"] - res.fit.slope) < 1e-12
    dwl = pd.read_parquet(res.detrended_path)
    sec = dwl["Date Time"].to_numpy("datetime64[s]").astype("int64").astype(float)
    x = (sec - sec.mean()) / SECONDS_PER_YEAR
    resid_slope = np.polyfit(x, dwl["Water Level"].to_numpy(), 1)[0]
    assert abs(resid_slope) < 5e-4


def test_slope_override_skips_fit(tmp_path):
    csv = _write_synthetic_csv(tmp_path / "wl.csv", years=3)
    res = WLDOrchestrator(
        _config(tmp_path, csv, slope_per_year=0.005)).run()
    assert res.fit is None
    assert res.slope_source == "user override"
    assert res.detrended_path.is_file() and res.trend_path.is_file()


def test_fit_window_clips_months(tmp_path):
    csv = _write_synthetic_csv(tmp_path / "wl.csv")
    res = WLDOrchestrator(
        _config(tmp_path, csv, fit_start_year=1990.0, fit_end_year=2010.0)).run()
    assert res.fit.span_years <= 20.1
    # Detrending still covers the full record, not just the fit window.
    dwl = pd.read_parquet(res.detrended_path)
    assert pd.to_datetime(dwl["Date Time"]).dt.year.min() == 1980


def test_api_batch_per_station_values(tmp_path):
    import api_water_level_detrending as api

    src = tmp_path / "raw"
    for sid in ("1111111", "2222222"):
        _write_station_parquet(src, sid, years=35)

    results = api.run({
        "station_ids":   ["1111111", "2222222"],
        "wl_source_dir": src,
        "data_dir":      tmp_path / "data",
        "ntde_start":    [1983, 1990],
        "ntde_end":      [2001, 2008],
        "compare_noaa":  False,
    })
    assert set(results) == {"1111111", "2222222"}
    for sid, res in results.items():
        assert res.detrended_path.is_file()
        assert res.report_json.is_file()


def test_acquire_reuses_compliant_and_refetches_noncompliant(tmp_path, monkeypatch):
    calls = []

    def fake_resolve(sid, requested, fallback="MSL", **kw):
        return "MSL", "MSL", False

    def fake_download(sid, years, product, out_dir, **kw):
        calls.append(sid)
        return _write_station_parquet(tmp_path / "raw", sid, years=35)

    monkeypatch.setattr(wld_orch, "resolve_datum", fake_resolve)
    monkeypatch.setattr(wld_orch, "download_noaa_wl_data", fake_download)

    src = tmp_path / "raw"
    cfg = lambda sid: WLDConfig(                                  # noqa: E731
        station_id=sid, wl_source_dir=src,
        output_dir=tmp_path / "out", plots_dir=tmp_path / "plots",
        ntde_start=1983, ntde_end=2001, compare_noaa=False)

    # Compliant file (datum/units/end-year all match the spec): reused.
    _write_station_parquet(src, "1111111", years=35)
    WLDOrchestrator(cfg("1111111")).run()
    assert calls == []

    # Coverage short of the spec's end year: re-downloaded.
    _write_station_parquet(src, "2222222",
                           meta=_station_meta("2222222", end_year=2019), years=35)
    WLDOrchestrator(cfg("2222222")).run()
    assert calls == ["2222222"]

    # Missing file: downloaded.
    WLDOrchestrator(cfg("3333333")).run()
    assert calls == ["2222222", "3333333"]
