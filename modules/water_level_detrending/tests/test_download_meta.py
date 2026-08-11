"""test_download_meta - datum normalization and sidecar-driven labeling.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Validates: (1) datum spelling normalization (code <-> label) and rejection of
unknown datums; (2) legacy sidecar write/read round trip; (3) the orchestrator
labels figures/reports from the metadata of the data actually downloaded, not
from the config fallbacks; (4) path mode never downloads - a missing file
fails clearly.

resolve_datum and the downloader itself are network-bound and not exercised
here (checked live against 8518750/9755371 during development).
"""

import json

import numpy as np
import pandas as pd
import pytest

from water_level_detrending import WLDConfig, WLDOrchestrator, datum_code, datum_label
from water_level_detrending.io import (convert_series, read_download_meta,
                                       write_download_meta)

SECONDS_PER_YEAR = 365.2425 * 24 * 3600.0


def _write_synthetic_csv(path, years=30, seed=0):
    """Hourly water-level CSV in the NOAA layout, spanning the NTDE."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("1985-01-01", periods=int(years * 8766), freq="h")
    sec = t.to_numpy("datetime64[s]").astype("int64").astype(float)
    y = 0.004 * (sec - sec.mean()) / SECONDS_PER_YEAR + rng.normal(0, 0.05, len(t))
    pd.DataFrame({"Date Time": t, "Water Level": y}).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Datum spelling normalization
# ---------------------------------------------------------------------------
def test_datum_code_and_label_normalization():
    assert datum_code("NAVD88") == "NAVD"
    assert datum_code("navd") == "NAVD"
    assert datum_code("msl") == "MSL"
    assert datum_label("NAVD") == "NAVD88"
    assert datum_label("NAVD88") == "NAVD88"
    assert datum_label("MSL") == "MSL"
    with pytest.raises(ValueError):
        datum_code("EGM96")


# ---------------------------------------------------------------------------
# Sidecar round trip
# ---------------------------------------------------------------------------
def test_sidecar_round_trip(tmp_path):
    csv = tmp_path / "water_level_0000000.csv"
    csv.write_text("Date Time, Water Level\n")
    meta_path = write_download_meta(
        csv, station_id="0000000", product="hourly_height",
        datum="NAVD88", time_zone="GMT", units="metric", years=(1990, 2020))
    assert meta_path.name == "water_level_0000000.meta.json"

    meta = read_download_meta(csv)
    assert meta["datum"] == "NAVD"                # stored as the API code
    assert meta["datum_label"] == "NAVD88"
    assert meta["units"] == "metric"
    assert meta["years"] == [1990, 2020]

    # Corrupt sidecar degrades to None, never an exception.
    meta_path.write_text("{not json")
    assert read_download_meta(csv) is None


# ---------------------------------------------------------------------------
# Orchestrator labeling follows the sidecar
# ---------------------------------------------------------------------------
def test_labels_follow_sidecar(tmp_path):
    csv = _write_synthetic_csv(tmp_path / "water_level_0000000.csv")
    write_download_meta(csv, station_id="0000000", product="hourly_height",
                        datum="NAVD88", time_zone="GMT", units="metric",
                        years=(1985, 2015))
    res = WLDOrchestrator(WLDConfig(
        station_id="0000000", wl_csv=csv,
        output_dir=tmp_path / "out", plots_dir=tmp_path / "plots",
        ntde_start=1983, ntde_end=2001,
        datum="MSL", vdatum="MSL",               # config says MSL ...
        compare_noaa=False,
    )).run()
    report = json.loads(res.report_json.read_text())
    assert report["vdatum"] == "NAVD88"          # ... but the data wins
    assert report["units"] == "m"
    assert report["datum_requested"] == "MSL"


def test_convert_series_datum_and_units():
    """Datum shift is the published separation; units are an exact scaling."""
    df = pd.DataFrame({"datetime": pd.date_range("2000-01-01", periods=4, freq="h"),
                       "value": [1.0, 2.0, 3.0, np.nan]})
    meta = {"unit_label": "m", "datum_label": "MSL",
            "datums": {"epoch": "2002-2006", "units": "meters",
                       "values": {"MSL": 2.025, "NAVD88": 1.682, "MLLW": 1.967}}}

    nav, m2 = convert_series(df, meta, ["value"], datum="NAVD88")
    assert m2["datum_label"] == "NAVD88" and m2["unit_label"] == "m"
    assert np.allclose(nav["value"].dropna(), df["value"].dropna() + 0.343)
    # Round trip returns the original values.
    back, _ = convert_series(nav, m2, ["value"], datum="MSL")
    assert np.allclose(back["value"].dropna(), df["value"].dropna())

    ft, m3 = convert_series(df, meta, ["value"], units="ft")
    assert m3["unit_label"] == "ft" and m3["units"] == "english"
    assert np.allclose(ft["value"].dropna(), df["value"].dropna() / 0.3048)

    # A datum the station does not publish is refused, never guessed.
    with pytest.raises(ValueError, match="datum table lacks"):
        convert_series(df, meta, ["value"], datum="IGLD85")
    # ... and so is a conversion with no table at all.
    with pytest.raises(ValueError):
        convert_series(df, {"unit_label": "m", "datum_label": "MSL"},
                       ["value"], datum="NAVD88")


def test_convert_series_leaves_companion_columns_alone():
    """Only the named value columns are converted (not counts/fractions)."""
    monthly = pd.DataFrame({"year": [2000], "month": [1], "t": [2000.04],
                            "mean": [0.5], "n_valid": [700],
                            "completeness": [0.94], "complete": [True]})
    meta = {"unit_label": "m", "datum_label": "MSL",
            "datums": {"values": {"MSL": 2.025, "NAVD88": 1.682}}}
    out, _ = convert_series(monthly, meta, ["mean"], units="ft", datum="NAVD88")
    assert out["n_valid"].iloc[0] == 700
    assert out["completeness"].iloc[0] == 0.94
    assert out["t"].iloc[0] == 2000.04
    assert abs(out["mean"].iloc[0] - (0.5 + 0.343) / 0.3048) < 1e-12


def test_datum_change_derives_instead_of_downloading(tmp_path, monkeypatch):
    """A units/datum change is served by converting the store, not the network."""
    import water_level_detrending.orchestrator as wld_orch
    from water_level_detrending.io import read_parquet_meta, write_series_parquet
    from test_orchestrator import _synthetic_frame, _station_meta

    src = tmp_path / "raw" / "1234567"
    src.mkdir(parents=True)
    meta = _station_meta("1234567")
    meta["datums"] = {"epoch": "1983-2001", "units": "meters",
                      "values": {"MSL": 1.785, "NAVD88": 1.848, "MLLW": 1.002}}
    write_series_parquet(_synthetic_frame(years=35),
                         src / "water_level_1234567_m_MSL.parquet", meta)

    def no_network(*a, **kw):
        raise AssertionError("download attempted for a derivable conversion")
    monkeypatch.setattr(wld_orch, "download_noaa_wl_data", no_network)
    monkeypatch.setattr(wld_orch, "resolve_datum",
                        lambda sid, req, fb="MSL", **kw: ("NAVD", "NAVD88", False))

    res = WLDOrchestrator(WLDConfig(
        station_id="1234567", wl_source_dir=tmp_path / "raw",
        output_dir=tmp_path / "out", plots_dir=tmp_path / "plots",
        datum="NAVD88", ntde_start=1983, ntde_end=2001, compare_noaa=False)).run()

    derived = src / "water_level_1234567_m_NAVD88.parquet"
    assert derived.is_file()
    dm = read_parquet_meta(derived)
    assert dm["datum_label"] == "NAVD88"
    assert dm["derived_from"] == "water_level_1234567_m_MSL.parquet"
    # Outputs carry the requested datum, and the trend is unchanged by it.
    assert res.detrended_path.name.endswith("_m_NAVD88.parquet")
    assert abs(res.fit.slope - 0.005) < 5e-4

    orig = pd.read_parquet(src / "water_level_1234567_m_MSL.parquet")["Water Level"]
    conv = pd.read_parquet(derived)["Water Level"]
    assert np.allclose(conv - orig, 1.785 - 1.848)


def test_path_mode_never_downloads(tmp_path):
    cfg = WLDConfig(
        station_id="0000000", wl_csv=tmp_path / "missing.csv",
        output_dir=tmp_path / "out", plots_dir=tmp_path / "plots",
        compare_noaa=False,
    )
    with pytest.raises(FileNotFoundError):
        WLDOrchestrator(cfg).run()
