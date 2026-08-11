"""test_preprocessing - tests for the NTR-pipeline engines.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Validates: (1) NTR removes the tide so only the residual remains; (2) the
detrend stage, which points to the water_level_detrending (WLD) module,
produces a detrended series with no residual trend; (3) the stage list
canonicalizes/dedups in execution order.

The detrend/trend engines themselves are tested in the WLD module's own test
suite; here only the POT-side wiring is exercised. The download stage is
network-bound and not exercised here.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_MODULE_ROOT = Path(__file__).resolve().parents[1]
_PKG_PATH    = _MODULE_ROOT / "backend" / "python"
if str(_PKG_PATH) not in sys.path:
    sys.path.insert(0, str(_PKG_PATH))

from peaks_over_threshold import PreprocessConfig, estimate_ntr
from peaks_over_threshold.preprocessing.orchestrator import PreprocessOrchestrator

SECONDS_PER_YEAR = 365.2425 * 24 * 3600.0


def _epoch_seconds(idx: pd.DatetimeIndex) -> np.ndarray:
    """Resolution-independent epoch seconds for a DatetimeIndex."""
    return idx.to_numpy("datetime64[s]").astype("int64").astype(float)


def _synthetic_wl(slope_per_year=0.003, noise=0.05, seed=0, years=3,
                  start="2000-01-01"):
    """Hourly, MSL-referenced (~0 mean) water level: linear trend + tide + noise."""
    rng = np.random.default_rng(seed)
    t   = pd.date_range(start, periods=int(years * 8766), freq="h")
    sec = _epoch_seconds(t)
    trend = slope_per_year / SECONDS_PER_YEAR * (sec - sec.mean())
    tide  = 0.5 * np.sin(2 * np.pi * sec / 44712) + 0.2 * np.sin(2 * np.pi * sec / 86400)
    wl    = trend + tide + rng.normal(0, noise, len(t))
    return pd.DataFrame({"datetime": t, "value": wl})


# ---------------------------------------------------------------------------
# NTR
# ---------------------------------------------------------------------------
def test_estimate_ntr_removes_tide():
    wl = _synthetic_wl(slope_per_year=0.0, noise=0.05)

    # 6-minute tide identical in form to the embedded tide.
    tt   = pd.date_range(wl["datetime"].iloc[0], wl["datetime"].iloc[-1], freq="6min")
    tsec = _epoch_seconds(tt)
    tide = 0.5 * np.sin(2 * np.pi * tsec / 44712) + 0.2 * np.sin(2 * np.pi * tsec / 86400)
    tide_df = pd.DataFrame({"datetime": tt, "value": tide})

    ntr = estimate_ntr(wl, tide_df)
    assert list(ntr.columns) == ["datetime", "wl", "tide", "ntr"]
    # Tide variance (~0.38 std) removed; only the ~0.05 noise should remain.
    assert np.nanstd(ntr["ntr"]) < 0.1


# ---------------------------------------------------------------------------
# Detrend stage (points to the WLD module)
# ---------------------------------------------------------------------------
def test_detrend_stage_uses_wld_engines(tmp_path):
    # 35 years spanning the 1983-2001 NTDE so the WLD GLS fit is exercised.
    wl = _synthetic_wl(slope_per_year=0.004, years=35, start="1983-01-01", seed=1)
    raw = tmp_path / "raw"; raw.mkdir()
    wl.rename(columns={"datetime": "Date Time", "value": "Water Level"}) \
      .to_csv(raw / "water_level_0000000.csv", index=False)

    cfg = PreprocessConfig(
        stages=["detrend"], station_id="0000000",
        raw_dir=raw, processed_dir=tmp_path / "proc", plots_dir=tmp_path / "plots",
        ntde_start=1983, ntde_end=2001,
    )
    res = PreprocessOrchestrator(cfg).run()
    assert res.detrended_path.is_file() and res.trend_path.is_file()

    dwl = pd.read_parquet(res.detrended_path)
    sec = _epoch_seconds(pd.DatetimeIndex(pd.to_datetime(dwl["Date Time"])))
    x = (sec - sec.mean()) / SECONDS_PER_YEAR
    resid_slope = np.polyfit(x, dwl["Water Level"].to_numpy(), 1)[0]
    assert abs(resid_slope) < 5e-4          # the 4 mm/yr trend is gone


def test_detrend_stage_slope_override(tmp_path):
    wl = _synthetic_wl(slope_per_year=0.0, years=2)
    raw = tmp_path / "raw"; raw.mkdir()
    wl.rename(columns={"datetime": "Date Time", "value": "Water Level"}) \
      .to_csv(raw / "water_level_0000000.csv", index=False)

    cfg = PreprocessConfig(
        stages=["detrend"], station_id="0000000",
        raw_dir=raw, processed_dir=tmp_path / "proc", plots_dir=tmp_path / "plots",
        ntde_start=2000, ntde_end=2001, detrend_slope=0.01,
    )
    res = PreprocessOrchestrator(cfg).run()
    trend = pd.read_parquet(res.trend_path)
    # An imposed 1 cm/yr slope over ~2 yr spans ~2 cm of trend line.
    span = trend["Water Level"].max() - trend["Water Level"].min()
    assert 0.015 < span < 0.025


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_preprocess_config_canonicalizes_stages(tmp_path):
    cfg = PreprocessConfig(
        stages=["pot", "download", "ntr", "download"],   # unordered + dup
        station_id="8518750",
        raw_dir=tmp_path, processed_dir=tmp_path, plots_dir=tmp_path,
    )
    assert cfg.stages == ["download", "ntr", "pot"]      # canonical order, deduped
