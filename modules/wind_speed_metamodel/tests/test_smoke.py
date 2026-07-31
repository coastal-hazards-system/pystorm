"""test_smoke - smoke tests for the WSM module.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Validates: (1) config construction and validators; (2) feature engineering
(heading sin/cos, finite-row masking); (3) train + predict on a synthetic record;
(4) deployment-CSV validation; (5) end-to-end WSMOrchestrator run over a tiny
synthetic HURDAT2 file, with the predicted vmax written to CSV.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wind_speed_metamodel.config import WSMConfig
from wind_speed_metamodel import features, metamodel, io


# ---------------------------------------------------------------------------
# (1) Config
# ---------------------------------------------------------------------------

def test_config_defaults_and_normalization():
    cfg = WSMConfig(mode="BOTH", basin="Atlantic")
    assert cfg.mode == "both"
    assert cfg.basin == "atlantic"
    assert cfg.vecchia is True and cfg.physical_mean is True


def test_config_rejects_bad_mode_and_basin():
    with pytest.raises(ValueError):
        WSMConfig(mode="nonsense")
    with pytest.raises(ValueError):
        WSMConfig(basin="indian")


# ---------------------------------------------------------------------------
# (2) Features
# ---------------------------------------------------------------------------

def test_vmax_features_shape_and_heading_expansion():
    df = pd.DataFrame({
        "lat": [25.0, 30.0], "lon": [-80.0, -70.0],
        "pmin_hpa": [960.0, 1000.0], "trans_kmh": [20.0, 15.0],
        "heading_deg": [0.0, 90.0],
    })
    X = features.vmax_features(df)
    assert X.shape == (2, 6)                       # five inputs -> six model features
    # heading 0 deg -> (sin, cos) = (0, 1); 90 deg -> (1, 0)
    assert np.allclose(X[0, 4:], [0.0, 1.0], atol=1e-9)
    assert np.allclose(X[1, 4:], [1.0, 0.0], atol=1e-9)


def test_finite_rows_masks_nan():
    X = np.array([[1.0, 2.0], [np.nan, 3.0]])
    assert features.finite_rows(X).tolist() == [True, False]


# ---------------------------------------------------------------------------
# (3) Train + predict on a synthetic record
# ---------------------------------------------------------------------------

def _synthetic_frame(n: int = 300, seed: int = 1) -> pd.DataFrame:
    """A synthetic fix table with a wind-pressure relationship plus noise."""
    rng = np.random.default_rng(seed)
    pmin = rng.uniform(900.0, 1010.0, n)
    lat = rng.uniform(10.0, 40.0, n)
    lon = rng.uniform(-100.0, -40.0, n)
    trans = rng.uniform(5.0, 40.0, n)
    heading = rng.uniform(-180.0, 180.0, n)
    # vmax rises as pressure falls (a smooth, learnable signal) + mild noise.
    vmax = 20.0 + 3.1 * (1013.0 - pmin) + rng.normal(0, 6, n)
    return pd.DataFrame(dict(lat=lat, lon=lon, pmin_hpa=pmin, trans_kmh=trans,
                             heading_deg=heading, vmax_kmh=vmax))


def test_train_and_predict_recover_signal():
    df = _synthetic_frame()
    model, report = metamodel.train_vmax(
        df, basin="atlantic", max_support=200, n_neighbors=10,
        n_cal=150, n_lhs=20, model_dir=None, verbose=False)
    assert report["n_train"] == len(df)
    assert np.isfinite(report["loocv_r2"])
    assert report["loocv_r2"] > 0.8               # strong signal is recovered

    pred = metamodel.predict_vmax(model, df.drop(columns="vmax_kmh"))
    assert np.isfinite(pred).all()
    assert (pred >= features.VMAX_MIN).all() and (pred <= features.VMAX_MAX).all()


def test_predict_returns_nan_for_missing_inputs():
    df = _synthetic_frame(n=200)
    model, _ = metamodel.train_vmax(
        df, basin="atlantic", max_support=150, n_neighbors=10,
        n_cal=120, n_lhs=15, model_dir=None, verbose=False)
    q = pd.DataFrame({"lat": [25.0], "lon": [-80.0], "pmin_hpa": [np.nan],
                      "trans_kmh": [20.0], "heading_deg": [10.0]})
    assert np.isnan(metamodel.predict_vmax(model, q)[0])


# ---------------------------------------------------------------------------
# (4) Deployment-CSV validation
# ---------------------------------------------------------------------------

def test_read_deploy_csv_requires_input_columns(tmp_path):
    good = tmp_path / "good.csv"
    pd.DataFrame({c: [1.0] for c in features.INPUT_COLUMNS}).to_csv(good, index=False)
    assert list(io.read_deploy_csv(good).columns) == features.INPUT_COLUMNS

    bad = tmp_path / "bad.csv"
    pd.DataFrame({"lat": [1.0], "lon": [2.0]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        io.read_deploy_csv(bad)


# ---------------------------------------------------------------------------
# (5) End-to-end orchestrator run over a synthetic HURDAT2 file
# ---------------------------------------------------------------------------

def _write_synthetic_hurdat(path, n_storms: int = 6, seed: int = 2):
    """Write a minimal HURDAT2 best-track file the parser can read."""
    rng = np.random.default_rng(seed)
    lines = []
    for s in range(1, n_storms + 1):
        nrows = 10
        lines.append(f"AL{s:02d}1990,            TEST{s},{nrows:>6},")
        lat, lon = 15.0 + rng.uniform(0, 5), 60.0 + rng.uniform(0, 5)
        pmin = rng.uniform(915, 1000)
        for k in range(nrows):
            lat += 0.4; lon += 0.3
            pmin += rng.uniform(-4, 4)
            vmax_kt = max(20, (1013.0 - pmin) * 1.6 + rng.normal(0, 5))
            hhmm = (k % 4) * 600
            lines.append(
                f"19900901,{hhmm:>5}, , HU,{lat:5.1f}N,{lon:5.1f}W,"
                f"{int(round(vmax_kt)):4d},{int(round(pmin)):5d},"
                + ",".join(["-999"] * 12) + ",-999,-999")
        # keep pmin in a sane band across the track
        pmin = float(np.clip(pmin, 900, 1010))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_end_to_end_orchestrator(tmp_path):
    import api_wind_speed_metamodel as api

    inputs = tmp_path / "data" / "inputs"
    outputs = tmp_path / "data" / "outputs"
    inputs.mkdir(parents=True)
    hurdat = _write_synthetic_hurdat(inputs / "hurdat2-1990-1990-01011990.txt")
    deploy = inputs / "sample.csv"
    pd.DataFrame({
        "lat": [16.0, 20.0], "lon": [-62.0, -70.0], "pmin_hpa": [950.0, 990.0],
        "trans_kmh": [20.0, 15.0], "heading_deg": [-60.0, 30.0],
    }).to_csv(deploy, index=False)

    result = api.run(dict(
        mode="both", basin="atlantic", hurdat_file=str(hurdat),
        input_csv=str(deploy), input_dir=inputs, output_dir=outputs,
        max_support=200, n_neighbors=10, n_cal=150, n_lhs=20,
        model_dir=None))

    assert result.n_train > 0
    assert result.predictions_path is not None and result.predictions_path.exists()
    out = pd.read_csv(result.predictions_path)
    assert "vmax_kmh" in out.columns
    assert out["vmax_kmh"].notna().all()
    assert (out["vmax_kmh"] >= 0).all()


def test_missing_cpp_kernel_warns_instead_of_degrading_silently():
    """A GP fit on the NumPy path must say so.

    Validates: (1) the import failure is retained rather than swallowed, so the
    reason is recoverable; (2) fit_gp emits a RuntimeWarning when the compiled
    kernel is absent; (3) it stays silent when the kernel is present. The
    fallback returns identical results, only far slower, so without a warning a
    kernel built for another interpreter is indistinguishable from a working
    one.
    """
    import warnings as _w
    import numpy as _np
    from wind_speed_metamodel import gp as _gp

    # (1) availability and the reason are both exposed
    assert isinstance(_gp.have_cpp(), bool)
    if not _gp.have_cpp():
        assert _gp.CPP_KERNEL_IMPORT_ERROR is not None
    else:
        assert _gp.CPP_KERNEL_IMPORT_ERROR is None

    # (2)/(3) warn_if_no_cpp mirrors availability exactly
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        warned = _gp.warn_if_no_cpp()
    assert warned == (not _gp.have_cpp())
    assert len(caught) == (0 if _gp.have_cpp() else 1)
    if caught:
        assert issubclass(caught[0].category, RuntimeWarning)
        assert "_gpm" in str(caught[0].message)

    # a real fit routes through the same guard
    rng = _np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = X[:, 0] * 2.0 + rng.normal(scale=0.05, size=60)
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        _gp.fit_gp(X, y, vecchia=False, max_support=40, n_cal=40,
                   n_lhs=4, n_polish=1, maxiter=5, loocv=False, seed=0)
    kernel_warnings = [c for c in caught
                       if issubclass(c.category, RuntimeWarning)
                       and "_gpm" in str(c.message)]
    assert len(kernel_warnings) == (0 if _gp.have_cpp() else 1)
