"""metamodel - train and apply the maximum-wind (vmax) GP metamodel.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Thin wrappers around the universal-kriging GP engine (``gp.fit_gp`` /
``GPModel``) specialised for the vmax response. ``train_vmax`` self-trains on the
observed pre-augmented HURDAT fixes (rows with all five predictors and vmax
present); ``predict_vmax`` scores any table carrying the five input columns. A
trained model is cached on disk keyed by a signature of the settings and the
training data, so repeat runs skip the fit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from wind_speed_metamodel.features import (
    RESPONSE_COLUMN, VMAX_MAX, VMAX_MIN, VMAX_TREND_LINEAR, VMAX_TREND_QUAD,
    finite_rows, vmax_features,
)
from wind_speed_metamodel.gp import GPModel, fit_gp


def training_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows usable for training: all 5 features finite AND vmax observed."""
    X = vmax_features(df)
    y = df[RESPONSE_COLUMN].to_numpy(float)
    return finite_rows(X) & np.isfinite(y)


def _cache_path(model_dir, basin: str, y: np.ndarray, settings: dict) -> Optional[Path]:
    """Cache file for the model, keyed by basin and a signature of the settings
    plus a fingerprint of the training response. None disables caching."""
    if model_dir is None:
        return None
    sig_src = dict(settings, n=int(np.size(y)), ysum=round(float(np.nansum(y)), 2))
    sig = hashlib.md5(json.dumps(sig_src, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return Path(model_dir) / f"{basin}_vmax_{sig}.npz"


def train_vmax(
    df: pd.DataFrame, *, basin: str = "atlantic",
    vecchia: bool = True, physical_mean: bool = True,
    max_support: int = 8000, n_neighbors: int = 30,
    n_cal: int = 4000, n_lhs: int = 250, seed: int = 0,
    model_dir=None, retrain: bool = False, verbose: bool = True,
) -> Tuple[GPModel, dict]:
    """Fit (or load from cache) the vmax GP metamodel. Returns (model, report).

    The model is trained only on rows where all five predictors and vmax are
    observed (see ``training_mask``). ``vecchia`` selects the solver: True is the
    nearest-neighbor GP (NNGP, predicts from all training fixes), False the exact
    full GP over a response-stratified support set. With ``physical_mean`` the
    kriging trend follows the wind-pressure relationship instead of a constant.
    """
    tr = training_mask(df)
    X = vmax_features(df)[tr]
    y = df[RESPONSE_COLUMN].to_numpy(float)[tr]

    lin, quad = (VMAX_TREND_LINEAR, VMAX_TREND_QUAD) if physical_mean else ([], [])
    settings = dict(basin=basin, vecchia=vecchia, physical_mean=physical_mean,
                    max_support=max_support, n_neighbors=n_neighbors,
                    n_cal=n_cal, n_lhs=n_lhs, seed=seed, lin=list(lin), q=list(quad))
    path = _cache_path(model_dir, basin, y, settings)

    if path is not None and not retrain and path.exists():
        if verbose:
            print(f"[wsm] loading cached model {path.name}")
        model = GPModel.load(path)
    else:
        if verbose:
            print(f"[wsm] training vmax GP on {int(tr.sum()):,} observed fixes "
                  f"({'NNGP' if vecchia else 'full GP'}, "
                  f"{'physical' if physical_mean else 'constant'} mean) ...")
        model = fit_gp(
            X, y, trend_linear=lin, trend_quad=quad, transform="none",
            vecchia=vecchia, n_neighbors=n_neighbors, max_support=max_support,
            n_cal=n_cal, n_lhs=n_lhs, seed=seed, loocv=True)
        if path is not None:
            model.save(path)

    report = dict(basin=basin, n_train=int(tr.sum()),
                  loocv_r2=float(model.loocv_r2), loocv_rmse=float(model.loocv_rmse),
                  settings=settings, model_path=str(path) if path else None)
    if verbose:
        print(f"[wsm] vmax metamodel: LOOCV R2={model.loocv_r2:.3f} "
              f"RMSE={model.loocv_rmse:.2f} km/h")
    return model, report


def predict_vmax(model: GPModel, df: pd.DataFrame,
                 clamp: Tuple[float, float] = (VMAX_MIN, VMAX_MAX)) -> np.ndarray:
    """Predict vmax (km/h) for every row of ``df`` carrying the five inputs.

    Rows with any missing predictor yield NaN. Predictions are clamped to the
    physical range and rounded to whole km/h (matching the HURDAT house format).
    """
    X = vmax_features(df)
    ok = finite_rows(X)
    out = np.full(len(df), np.nan)
    if ok.any():
        out[ok] = np.round(np.clip(model.predict(X[ok]), *clamp))
    return out
