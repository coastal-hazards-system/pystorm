"""features - feature engineering for the maximum-wind (vmax) GP metamodel.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

The metamodel predicts the maximum sustained wind (response = vmax, km/h) from
the five track predictors the operator supplies:

    [lat, lon, pmin_hpa, trans_kmh, heading_deg]

Heading is a circular quantity that wraps at +/-180 degrees, so it enters the
GP as its sine and cosine rather than as a raw angle (the same convention the
sibling AHD Cp / Rmax metamodels use). The operator-facing input schema keeps a
single ``heading_deg`` column; the wrap-free expansion happens here:

    model features = [lat, lon, pmin_hpa, trans_kmh, sin Hd, cos Hd]

The physical-mean kriging trend is anchored on the wind-pressure relationship
(vmax rises as central pressure falls) plus a latitude term, mirroring the Cp
metamodel in reverse.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Operator-facing input columns (the deployment CSV schema) and the response.
INPUT_COLUMNS = ["lat", "lon", "pmin_hpa", "trans_kmh", "heading_deg"]
RESPONSE_COLUMN = "vmax_kmh"

# Physical clamp on the imputed / predicted maximum wind (km/h). 0 km/h is the
# floor; 400 km/h sits well above the strongest analyzed Atlantic winds and
# guards against pathological extrapolation.
VMAX_MIN, VMAX_MAX = 0.0, 400.0

# Trend-column indices into the 6-column model-feature matrix built below.
# Linear [pmin_hpa, lat] with a quadratic pmin_hpa term: a wind-pressure mean the
# GP models the residual around, for better tail extrapolation than a constant.
VMAX_TREND_LINEAR = [2, 0]     # pmin_hpa, lat
VMAX_TREND_QUAD = [2]          # pmin_hpa


def _sincos(df: pd.DataFrame):
    h = np.deg2rad(df["heading_deg"].to_numpy(float))
    return np.sin(h), np.cos(h)


def _stack(*cols) -> np.ndarray:
    return np.column_stack([np.asarray(c, float) for c in cols])


def vmax_features(df: pd.DataFrame) -> np.ndarray:
    """Build the 6-column model-feature matrix from the 5 operator inputs.

    Columns: [lat, lon, pmin_hpa, trans_kmh, sin Hd, cos Hd].
    """
    s, c = _sincos(df)
    return _stack(df["lat"], df["lon"], df["pmin_hpa"], df["trans_kmh"], s, c)


def finite_rows(X: np.ndarray) -> np.ndarray:
    """Boolean mask of rows whose every feature is finite."""
    return np.isfinite(X).all(axis=1)
