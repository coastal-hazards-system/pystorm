"""wind_speed_metamodel - Gaussian-process metamodel for maximum sustained wind.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Trains a universal-kriging GP surrogate that predicts the maximum sustained wind
(vmax, km/h) from five track predictors [lat, lon, pmin_hpa, trans_kmh,
heading_deg], self-trained on the pre-augmented NHC HURDAT2 best track, and
scores a deployment CSV of those inputs.
"""

from wind_speed_metamodel.config import WSMConfig
from wind_speed_metamodel.orchestrator import WSMOrchestrator, WSMResult
from wind_speed_metamodel import features, metamodel, io

__all__ = [
    "WSMConfig",
    "WSMOrchestrator",
    "WSMResult",
    "features",
    "metamodel",
    "io",
]
