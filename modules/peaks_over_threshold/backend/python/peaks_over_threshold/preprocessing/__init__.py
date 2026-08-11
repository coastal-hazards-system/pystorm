"""preprocessing - upstream NTR-pipeline engines for the POT module.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Clean, independently usable engines that build the non-tidal-residual (NTR)
time series the POT extractor consumes:

  estimate_ntr            NTR = detrended water level - interpolated tide

Neither downloading nor detrending is hosted here: both live in the sibling
``water_level_detrending`` (WLD) module (datum-aware NOAA download with
sidecar metadata; NOAA CO-OPS 053 monthly GLS trend fit + trend subtraction).
``preprocessing.orchestrator`` imports the WLD engines when the ``download``
or ``detrend`` stage runs. The stage orchestration that wires everything into
the download -> detrend -> ntr chain lives in ``preprocessing.orchestrator``;
these functions themselves do no cross-stage sequencing.
"""

from .ntr import estimate_ntr

__all__ = [
    "estimate_ntr",
]
