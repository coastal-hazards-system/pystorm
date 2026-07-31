"""api_wind_speed_metamodel - orchestrator entry (CyHAN v2.2 5.3).

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Non-user-facing realization of the Python Orchestration role. The launcher
``run_wind_speed_metamodel.py`` imports ``run`` from here with the operator-edited
option dict and invokes it. No user options live here.

Public API
----------
  run(config)  ->  WSMResult
"""

from __future__ import annotations

from typing import Union

from wind_speed_metamodel.config import WSMConfig
from wind_speed_metamodel.orchestrator import WSMOrchestrator, WSMResult


def run(config: Union[dict, WSMConfig]) -> WSMResult:
    """Train the vmax metamodel and/or score the deployment CSV.

    Parameters
    ----------
    config : dict | WSMConfig
        Operator configuration (see WSMConfig). A plain dict is validated into a
        WSMConfig; extra keys are ignored.

    Returns
    -------
    WSMResult
        Training skill (LOOCV), the cached model path, and the predictions path.
    """
    cfg = config if isinstance(config, WSMConfig) else WSMConfig(**config)
    return WSMOrchestrator(cfg).run()
