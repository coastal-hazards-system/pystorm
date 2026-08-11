"""api_water_level_detrending - orchestrator entry (CyHAN v2.2 5.3).

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Receives the launcher's option dict, validates it into ``WLDConfig`` runs (one
per station), and executes them. No user options live here.

Public API
----------
  run(config)  ->  WLDResult | dict[str, WLDResult]
"""

from pathlib import Path
from typing  import Optional, Union

from water_level_detrending.config       import WLDConfig
from water_level_detrending.orchestrator import WLDOrchestrator, WLDResult


# Config values that may be given per station (a list parallel to station_ids)
# or as a single value applied to every station.
_PER_STATION_KEYS = ("ntde_start", "ntde_end", "slope_per_year", "level_shifts")


def run(config) -> Union[WLDResult, dict]:
    """Execute the detrending workflow for one series or a station batch.

    Parameters
    ----------
    config : dict | WLDConfig
        Job configuration. A ``WLDConfig`` (or a dict with ``wl_csv`` set and
        no ``station_ids``) runs a single series. A dict with ``station_ids``
        batches over stations against the managed store ``wl_source_dir``
        (spec-driven automatic acquisition), with each output folder derived
        as ``<data_dir>/outputs/<station>``.

    Returns
    -------
    WLDResult
        A single-series run (or a batch of size one).
    dict[str, WLDResult]
        A batch over ``station_ids``, keyed by station.
    """
    if isinstance(config, WLDConfig):
        return WLDOrchestrator(config).run()

    stations = _resolve_stations(config)
    if not stations:
        return WLDOrchestrator(WLDConfig(**config)).run()

    results: dict = {}
    for idx, st in enumerate(stations):
        if len(stations) > 1:
            print(f"\n[WLD] ===================== station {st} =====================")
        results[st] = WLDOrchestrator(
            WLDConfig(**_station_config(config, st, idx, len(stations)))).run()
    return results if len(results) != 1 else next(iter(results.values()))


# ── helpers ────────────────────────────────────────────────────────────────
def _resolve_stations(config: dict) -> list:
    """Stations to process: ``station_ids`` (list/str), or none for path mode."""
    s = config.get("station_ids", config.get("station_id"))
    if s is None:
        return []
    return [str(s)] if isinstance(s, str) else [str(x) for x in s]


def _station_config(config: dict, station: str, idx: int, n: int) -> dict:
    """Per-station config: derived paths + per-station resolved values."""
    cfg = dict(config)
    cfg["station_id"] = station
    for key in _PER_STATION_KEYS:
        if key in config:
            cfg[key] = _per_station(config, key, idx, n)

    # Station batches run against the managed store (wl_source_dir); the
    # orchestrator derives each gauge's file and applies the acquisition spec.
    if config.get("wl_source_dir") is None and cfg.get("wl_csv") is None:
        raise ValueError("station batch needs wl_source_dir (or per-run wl_csv)")

    data_dir: Optional[Path] = (Path(config["data_dir"])
                                if config.get("data_dir") else None)
    if data_dir is not None:
        cfg["output_dir"] = data_dir / "outputs" / station     # data files, per station
        cfg["plots_dir"]  = data_dir / "outputs" / "plots"      # plots, shared
    return cfg


def _per_station(config: dict, key: str, idx: int, n_stations: int):
    """Resolve a possibly-per-station config value for the station at ``idx``.

    ``config[key]`` may be a single value - used for every station, including
    in batch - or a list/tuple parallel to ``station_ids`` giving one value per
    station. A list whose length does not match the station count is a
    configuration error. (``level_shifts`` is itself a list per station, so a
    single shared value must be a flat list of shift dates and a per-station
    value a list of lists.)
    """
    v = config.get(key)
    if key == "level_shifts":
        if v and isinstance(v, (list, tuple)) and isinstance(v[0], (list, tuple)):
            if len(v) != n_stations:
                raise ValueError(
                    f"level_shifts has {len(v)} entries but there are "
                    f"{n_stations} station(s)")
            return list(v[idx])
        return list(v or [])
    if isinstance(v, (list, tuple)):
        if len(v) != n_stations:
            raise ValueError(
                f"{key} has {len(v)} entries but there are {n_stations} "
                f"station(s). Provide a single {key} (used for all stations) "
                f"or exactly one per station (parallel to station_ids).")
        return v[idx]
    return v
