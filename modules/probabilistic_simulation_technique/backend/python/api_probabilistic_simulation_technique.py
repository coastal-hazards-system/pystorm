"""api_probabilistic_simulation_technique - orchestrator entry (CyHAN v2.2 §5.3).

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Non-user-facing realization of the Python Orchestration role (§4.2).
``run_probabilistic_simulation_technique.py`` at the module root imports
``run`` from this file with the operator-edited configuration and invokes it.
No user-facing options live here; no orchestration logic lives in the launcher.

Input resolution
----------------
``run`` resolves the POT input(s) from the config's ``input_mode`` before
handing each to ``PSTOrchestrator``:

  "path"    - one POT CSV at ``input_csv``.
  "station" - POT file(s) from the peaks_over_threshold module's outputs for
              ``station_id``, selected by ``targets`` ("dwl"/"ntr"/"both"):
              ``<pot_outputs_dir>/<station>/<target>_<station>_pot.csv``.

The substantive workflow lives in the ``probabilistic_simulation_technique/``
package (per §5.3 expansion).

Public API
----------
  run(config)  ->  PSTResult | dict[str, PSTResult]
"""

from pathlib import Path
from typing  import Dict, List, Optional, Tuple, Union

from pystorm_common import report_outcome

from probabilistic_simulation_technique.config       import PSTConfig
from probabilistic_simulation_technique.orchestrator import (
    PSTOrchestrator, PSTResult,
)

_VALID_TARGETS = ("dwl", "ntr")
# Keys consumed only by input resolution; not part of PSTConfig.
# Units the input resolver could not find, reported after the run.
_MISSING: List[Tuple[str, str]] = []

_RESOLUTION_KEYS = ("input_mode", "pot_outputs_dir", "pot_inputs_dir",
                    "pst_datums", "dwl_root", "ntr_root",
                    "use_measured_record", "station_id",
                    "station_ids", "input_csvs", "targets", "target_ylabels")


def run(config) -> Union[PSTResult, Dict[str, PSTResult]]:
    """Execute one or more PST jobs.

    Parameters
    ----------
    config : dict or PSTConfig
        A ``PSTConfig`` (or a dict with no ``input_mode``) runs PST once on
        ``input_csv``. A dict with ``input_mode="station"`` resolves one POT
        file per requested target and runs PST on each.

    Returns
    -------
    PSTResult                when a single input is resolved.
    dict[str, PSTResult]     keyed by target tag when several run (e.g. both
                             "dwl" and "ntr").
    """
    if isinstance(config, PSTConfig):
        return PSTOrchestrator(config).run()

    inputs   = _resolve_inputs(config)
    base_out = config.get("output_dir")
    results: Dict[str, PSTResult] = {}
    for tag, csv, station, datum in inputs:
        overrides = {"input_csv": csv}
        # Data files go to data/outputs/<station>/ per station; plots stay in
        # the shared plots_dir (data/outputs/plots) for every run.
        if station and base_out is not None:
            overrides["output_dir"] = Path(base_out) / station
        # Figure-title subject, e.g. "8761724 (dwl)" (station mode only).
        if station:
            overrides["title_tag"] = f"{station} ({tag.split('_', 1)[0]})"
        # The orchestrator resolves record length from the explicit value,
        # the POT footer or the continuous series.
        ylabel = _ylabel_for(config, tag)
        if ylabel is not None:
            overrides["y_axis_label"] = ylabel
        series = config.get("source_series_path") or _resolve_source_series(
            config, tag, csv, station)
        if series is not None:
            overrides["source_series_path"] = series
        if (config.get("use_measured_record") and not config.get("record_csv")
                and series is not None):
            overrides["record_csv"] = series
        print(f"[PST] === target '{tag}': {csv.name} ===")
        results[tag] = PSTOrchestrator(_as_pst_config(config, overrides)).run()

    report_outcome("PST", [t for t, *_ in inputs] + [m for m, _ in _MISSING],
                   list(results), list(_MISSING))
    return next(iter(results.values())) if len(results) == 1 else results


# input resolution
def _resolve_inputs(config: dict
                    ) -> List[Tuple[str, Path, Optional[str], Optional[str]]]:
    """Resolve POT input(s) as ``[(tag, path, station, datum), ...]``.

    ``station`` is the station id in station mode (drives the per-station output
    folder) or ``None`` in path mode; ``datum`` is the requested datum in
    station mode or ``None`` (path mode, or a datum-invariant target). Both
    modes return the same four fields, so ``run`` unpacks one shape.
    """
    mode = str(config.get("input_mode", "path")).lower().strip()

    if mode == "path":
        # One path (input_csv) or many (input_csvs) - the latter enables CLI
        # batch processing over explicit absolute paths.
        paths = list(config.get("input_csvs") or [])
        if not paths and config.get("input_csv") is not None:
            paths = [config["input_csv"]]
        if not paths:
            raise ValueError("path mode requires 'input_csv' or 'input_csvs'")
        resolved: List[Tuple[str, Path, Optional[str], Optional[str]]] = []
        for p in paths:
            csv = Path(p)
            if not csv.is_file():
                raise FileNotFoundError(f"PST input not found: {csv}")
            resolved.append((csv.stem, csv, None, None))
        _MISSING.clear()
        return resolved

    if mode == "station":
        base     = Path(config["pot_outputs_dir"])
        stations = _resolve_stations(config)
        if not stations:
            raise ValueError("station mode requires 'station_ids' (or 'station_id')")
        targets  = _parse_targets(config.get("targets", "both"))
        datums   = _pst_datums(config)
        multi    = len([d for d in datums if d]) > 1
        resolved = []
        missing  = []
        for station in stations:                 # batch: one or many stations
            for t in targets:                    # each requested series
                # Residuals are independent of the water level datum.
                want = datums if t == "dwl" else [None]
                if t != "dwl" and len([d for d in datums if d]) > 1:
                    print(f"[PST] {t}: datum-invariant, so one run covers "
                          f"{', '.join(d for d in datums if d)}")
                for datum in want:
                    # POT may include units and datum in the processed series stem.
                    folder = base / station
                    prefix = f"{t}_{station}"
                    names = []
                    for ext in ("parquet", "csv"):
                        if datum:
                            names.append(f"{prefix}_{datum}_pot.{ext}")
                        pattern = f"{prefix}_*_{datum}_pot.{ext}" if datum else f"{prefix}_*_pot.{ext}"
                        matches = sorted(f.name for f in folder.glob(pattern) if f.is_file())
                        if len(matches) > 1 and not (folder / f"{prefix}_pot.{ext}").is_file():
                            raise ValueError(f"Ambiguous POT files for {prefix}: {matches}. Use path mode.")
                        if len(matches) == 1:
                            names.extend(matches)
                        if not (multi and datum):
                            names.append(f"{prefix}_pot.{ext}")
                    # Process a single untagged file only once when no tagged files exist.
                    if (multi and datum == datums[0]
                            and any((folder / f"{prefix}_pot.{ext}").is_file()
                                    for ext in ("parquet", "csv"))
                            and not any(folder.glob(f"{prefix}_*_pot.*"))):
                        names.extend([f"{prefix}_pot.parquet", f"{prefix}_pot.csv"])
                        datum = None
                    tag = (f"{t}_{station}_{datum}" if (multi and datum)
                           else f"{t}_{station}")
                    for name in names:
                        csv = base / station / name
                        if csv.is_file():
                            resolved.append((tag, csv, station, datum))
                            break
                    else:
                        on = f" on {datum}" if datum else ""
                        missing.append((tag,
                            f"no {t} peak file{on} for station {station} under "
                            f"{base / station}; expected "
                            f"{' or '.join(names)}. Run peaks_over_threshold "
                            f"for this gauge and datum first, or drop it from "
                            f"PST_DATUMS."))
        if not resolved:
            raise FileNotFoundError(
                "PST found no peak files to run on. First problem: "
                + (missing[0][1] if missing else "no inputs were requested"))
        _MISSING.clear()
        _MISSING.extend(missing)
        return resolved

    raise ValueError(f"input_mode must be 'station' or 'path'; got {mode!r}")



def _resolve_source_series(config: dict, tag: str, pot_path: Path, station):
    """Match the series named by the POT footer or the processed series stem."""
    from pystorm_common import read_table_meta
    name = (read_table_meta(pot_path) or {}).get("source_series")
    target = tag.split("_", 1)[0]
    root = config.get("dwl_root" if target == "dwl" else "ntr_root")
    inputs = config.get("pot_inputs_dir")
    roots = [Path(root)] if root else []
    if inputs and Path(inputs) / "processed" not in roots:
        roots.append(Path(inputs) / "processed")
    stem = pot_path.stem.removesuffix("_pot")
    names = [Path(name).name] if name else [stem + ext for ext in (".parquet", ".csv")]
    for folder in roots:
        for filename in names:
            if station is not None:
                hit = folder / station / filename
                if hit.is_file():
                    return hit
            else:
                hits = [f for f in folder.glob("*/*") if f.name == filename and f.is_file()]
                if len(hits) == 1:
                    return hits[0]
    return None


def _pst_datums(config: dict) -> List[Optional[str]]:
    """Vertical datums to simulate on, in the order requested.

    Each datum is a separate run over its own peak file and writes its own
    curves, because a hazard curve is a statement about levels on one datum and
    two datums are two different curves. Deduplicated, so a repeated entry
    cannot silently do the same work twice; an empty selection is an error
    rather than a run that quietly produces nothing.
    """
    raw = config.get("pst_datums")
    if raw is None:
        return [None]                      # whatever the peak folder holds
    items = [raw] if isinstance(raw, str) else list(raw)
    out: List[Optional[str]] = []
    for d in items:
        d = str(d).strip()
        if d and d not in out:
            out.append(d)
    if not out:
        raise ValueError(
            "no datum was requested; set PST_DATUMS to one or more of "
            '"MSL", "NAVD88", ...')
    return out


def _resolve_stations(config: dict) -> List[str]:
    """Stations to process: ``station_ids`` (list/str) or legacy ``station_id``."""
    s = config.get("station_ids", config.get("station_id"))
    if s is None:
        return []
    return [str(s)] if isinstance(s, str) else [str(x) for x in s]


def _parse_targets(targets) -> List[str]:
    """Normalize ``targets`` to a canonical ``['dwl', 'ntr']``-ordered list."""
    if isinstance(targets, (list, tuple)):
        items = [str(x).lower().strip() for x in targets]
    else:
        t = str(targets).lower().strip()
        items = list(_VALID_TARGETS) if t == "both" else [t]

    bad = [x for x in items if x not in _VALID_TARGETS]
    if bad:
        raise ValueError(
            f"targets must be 'dwl', 'ntr', or 'both'; got {bad}")
    return [t for t in _VALID_TARGETS if t in set(items)]   # canonical, deduped


def _ylabel_for(config: dict, tag: str):
    """Per-target y-axis label (station mode) falling back to ``y_axis_label``."""
    labels = config.get("target_ylabels") or {}
    for key in (tag, tag.split("_", 1)[0]):    # match "dwl_8518750" or "dwl"
        if key in labels:
            return labels[key]
    return config.get("y_axis_label")


def _as_pst_config(config: dict, overrides: dict) -> PSTConfig:
    """Build a PSTConfig from the launcher dict + per-run overrides."""
    data = {k: v for k, v in config.items() if k not in _RESOLUTION_KEYS}
    data.update(overrides)
    return PSTConfig(**data)
