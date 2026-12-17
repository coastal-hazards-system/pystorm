"""Resolve station or file inputs and run POT for each series.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing  import Dict, List, Optional, Union

from pystorm_common import read_table_meta, report_outcome

from peaks_over_threshold.config       import POTConfig, PreprocessConfig
from peaks_over_threshold.orchestrator import POTOrchestrator, POTResult

from peaks_over_threshold.preprocessing.orchestrator import (
    PreprocessOrchestrator, PreprocessResult,
)


@dataclass
class PipelineResult:
    """Bundle returned when preprocessing stages run (with or without POT).

    ``pot`` maps each POT target tag to its result - e.g. ``{"dwl": ...,
    "ntr": ...}`` when the chain extracts peaks from both the detrended water
    level and the non-tidal residual.
    """
    preprocess: PreprocessResult
    pot:        dict = field(default_factory=dict)


# The published series POT can extract peaks from: the column each one stores
# its values under, and the config key naming the module that publishes it.
_POT_TARGETS = {"dwl": ("Water Level", "dwl_root"),
                "ntr": ("NTR",         "ntr_root")}

# Keys consumed only by input resolution; not part of POTConfig.
_RESOLUTION_KEYS = ("station_id", "station_ids", "pot_targets", "pot_datums",
                    "pot_overwrite", "dwl_root", "ntr_root", "data_dir",
                    "input_csvs")


def run(config) -> Union[POTResult, PipelineResult, dict]:
    """Extract peaks for one series, or for a batch of stations.

    With upstream stages, return a PipelineResult per station.

    Parameters
    ----------
    config : dict or POTConfig
        A ``POTConfig`` runs one extraction. A dict with ``station_ids``
        resolves one published series per station, target and datum. A dict
        with ``input_csv`` or ``input_csvs`` runs on explicit paths.

    Returns
    -------
    POTResult                when a single series is resolved.
    dict[str, POTResult]     keyed by output stem when several run. A value of
                             None means an up-to-date file was kept.
    """
    if isinstance(config, POTConfig):
        return POTOrchestrator(config).run()

    stages = _resolve_stages(config)
    if stages != ["pot"]:
        return _run_stations(config, stages)
    if isinstance(config, PreprocessConfig):
        raise ValueError("POT-only extraction requires a POTConfig or input path.")
    stations = (_resolve_stations(config) if not config.get("input_csvs")
                and (config.get("dwl_root") or config.get("ntr_root")) else [])
    if not stations:
        paths = config.get("input_csvs")
        if paths:
            out: Dict[str, POTResult] = {}
            for p in paths:
                csv = Path(p)
                if not csv.is_file():
                    raise FileNotFoundError(f"POT input not found: {csv}")
                out[csv.stem] = POTOrchestrator(
                    _as_pot_config(config, {"input_csv": csv})).run()
            return out if len(out) != 1 else next(iter(out.values()))
        return POTOrchestrator(_as_pot_config(config)).run()

    targets = _pot_targets(config)
    datums  = _pot_datums(config)
    overwrite = bool(config.get("pot_overwrite", False))
    multi = len([d for d in datums if d]) > 1

    results: Dict[str, POTResult] = {}
    failures: List[tuple] = []
    requested: List[str] = []
    kept: List[str] = []
    for station in stations:
        if len(stations) > 1:
            print(f"\n[POT] ============= station {station} =============")
        for tag in targets:
            value_col, root_key = _POT_TARGETS[tag]
            # A common datum offset cancels in the residual.
            want = datums if tag == "dwl" else [None]
            if tag != "dwl" and len([d for d in datums if d]) > 1:
                print(f"[POT] {tag}: datum-invariant, so one extraction covers "
                      f"{', '.join(d for d in datums if d)}")
            for datum in want:
                stem = f"{tag}_{station}"
                if multi and datum:
                    stem = f"{tag}_{station}_{datum}"
                requested.append(stem)
                out_dir = _station_dir(config, station)
                try:
                    series = _resolve_series(config, station, tag, root_key,
                                             datum)
                except FileNotFoundError as exc:
                    failures.append((stem, str(exc)))
                    print(f"[POT] !! {stem}: {exc}")
                    continue

                cfg = _as_pot_config(config, {
                    "input_csv":     series,
                    "value_col":     value_col,
                    "vdatum":        datum or "",
                    "output_dir":    out_dir,
                    "base_filename": stem,
                })
                if not overwrite:
                    keep = _up_to_date(cfg)
                    if keep is not None:
                        print(f"[POT] {stem}: kept {keep.name}, already up to "
                              f"date ({_n_peaks(keep)} peaks). Set "
                              f"POT_OVERWRITE = True to recompute.")
                        results[stem] = None
                        kept.append(stem)
                        continue

                print(f"[POT] {stem}: from {Path(series).name}")
                results[stem] = POTOrchestrator(cfg).run()

    report_outcome("POT", requested,
                   [k for k, v in results.items() if v is not None],
                   failures, kept=kept)
    if not results:
        raise RuntimeError(
            "no peak series was produced; the first problem was: "
            + (failures[0][1] if failures else "no inputs were resolved"))
    return results if len(results) != 1 else next(iter(results.values()))


# input resolution
def _resolve_series(config, station: str, tag: str, root_key: str,
                    datum: Optional[str]) -> Path:
    """Resolve one series using the requested units and datum."""
    root = config.get(root_key)
    if root is None:
        raise FileNotFoundError(
            f"no {root_key} is configured, so the {tag!r} series cannot be "
            f"located; set it in the launcher")
    folder = Path(root) / station
    found = _find_series(folder, tag, station, config.get("units"), datum)
    if found is not None:
        return found

    module = "detrended_water_level" if tag == "dwl" else "non_tidal_residual"
    on = f" on {datum}" if datum else ""
    raise FileNotFoundError(
        f"no {tag} series{on} for station {station} under {folder}; run the "
        f"{module} module for this gauge first, or drop it from POT_TARGETS")


def _find_series(folder: Path, kind: str, station: str,
                 units: Optional[str], datum: Optional[str]) -> Optional[Path]:
    """Use the DWL reader for legacy CSV support when installed."""
    try:
        from detrended_water_level.io import find_series
    except ModuleNotFoundError as exc:
        if exc.name != "detrended_water_level":
            raise
        matches = []
        for path in folder.glob(f"{kind}_{station}_*.parquet"):
            meta = read_table_meta(path) or {}
            if units and meta.get("unit_label") != units:
                continue
            if datum and meta.get("datum_label") != datum:
                continue
            matches.append(path)
        return max(matches, key=lambda path: path.stat().st_mtime, default=None)
    return find_series(folder, kind, station, unit_label=units, datum_label=datum)


def _station_dir(config, station: str) -> Path:
    """Where this station's peak files are written."""
    if config.get("output_dir") is not None:
        return Path(config["output_dir"]) / station
    base = config.get("data_dir")
    if base is None:
        raise ValueError("station mode needs data_dir to place its outputs")
    return Path(base) / "outputs" / station


def _resolve_stations(config) -> List[str]:
    """Stations to process: ``station_ids`` (list or str), or none."""
    if not isinstance(config, dict):
        return []
    s = config.get("station_ids", config.get("station_id"))
    if s is None:
        return []
    return [str(s)] if isinstance(s, str) else [str(x) for x in s]


def _pot_targets(config) -> List[str]:
    """Validate and order the requested targets."""
    raw = (config.get("pot_targets", "both") if isinstance(config, dict)
           else "both")
    if isinstance(raw, str):
        items = list(_POT_TARGETS) if raw.lower().strip() == "both" else [raw]
    else:
        items = list(raw)
    items = [str(x).lower().strip() for x in items]
    bad = [x for x in items if x not in _POT_TARGETS]
    if bad:
        raise ValueError(
            f"pot_targets must be 'dwl', 'ntr', 'both', or a list of those; "
            f"got {bad}")
    return [t for t in _POT_TARGETS if t in set(items)]


def _pot_datums(config) -> List[Optional[str]]:
    """Vertical datums to extract on.

    Naming one datum keeps the canonical output name the downstream modules
    read. Naming several tags each file with its datum, because one name for
    two datums would overwrite one set of peaks with the other.
    """
    raw = config.get("pot_datums") if isinstance(config, dict) else None
    if raw is None:
        return [None]                      # whatever the store holds
    items = [raw] if isinstance(raw, str) else list(raw)
    out: List[Optional[str]] = []
    for d in items:
        d = str(d).strip()
        if d and d not in out:
            out.append(d)
    if not out:
        raise ValueError(
            "no datum was requested; set POT_DATUMS to one or more of "
            '"MSL", "NAVD88", ...')
    return out


def _up_to_date(cfg: POTConfig) -> Optional[Path]:
    """Reuse only complete outputs from the same source and extraction settings."""
    out = cfg.output_dir / f"{cfg.base_filename}_pot.parquet"
    plot = cfg.plots_dir / f"{cfg.base_filename}_pot.png"
    if not out.is_file() or not plot.is_file():
        return None
    if cfg.write_csv and not out.with_suffix(".csv").is_file():
        return None
    if cfg.input_csv.stat().st_mtime_ns > out.stat().st_mtime_ns:
        return None
    meta = read_table_meta(out) or {}
    if (meta.get("source_series") != cfg.input_csv.name
            or meta.get("extraction_settings") != cfg.extraction_settings()):
        return None
    return out


def _n_peaks(path: Path) -> str:
    """Peak count of an existing file, for the message. Never fatal."""
    try:
        if Path(path).suffix.lower() == ".parquet":
            import pandas as pd
            return str(len(pd.read_parquet(path)))
        with Path(path).open("r", encoding="utf-8") as fh:
            return str(max(sum(1 for _ in fh) - 1, 0))
    except OSError:
        return "?"


def _as_pot_config(config: dict, overrides: Optional[dict] = None) -> POTConfig:
    """Build a POTConfig from the launcher dict plus per-series overrides."""
    data = {k: v for k, v in config.items() if k not in _RESOLUTION_KEYS}
    data.update(overrides or {})
    return POTConfig(**data)


def _run_stations(config, stages):
    stations = _resolve_stations(config)
    data_dir = _data_dir(config)
    if not stations:
        return _run_chain(config, stages)        # dirs already in config

    results: dict = {}
    for idx, st in enumerate(stations):
        if len(stations) > 1:
            print(f"\n[POT] ===================== station {st} =====================")
        results[st] = _run_chain(
            _station_config(config, st, data_dir, idx, len(stations)), stages)
    return results if len(results) != 1 else next(iter(results.values()))


def _run_chain(config, stages) -> PipelineResult:
    """Run the preprocessing chain (+ optional POT) for one station's config."""
    pre_cfg = config if isinstance(config, PreprocessConfig) else PreprocessConfig(**config)
    pre = PreprocessOrchestrator(pre_cfg).run()

    pot_results: dict = {}
    if "pot" in stages:
        # Extract peaks from every processed series the chain produced: the
        # detrended water level (dwl_*_pot.csv) and the NTR (ntr_*_pot.csv).
        targets = []
        if "detrend" in stages:
            targets.append(("dwl", pre.detrended_path, "Water Level"))
        if "ntr" in stages:
            targets.append(("ntr", pre.ntr_path, "NTR"))
        if not targets:                      # e.g. stages=["download","pot"]
            cfg_input = config.get("input_csv") if isinstance(config, dict) else None
            targets.append(("input", cfg_input, config.get("value_col", "NTR")
                            if isinstance(config, dict) else "NTR"))

        for tag, csv, value_col in targets:
            metadata = read_table_meta(Path(csv)) if csv and tag != "input" else {}
            metadata = metadata or {}
            pot_cfg = _as_pot_config(dict(config), overrides={
                "units": metadata.get("unit_label") or pre_cfg.units,
                "vdatum": "" if tag == "ntr" else metadata.get("datum_label") or pre_cfg.vdatum,
                "base_filename": f"ntr_{pre_cfg.station_id}" if tag == "ntr" else Path(csv).stem,
                "input_csv":    csv,
                "datetime_col": pre_cfg.datetime_col,
                "value_col":    value_col,
            })
            pot_results[tag] = POTOrchestrator(pot_cfg).run()

    return PipelineResult(preprocess=pre, pot=pot_results)


def _data_dir(config) -> Optional[Path]:
    """Base data dir for per-station folder derivation, if provided."""
    if isinstance(config, dict) and config.get("data_dir"):
        return Path(config["data_dir"])
    return None


# Config values that may be given per station (a list parallel to station_ids)
# or as a single value applied to every station.
_PER_STATION_KEYS = ("ntde_start", "ntde_end", "detrend_slope")


def _station_config(config: dict, station: str, data_dir: Optional[Path],
                    idx: int, n_stations: int) -> dict:
    """Per-station config: derived data folders + per-station resolved values.

    Resolves the tidal epoch (``ntde_start``/``ntde_end``) and the optional
    sea-level slope override (``detrend_slope``) for this station - each may be
    a single value used for all stations or a list parallel to ``station_ids``.
    """
    cfg = dict(config)
    cfg["station_id"] = station
    for key in _PER_STATION_KEYS:
        if key in config:
            cfg[key] = _per_station(config, key, idx, n_stations)
    if data_dir is not None:
        # Raw gauge data lives in the WLD module's managed store (POT points
        # to WLD, never the reverse); processed/output files stay POT-local.
        raw_store = Path(config["raw_store"]) if config.get("raw_store") \
            else data_dir / "inputs" / "raw"
        cfg["raw_dir"]       = raw_store / station
        cfg["processed_dir"] = data_dir / "inputs" / "processed" / station
        cfg["output_dir"]    = data_dir / "outputs" / station       # data files, per station
        cfg["plots_dir"]     = data_dir / "outputs" / "plots"        # plots, shared
    return cfg


def _per_station(config: dict, key: str, idx: int, n_stations: int):
    """Resolve a possibly-per-station config value for the station at ``idx``.

    ``config[key]`` may be a single value - used for every station, including
    in batch - or a list/tuple parallel to ``station_ids`` giving one value per
    station. A list whose length does not match the station count is a
    configuration error.
    """
    v = config.get(key)
    if isinstance(v, (list, tuple)):
        if len(v) != n_stations:
            raise ValueError(
                f"{key} has {len(v)} entries but there are {n_stations} "
                f"station(s). Provide a single {key} (used for all stations) "
                f"or exactly one per station (parallel to station_ids).")
        return v[idx]
    return v


def _resolve_stages(config) -> list:
    """Stages list in canonical order; default ``["pot"]``."""
    if isinstance(config, PreprocessConfig):
        return list(config.stages)
    stages = config.get("stages") if isinstance(config, dict) else None
    if not stages:
        return ["pot"]
    if isinstance(stages, str):
        stages = [stages]
    order = ("download", "detrend", "ntr", "pot")
    unknown = set(stages).difference(order)
    if unknown:
        raise ValueError(f"Unknown POT stages: {sorted(unknown)}")
    return [s for s in order if s in stages]
