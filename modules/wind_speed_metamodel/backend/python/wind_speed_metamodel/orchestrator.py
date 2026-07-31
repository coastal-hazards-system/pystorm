"""Orchestrator - resolve the training record, fit or load the vmax metamodel,
and score the deployment CSV.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from wind_speed_metamodel.config import WSMConfig
from wind_speed_metamodel import io, metamodel


@dataclass
class WSMResult:
    """Outputs of one wind_speed_metamodel run."""
    mode: str
    basin: str
    n_train: int = 0
    loocv_r2: float = float("nan")
    loocv_rmse: float = float("nan")
    model_path: Optional[Path] = None
    metrics_path: Optional[Path] = None
    predictions_path: Optional[Path] = None
    n_predicted: int = 0
    n_input: int = 0
    report: dict = field(default_factory=dict)


class WSMOrchestrator:
    """Runs the vmax metamodel: train on the pre-augmented HURDAT, then deploy."""

    def __init__(self, config: WSMConfig) -> None:
        self.cfg = config
        self.root = Path(__file__).resolve().parents[3]   # module root

    def _resolve(self, p, default: Path, base: Path = None) -> Path:
        """Absolute path for an operator option.

        None -> ``default``. An absolute path is used as-is. A relative path is
        joined to ``base`` (the module root when ``base`` is None).
        """
        if p is None:
            return default
        p = Path(p)
        if p.is_absolute():
            return p
        return (base if base is not None else self.root) / p

    def run(self) -> WSMResult:
        cfg = self.cfg
        input_dir = self._resolve(cfg.input_dir, self.root / "data" / "inputs")
        output_dir = self._resolve(cfg.output_dir, self.root / "data" / "outputs")
        model_dir = self._resolve(cfg.model_dir, self.root / "data" / "models") \
            if cfg.model_dir is not None else None

        res = WSMResult(mode=cfg.mode, basin=cfg.basin)

        # ── Train (or load a cached model) ──────────────────────────────────
        # Both "train" and "both" need a fitted model; "predict" reuses the cache.
        hurdat = io.resolve_hurdat_file(cfg.hurdat_file, input_dir, self.root, cfg.basin)
        print(f"[wsm] training source (pre-augmented HURDAT): {hurdat.name}")
        df_train = io.load_training_frame(hurdat, cfg.basin)
        model, report = metamodel.train_vmax(
            df_train, basin=cfg.basin, vecchia=cfg.vecchia,
            physical_mean=cfg.physical_mean, max_support=cfg.max_support,
            n_neighbors=cfg.n_neighbors, n_cal=cfg.n_cal, n_lhs=cfg.n_lhs,
            seed=cfg.seed, model_dir=model_dir, retrain=cfg.retrain)
        res.n_train = report["n_train"]
        res.loocv_r2 = report["loocv_r2"]
        res.loocv_rmse = report["loocv_rmse"]
        res.model_path = Path(report["model_path"]) if report["model_path"] else None
        res.report = report

        metrics_path = output_dir / f"wsm_vmax_{cfg.basin}_metrics.json"
        res.metrics_path = io.write_metrics(report, metrics_path)

        # ── Predict on the deployment CSV ───────────────────────────────────
        if cfg.mode in ("predict", "both"):
            if cfg.input_csv is None:
                raise ValueError(
                    "mode requires a deployment CSV, but input_csv is not set. "
                    "Point it at a CSV with columns "
                    "[lat, lon, pmin_hpa, trans_kmh, heading_deg].")
            input_csv = self._resolve(cfg.input_csv, input_dir, base=input_dir)
            df_in = io.read_deploy_csv(input_csv)
            df_out = df_in.copy()
            df_out["vmax_kmh"] = metamodel.predict_vmax(model, df_in)
            res.n_input = len(df_out)
            res.n_predicted = int(df_out["vmax_kmh"].notna().sum())

            out_csv = self._resolve(cfg.output_csv,
                                    output_dir / f"wsm_predictions_{cfg.basin}.csv",
                                    base=output_dir)
            res.predictions_path = io.write_predictions(df_out, out_csv)
            print(f"[wsm] predicted vmax for {res.n_predicted:,} of {res.n_input:,} "
                  f"rows -> {res.predictions_path}")

        return res
