"""config - configuration model for the wind_speed_metamodel module.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

A single validated ``WSMConfig`` carries the operator options from the launcher
to the orchestrator. Paths are coerced to ``Path``; ``mode`` and ``basin`` are
normalized to their canonical lower-case values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from pydantic import BaseModel, field_validator

MODES = ("train", "predict", "both")
BASINS = ("atlantic", "pacific")


class WSMConfig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    # ── Run mode ────────────────────────────────────────────────────────────
    # "train"   - fit (or refresh) the metamodel from the pre-augmented HURDAT record
    # "predict" - load the cached model and score the deployment CSV
    # "both"    - ensure a trained model, then score the deployment CSV
    mode: str = "both"

    # ── Training source ─────────────────────────────────────────────────────
    # Ocean basin whose pre-augmented HURDAT record trains the model.
    basin: str = "atlantic"
    # Explicit raw HURDAT2 text file (absolute, or relative to input_dir). None
    # resolves the newest hurdat2-*.txt under input_dir, then the sibling
    # augmented_hurricane_database module's data/inputs.
    hurdat_file: Optional[Union[str, Path]] = None

    # ── Deployment I/O ──────────────────────────────────────────────────────
    # CSV of inputs [lat, lon, pmin_hpa, trans_kmh, heading_deg]; predictions add
    # a vmax_kmh column. Required for mode "predict"/"both".
    input_csv: Optional[Union[str, Path]] = None
    # Output CSV path; None -> output_dir / "wsm_predictions_<basin>.csv".
    output_csv: Optional[Union[str, Path]] = None

    input_dir: Path = Path("data/inputs")
    output_dir: Path = Path("data/outputs")

    # ── GP metamodel ────────────────────────────────────────────────────────
    # Solver: True = nearest-neighbor GP (NNGP, predicts from all training fixes);
    # False = exact full GP over a response-stratified support set.
    vecchia: bool = True
    # Kriging trend: True = wind-pressure physical mean; False = constant mean.
    physical_mean: bool = True
    # Support-set / calibration budget (see the sibling AHD GP metamodel notes).
    max_support: int = 8000
    n_neighbors: int = 30
    n_cal: int = 4000
    n_lhs: int = 250
    seed: int = 0

    # ── Model cache ─────────────────────────────────────────────────────────
    # Trained models are cached under model_dir keyed by a signature of the
    # settings and training data. retrain=True refits regardless and overwrites.
    model_dir: Optional[Union[str, Path]] = Path("data/models")
    retrain: bool = False

    @field_validator("mode", mode="before")
    @classmethod
    def _norm_mode(cls, v):
        v = str(v).strip().lower()
        if v not in MODES:
            raise ValueError(f"mode must be one of {MODES}; got {v!r}.")
        return v

    @field_validator("basin", mode="before")
    @classmethod
    def _norm_basin(cls, v):
        v = str(v).strip().lower()
        if v not in BASINS:
            raise ValueError(f"basin must be one of {BASINS}; got {v!r}.")
        return v

    @field_validator("input_dir", "output_dir", mode="before")
    @classmethod
    def _as_path(cls, v):
        return Path(v)
