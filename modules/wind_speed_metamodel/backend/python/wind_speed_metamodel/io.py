"""io - input resolution and output writing for the vmax metamodel.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Three responsibilities:

  * Resolve and parse the PRE-AUGMENTED HURDAT record used for training. The
    training table is the raw NHC HURDAT2 best track parsed into tidy fixes with
    the two derived motion columns (trans_kmh, heading_deg), BEFORE any EBTRK or
    GP augmentation. This is exactly ``parser.HURDAT2(...).to_dataframe()``.
  * Read the deployment CSV: a table carrying the five input columns
    [lat, lon, pmin_hpa, trans_kmh, heading_deg].
  * Write the prediction output (the input rows plus a ``vmax_kmh`` column) and
    the per-run metrics JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

from wind_speed_metamodel.features import INPUT_COLUMNS
from wind_speed_metamodel.parser import HURDAT2

# Atlantic HURDAT2 files match hurdat2-<start>-... ; the Pacific file carries the
# "nepac" infix, which this glob deliberately excludes.
_ATLANTIC_GLOB = "hurdat2-1*.txt"
# Fallback locations for the raw HURDAT2 file, relative to this module root.
_AHD_INPUTS = "../augmented_hurricane_database/data/inputs"


def resolve_hurdat_file(explicit: Optional[Union[str, Path]], input_dir: Path,
                        module_root: Path, basin: str = "atlantic") -> Path:
    """Resolve the raw HURDAT2 text file for training.

    Order: an explicit path (absolute, or relative to ``input_dir``); else the
    newest matching file under ``input_dir``; else the newest under the sibling
    augmented_hurricane_database module's data/inputs. Raises if none is found.
    """
    if explicit is not None:
        p = Path(explicit)
        if not p.is_absolute():
            p = input_dir / p
        if not p.exists():
            raise FileNotFoundError(f"HURDAT2 file not found: {p}")
        return p

    pattern = "hurdat2-nepac-*.txt" if basin == "pacific" else _ATLANTIC_GLOB
    candidates: List[Path] = []
    for folder in (input_dir, (module_root / _AHD_INPUTS).resolve()):
        if folder.is_dir():
            for f in folder.glob(pattern):
                if basin != "pacific" and "nepac" in f.name:
                    continue
                candidates.append(f)
    if not candidates:
        raise FileNotFoundError(
            f"No HURDAT2 file for basin '{basin}' found under {input_dir} or the "
            f"augmented_hurricane_database inputs. Place a hurdat2-*.txt there, or "
            f"set the explicit file option.")
    # Newest by filename (the NHC name carries the record span and date stamp).
    return sorted(candidates, key=lambda f: f.name)[-1]


def load_training_frame(hurdat_file: Path, basin: str = "atlantic") -> pd.DataFrame:
    """Parse the raw HURDAT2 file into the pre-augmented tidy fix table."""
    return HURDAT2(hurdat_file, basin=basin).to_dataframe()


def read_deploy_csv(path: Union[str, Path]) -> pd.DataFrame:
    """Read the deployment CSV and validate that the five input columns exist."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Deployment input CSV not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Deployment CSV {path.name} is missing required column(s): {missing}. "
            f"Expected columns: {INPUT_COLUMNS}.")
    return df


def write_predictions(df: pd.DataFrame, path: Path) -> Path:
    """Write the prediction table (inputs + vmax_kmh) as UTF-8 CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def write_metrics(metrics: dict, path: Path) -> Path:
    """Write the per-run metrics record (LOOCV scores and settings) as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    return path
