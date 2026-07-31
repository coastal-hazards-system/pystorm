# wind_speed_metamodel (WSM)

A Gaussian-process metamodel that predicts the **maximum sustained wind**
(`vmax_kmh`, km/h) of a tropical cyclone from five track predictors:

| input         | units | meaning                                  |
|---------------|-------|------------------------------------------|
| `lat`         | deg   | center latitude (N positive)             |
| `lon`         | deg   | center longitude (W negative)            |
| `pmin_hpa`    | hPa   | minimum central pressure                 |
| `trans_kmh`   | km/h  | translation (forward) speed              |
| `heading_deg` | deg   | heading (forward azimuth), in (-180, 180]|

The surrogate is the same universal-kriging GP used by the sibling
`augmented_hurricane_database` (AHD) module for pressure and Rmax imputation,
here specialized for the wind response.

## Method

1. **Training record (pre-augmented HURDAT).** The model trains on the raw NHC
   HURDAT2 best track parsed into tidy 6-hourly fixes with the two derived motion
   columns (`trans_kmh`, `heading_deg`), units converted (knots to km/h). No EBTRK
   backfill and no GP imputation are applied, so the model learns only from
   OBSERVED winds, pressures, and motion. Fixes missing any predictor or `vmax` are
   dropped (Atlantic: about 55k fixes total, about 55.3k usable).
2. **Features.** Heading wraps at +/-180 deg, so it enters the GP as `[sin, cos]`
   rather than a raw angle. Model features are
   `[lat, lon, pmin_hpa, trans_kmh, sin Hd, cos Hd]`.
3. **Surrogate.** Universal kriging: an anisotropic power-exponential kernel with a
   nugget, hyperparameters by maximum likelihood, and a wind-pressure physical-mean
   trend (`vmax` rises as `pmin` falls). Default solver is the nearest-neighbor GP
   (NNGP), which conditions each prediction on its nearest training fixes.
4. **Skill.** Reported as the deployed predictor's own leave-one-out R2 / RMSE
   (`data/outputs/wsm_vmax_<basin>_metrics.json`).
5. **Deployment.** Read a CSV of the five inputs, predict `vmax_kmh` (clamped to a
   physical range, rounded to whole km/h), write the augmented CSV.

## Install

```
pip install -r requirements.txt          # numpy, pandas, scipy, pyproj, pydantic
# optional C++ correlation kernel (falls back to NumPy if absent):
pip install -e .[speed]
```

## Usage

Edit the `USER OPTIONS` block in `run_wind_speed_metamodel.py`, then:

```
python run_wind_speed_metamodel.py
```

or from the repository root:

```
python modules/wind_speed_metamodel/run_wind_speed_metamodel.py
```

CLI overrides (no file edits needed):

```
python run_wind_speed_metamodel.py --mode train
python run_wind_speed_metamodel.py --input-csv my_inputs.csv
python run_wind_speed_metamodel.py --retrain
```

**Modes:** `train` (fit/refresh the model only), `predict` (load the cached model
and score the input CSV), `both` (default: ensure a model, then score).

### Deployment input / output

The input CSV must carry the five input columns (extra columns are preserved):

```
lat,lon,pmin_hpa,trans_kmh,heading_deg
28.0,-94.8,976,10,-90
25.4,-89.2,950,15,-60
```

The output CSV (`data/outputs/wsm_predictions_<basin>.csv`) echoes the input rows
with an added `vmax_kmh` column. A ready-to-run sample ships at
`data/inputs/sample_inputs.csv`.

## Training data

The raw HURDAT2 file is resolved automatically: the newest `hurdat2-*.txt` under
`data/inputs/`, then the sibling `augmented_hurricane_database/data/inputs/`. Pin
an explicit file with `HURDAT_FILE` / `--hurdat-file`. Trained models are cached
under `data/models/` and reused unless `RETRAIN` is set.

## Layout

```
run_wind_speed_metamodel.py                 launcher (USER OPTIONS)
backend/python/api_wind_speed_metamodel.py  orchestrator entry: run(config) -> WSMResult
backend/python/wind_speed_metamodel/
    config.py         WSMConfig (pydantic)
    orchestrator.py   WSMOrchestrator + WSMResult
    features.py       vmax feature engineering
    metamodel.py      train_vmax / predict_vmax (+ model cache)
    io.py             HURDAT parse, deploy-CSV read, output write
    gp.py             universal-kriging GP engine (shared with AHD)
    parser.py         HURDAT2 best-track parser (shared with AHD)
backend/engines/cpp/  optional _gpm correlation kernel (build.py)
tests/                smoke tests
```
