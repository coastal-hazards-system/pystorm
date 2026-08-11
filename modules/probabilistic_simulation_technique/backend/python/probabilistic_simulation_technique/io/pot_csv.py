"""pot_csv - load POT input and write PST result CSVs.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Output layout (one set of files per run, ``base_filename`` prefix; lower case)::

  <base>_pst.csv             full bootstrap ensemble (n_sims rows, plot-grid cols)
  <base>_pst_hc_be_tbl.csv   table-grid Best Estimate
  <base>_pst_hc_cb_tbl.csv   table-grid CB10 / CB90
  <base>_pst_hc_be_plt.csv   plot-grid Best Estimate (merged GPD + empirical)
  <base>_pst_hc_cb_plt.csv   plot-grid CB10 / CB90
"""

from pathlib import Path
from typing  import Optional

import numpy as np
import pandas as pd


def read_pot_csv(path: Path, column: str = "value") -> np.ndarray:
    """Load a POT CSV and return the named column as a float64 numpy array.

    Rows whose value is NaN are dropped.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"POT CSV not found: {path}")
    df = pd.read_csv(path)
    if column not in df.columns:
        raise KeyError(
            f"column '{column}' not in {path.name}; available: {list(df.columns)}"
        )
    return df[column].dropna().to_numpy(dtype=np.float64)


_HOURS_PER_YEAR = 24.0 * 365.25


def effective_record_length_years(
    path:     Path,
    column:   Optional[str] = None,
    dt_hours: float = 1.0,
) -> Optional[float]:
    """Effective record length of a continuous series, in years.

    The effective record length is the time step times the number of VALID
    (non-NaN) samples, converted to years:

        years = n_valid * dt_hours / (24 * 365.25)

    Gaps are excluded deliberately: a gauge that recorded nothing for a decade
    did not observe exceedances then, so those hours are not exposure and must
    not inflate the rate. This is the quantity the POT sample was drawn over,
    and therefore the correct denominator for the population rate lambda_u.

    ``column`` names the value column; when omitted the second column is used
    (the series files are written as datetime + value). Returns None when the
    file cannot be read or holds no valid samples, so a missing series is never
    fatal to a run.
    """
    path = Path(path)
    if not path.is_file():
        return None
    try:
        # The water-level chain writes Parquet (typed, embedded metadata);
        # CSV remains accepted for legacy series.
        if path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        if df.shape[1] == 0:
            return None
        if column is not None:
            lookup = {str(c).strip().lower(): c for c in df.columns}
            key = str(column).strip().lower()
            series = df[lookup[key]] if key in lookup else df.iloc[:, -1]
        else:
            series = df.iloc[:, -1] if df.shape[1] > 1 else df.iloc[:, 0]
        n_valid = int(pd.to_numeric(series, errors="coerce").notna().sum())
    except Exception:                                          # noqa: BLE001
        return None
    if n_valid <= 0:
        return None
    return n_valid * float(dt_hours) / _HOURS_PER_YEAR


def write_pst_outputs(
    output_dir:    Path,
    base_filename: str,
    ensemble:      np.ndarray,
    aer_plot:      np.ndarray,
    aer_table:     np.ndarray,
    hc_table_be:   np.ndarray,
    hc_table_cb10: np.ndarray,
    hc_table_cb90: np.ndarray,
    hc_plot_aer:   np.ndarray,
    hc_plot_be:    np.ndarray,
    hc_plot_cb10:  np.ndarray,
    hc_plot_cb90:  np.ndarray,
    hc_plot_boot_mean:     np.ndarray = None,
    hc_plot_boot_median:   np.ndarray = None,
) -> None:
    """Write the full PST output bundle under ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        ensemble,
        columns=[f"{x:.6f}" for x in aer_plot],
    ).to_csv(output_dir / f"{base_filename}_pst.csv", index=False)

    pd.DataFrame({"AER": aer_table, "BE": hc_table_be}).to_csv(
        output_dir / f"{base_filename}_pst_hc_be_tbl.csv", index=False)
    pd.DataFrame({"AER": aer_table, "CB10": hc_table_cb10, "CB90": hc_table_cb90}).to_csv(
        output_dir / f"{base_filename}_pst_hc_cb_tbl.csv", index=False)

    be_plot = {"AER": hc_plot_aer, "BE": hc_plot_be}
    # Ensemble summaries travel beside the published estimate so their
    # separation from it (estimator bias, and seed noise for the mean) is
    # auditable without re-running.
    if hc_plot_boot_mean is not None:
        be_plot["BOOT_MEAN"] = hc_plot_boot_mean
    if hc_plot_boot_median is not None:
        be_plot["BOOT_MEDIAN"] = hc_plot_boot_median
    pd.DataFrame(be_plot).to_csv(
        output_dir / f"{base_filename}_pst_hc_be_plt.csv", index=False)
    pd.DataFrame({"AER": hc_plot_aer, "CB10": hc_plot_cb10, "CB90": hc_plot_cb90}).to_csv(
        output_dir / f"{base_filename}_pst_hc_cb_plt.csv", index=False)
