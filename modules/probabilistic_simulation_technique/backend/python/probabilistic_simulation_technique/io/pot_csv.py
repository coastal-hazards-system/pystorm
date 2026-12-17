"""pot_csv - read POT files and write PST results.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Output layout (one set of files per run, ``base_filename`` prefix; lower case)::

  <base>_pst.parquet           bootstrap ensemble realizations
  <base>_pst_hc_be_tbl.parquet table-grid Best Estimate
  <base>_pst_hc_cl_tbl.parquet table-grid CL10 / CL90 / CL16 / CL84: the
                               reported confidence interval (CI)
  <base>_pst_hc_cl_fixedmu_tbl.parquet
                               table-grid CL10 / CL90 / CL16 / CL84 of the
                               fixed-threshold band for downstream weighting
  <base>_pst_hc_be_plt.parquet plot-grid Best Estimate (merged GPD + empirical)
  <base>_pst_hc_cl_plt.parquet plot-grid CL10 / CL90 / CL16 / CL84
  <base>_pst_full.parquet      bootstrap scope "full" only: one row per
                               replicate (status, mu, n_exc, xi, sigma and
                               its level at each table node)

Under bootstrap scope "full" the CL tables also carry ``CL<p>_RAW`` (the
across-replicate percentile as computed) and ``CL<p>_AT_BE`` (True where that
percentile crossed the best estimate and the published limit was set to it).

Parquet files carry record length, peak count, GPD location, and event
rate in their metadata. Set write_csv to export additional CSV copies.
"""

from pathlib import Path
from typing  import Optional

import numpy as np
import pandas as pd


def _read_table(path: Path) -> pd.DataFrame:
    """Read a series in EITHER exchange format.

    Parquet is what the modules write and exchange, because it carries units,
    datum and source description in the file. CSV is accepted so a series prepared
    outside the pipeline can be used without conversion.
    """
    return (pd.read_parquet(path) if Path(path).suffix.lower() == ".parquet"
            else pd.read_csv(path))


def read_pot_csv(path: Path, column: str = "value") -> np.ndarray:
    """Load a POT CSV or Parquet file and return the named column as a float64 numpy array.

    Rows whose value is NaN are dropped.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"POT peak file not found: {path}")
    df = _read_table(path)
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
            df = _read_table(path)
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


def read_pot_years(path: Path, column: str = "value",
                   time_column: str = "datetime") -> np.ndarray:
    """Calendar year of each POT peak, aligned with ``read_pot_csv``.

    The rows ``read_pot_csv`` keeps (value not NaN), in file order. Used by
    the whole-year resampling design only. A file without the time column
    is an error: the year of a peak is never inferred.
    """
    path = Path(path)
    df = _read_table(path)
    if time_column not in df.columns:
        raise KeyError(
            f"column '{time_column}' not in {path.name}; the whole-year "
            f"design needs the date of every peak (available: "
            f"{list(df.columns)})")
    keep = df[column].notna()
    t = pd.to_datetime(df.loc[keep, time_column])
    if t.isna().any():
        raise ValueError(f"{path.name}: a peak has no date")
    return t.dt.year.to_numpy(dtype=np.int64)


def annual_coverage_years(path: Path, column: Optional[str] = None,
                          dt_hours: float = 1.0) -> dict:
    """Effective exposure of each calendar year of a continuous series.

    The per-year form of ``effective_record_length_years``: valid (non-NaN)
    samples in the year times ``dt_hours``, in years. Every calendar year
    from the series' first to its last appears; a year with no valid sample
    has exposure 0 (a gap year). The total equals the effective record
    length. The time column is the first datetime-typed column. Raises when
    the file cannot supply it, since the whole-year design must not guess.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"continuous series not found: {path}")
    df = _read_table(path)
    tcols = [c for c in df.columns
             if np.issubdtype(df[c].dtype, np.datetime64)]
    if not tcols:
        for c in df.columns:
            if any(k in str(c).lower() for k in ("date", "time")):
                tcols = [c]
                break
    if not tcols:
        raise ValueError(f"{path.name}: no date column for per-year exposure")
    t = pd.to_datetime(df[tcols[0]])
    if column is not None:
        lookup = {str(c).strip().lower(): c for c in df.columns}
        key = str(column).strip().lower()
        series = df[lookup[key]] if key in lookup else df.iloc[:, -1]
    else:
        series = df.iloc[:, -1] if df.shape[1] > 1 else df.iloc[:, 0]
    valid = pd.to_numeric(series, errors="coerce").notna().to_numpy()
    yr = t.dt.year.to_numpy(dtype=np.int64)
    span = np.arange(yr.min(), yr.max() + 1)
    counts = np.bincount(yr[valid] - span[0], minlength=span.size)
    return {int(y): float(k) * float(dt_hours) / _HOURS_PER_YEAR
            for y, k in zip(span, counts)}


def write_pst_outputs(
    output_dir:    Path,
    base_filename: str,
    ensemble:      np.ndarray,
    aer_plot:      np.ndarray,
    aer_table:     np.ndarray,
    hc_table_be:   np.ndarray,
    hc_table_cl10: np.ndarray,
    hc_table_cl90: np.ndarray,
    hc_plot_aer:   np.ndarray,
    hc_plot_be:    np.ndarray,
    hc_plot_cl10:  np.ndarray,
    hc_plot_cl90:  np.ndarray,
    hc_table_cl16: np.ndarray = None,
    hc_table_cl84: np.ndarray = None,
    hc_plot_cl16:  np.ndarray = None,
    hc_plot_cl84:  np.ndarray = None,
    hc_plot_boot_mean:     np.ndarray = None,
    hc_plot_boot_median:   np.ndarray = None,
    meta:          dict = None,
    write_csv:     bool = False,
    cl_table_extra: Optional[dict] = None,
    cl_plot_extra:  Optional[dict] = None,
    full_replicates: Optional[pd.DataFrame] = None,
    fixedmu_table:  Optional[dict] = None,
    fixedmu_meta:   Optional[dict] = None,
    hc_table_boot_mean: Optional[np.ndarray] = None,
    hc_table_boot_median: Optional[np.ndarray] = None,
) -> None:
    """Write the full PST output bundle under ``output_dir``.

    Parquet with ``meta`` embedded in every table's footer, so record length,
    peak count and the GPD location travel with the curves they condition.
    ``write_csv`` puts a CSV copy of each table beside it, for readers outside
    the pipeline; it is off by default and nothing in the suite reads it.
    ``cl_table_extra`` / ``cl_plot_extra`` add columns to the CL tables and
    ``full_replicates`` writes ``<base>_pst_full.parquet``; all three are
    given only under bootstrap scope "full", so a "tail" run writes exactly
    the tables it always did.

    ``fixedmu_table`` ({"CL10", "CL90", "CL16", "CL84"} on ``aer_table``)
    writes ``<base>_pst_hc_cl_fixedmu_tbl.parquet``, the fixed-threshold
    band, with exactly the columns of the "tail" CL table and
    ``fixedmu_meta`` in its footer.
    """
    from pystorm_common import write_table_parquet as write_parquet

    def write_table_parquet(df, path, m=None):
        """Every table goes out through here, so one flag covers them all."""
        result = write_parquet(df, path, m)
        if write_csv:
            df.to_csv(path.with_suffix(".csv"), index=False)
        return result

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    write_table_parquet(
        pd.DataFrame(ensemble, columns=[f"{x:.6f}" for x in aer_plot]),
        output_dir / f"{base_filename}_pst.parquet", meta)

    be_table = {"AER": aer_table, "BE": hc_table_be}
    if hc_table_boot_mean is not None:
        be_table["BOOT_MEAN"] = hc_table_boot_mean
    if hc_table_boot_median is not None:
        be_table["BOOT_MEDIAN"] = hc_table_boot_median
    write_table_parquet(
        pd.DataFrame(be_table),
        output_dir / f"{base_filename}_pst_hc_be_tbl.parquet", meta)
    # CL, confidence LIMIT, is the term this work uses. The 16th and 84th
    # bracket one standard deviation for a Gaussian, so a consumer can take
    # half their separation rather than scaling the 10-to-90 width and
    # assuming normality to justify the divisor.
    cl_tbl = {"AER": aer_table, "CL10": hc_table_cl10, "CL90": hc_table_cl90}
    if hc_table_cl16 is not None:
        cl_tbl["CL16"] = hc_table_cl16
        cl_tbl["CL84"] = hc_table_cl84
    if cl_table_extra:
        cl_tbl.update(cl_table_extra)
    write_table_parquet(
        pd.DataFrame(cl_tbl),
        output_dir / f"{base_filename}_pst_hc_cl_tbl.parquet", meta)
    if fixedmu_table is not None:
        write_table_parquet(
            pd.DataFrame({"AER":  aer_table,
                          "CL10": fixedmu_table["CL10"],
                          "CL90": fixedmu_table["CL90"],
                          "CL16": fixedmu_table["CL16"],
                          "CL84": fixedmu_table["CL84"]}),
            output_dir / f"{base_filename}_pst_hc_cl_fixedmu_tbl.parquet",
            fixedmu_meta if fixedmu_meta is not None else meta)

    be_plot = {"AER": hc_plot_aer, "BE": hc_plot_be}
    # Ensemble summaries travel beside the published estimate so their
    # separation from it (estimator bias, and seed noise for the mean) is
    # auditable without re-running.
    if hc_plot_boot_mean is not None:
        be_plot["BOOT_MEAN"] = hc_plot_boot_mean
    if hc_plot_boot_median is not None:
        be_plot["BOOT_MEDIAN"] = hc_plot_boot_median
    write_table_parquet(
        pd.DataFrame(be_plot),
        output_dir / f"{base_filename}_pst_hc_be_plt.parquet", meta)
    cl_plt = {"AER": hc_plot_aer, "CL10": hc_plot_cl10,
              "CL90": hc_plot_cl90}
    if hc_plot_cl16 is not None:
        cl_plt["CL16"] = hc_plot_cl16
        cl_plt["CL84"] = hc_plot_cl84
    if cl_plot_extra:
        cl_plt.update(cl_plot_extra)
    write_table_parquet(
        pd.DataFrame(cl_plt),
        output_dir / f"{base_filename}_pst_hc_cl_plt.parquet", meta)

    if full_replicates is not None:
        write_table_parquet(
            full_replicates,
            output_dir / f"{base_filename}_pst_full.parquet", meta)
