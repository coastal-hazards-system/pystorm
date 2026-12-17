"""Extract, save, and plot peaks for one time series.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>
"""

from dataclasses import dataclass
from pathlib     import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config                import POTConfig
from .io                    import read_time_series_csv, write_pot_peaks
from .postproc              import TimeSeriesPlotter, PALETTE
from pystorm_common          import read_table_meta, save_figure
from .sampling              import IterativeThresholdSearch, ThresholdSearchResult


def _median_step_hours(times) -> float | None:
    """Sampling step of a datetime column, in hours, as its median gap."""
    t = pd.to_datetime(pd.Series(times)).dropna().sort_values()
    if t.size < 2:
        return None
    step = np.median(np.diff(t.to_numpy()).astype("timedelta64[s]")
                     .astype(float)) / 3600.0
    return float(step) if step > 0 else None


@dataclass
class POTResult:
    """In-memory result bundle from one POT extraction."""
    threshold:        float
    peaks_df:         pd.DataFrame      # columns: datetime, value
    converged:        bool
    iterations:       int
    events_per_year:  float
    final_percentile: float
    used_cpp_kernel:  bool
    effective_record_length_years: float = 0.0   # valid-hours / (365.25 * 24)


class POTOrchestrator:
    """End-to-end POT runner.

    Parameters
    ----------
    config : POTConfig
        Validated job request (immutable).
    """

    def __init__(self, config: POTConfig) -> None:
        self.config = config


    def run(self) -> POTResult:
        cfg = self.config
        print(f"[POT] Loading time series: {cfg.input_csv}")
        df = read_time_series_csv(cfg.input_csv, cfg.datetime_col, cfg.value_col)
        # Drop NaN-value rows: missing observations are excluded from both the
        # search and the effective-record-length count.
        series = df.replace([np.inf, -np.inf], np.nan)
        df = series.loc[np.isfinite(series["value"])].reset_index(drop=True)
        if df["datetime"].duplicated().any():
            raise ValueError("duplicate timestamps in input series")
        n  = len(df)
        if n < 2:
            raise RuntimeError(
                f"input has only {n} valid row(s); need at least 2 for POT"
            )

        # Effective record length = valid hourly steps / hours-per-year. POT targets
        # the rate against THIS (not the calendar span), and trims to exactly
        # round(target * eff_rl) peaks so PST can recover eff_rl = n_pot / rate.
        # The step is read from the series rather than assumed hourly, and
        # the upstream stamp is preferred when the detrending stage measured
        # it, so one definition of exposure travels the whole chain.
        up = read_table_meta(cfg.input_csv) or {}
        step = up.get("dt_hours")
        dt_hours = float(step) if step is not None else _median_step_hours(series["datetime"])
        if dt_hours is None:
            raise ValueError("cannot infer sampling interval")
        if up.get("effective_record_years") is not None:
            eff_rl = float(up["effective_record_years"])
            eff_basis = f"carried from {Path(cfg.input_csv).name}"
        else:
            eff_rl = n * dt_hours / (365.25 * 24.0)
            eff_basis = "dt x valid samples, gaps excluded"
        if not (0 < eff_rl < np.inf and 0 < dt_hours < np.inf):
            raise ValueError("record length and sampling interval must be positive and finite")
        n_keep = max(1, round(cfg.target_events_per_year * eff_rl))
        print(f"[POT] effective record length = {eff_rl:.2f} yr "
              f"({n:,} valid samples); target {cfg.target_events_per_year} "
              f"ev/yr -> keep {n_keep} peaks")

        # Step 2 - convert to numpy float arrays for the kernel. Use a
        # resolution-independent epoch-seconds cast: pandas datetime64 may be
        # ns or us, so a fixed //1e9 on the raw int64 would misscale times.
        times_sec = df["datetime"].to_numpy("datetime64[s]").astype(np.int64).astype(np.float64)
        values    = df["value"].to_numpy(dtype=np.float64)

        # Step 3 - threshold search (one-sided, rate measured against eff_rl).
        searcher = IterativeThresholdSearch(
            interevent_sec         = cfg.interevent_hours * 3600.0,
            method                 = cfg.method,
            target_events_per_year = cfg.target_events_per_year,
            tolerance              = cfg.tolerance,
            start_percentile       = cfg.start_percentile,
            step_size              = cfg.step_size,
            max_iter               = cfg.max_iter,
            record_length_years    = eff_rl,
        )
        used_cpp = searcher.use_cpp
        print(f"[POT] Threshold-search backend: "
              f"{'C++ (_pot)' if used_cpp else 'pure Python'}")

        r: ThresholdSearchResult = searcher.run(values, times_sec)

        if not r.converged:
            print(
                f"[POT] WARNING: search did not land in [{cfg.target_events_per_year}, "
                f"{cfg.target_events_per_year + cfg.tolerance}] ev/yr; selected "
                f"state is {r.events_per_year:.4f} ev/yr at percentile "
                f"{r.final_percentile:.4f}"
            )
        else:
            print(
                f"[POT] Threshold {r.threshold:.4f} {cfg.units} at percentile "
                f"{r.final_percentile:.4f}: {r.events_per_year:.4f} ev/yr "
                f"(>= target {cfg.target_events_per_year}, within +{cfg.tolerance})"
            )

        # Step 4 - rank-trim the (one-sided) peaks to exactly n_keep largest, so
        # the written count is deterministic: n_pot = round(target * eff_rl).
        peak_idx = np.asarray(r.peak_indices, dtype=np.int64)
        if n_keep >= 1 and peak_idx.size > n_keep:
            top = np.argsort(-values[peak_idx], kind="stable")[:n_keep]
            peak_idx = np.sort(peak_idx[top])     # restore chronological order
        print(f"[POT] Retained {peak_idx.size} peaks "
              f"(effective rate = {peak_idx.size / eff_rl:.4f} ev/yr)")

        # Materialize peaks DataFrame in time order.
        peaks_df = df.iloc[peak_idx].reset_index(drop=True).copy()

        # Step 5 - save + plot.
        base_filename = cfg.base_filename or Path(cfg.input_csv).stem
        out_csv = write_pot_peaks(
            cfg.output_dir, base_filename, peaks_df,
            # Preserve CSV output for legacy, unnamed CSV jobs.
            write_csv=cfg.write_csv or (
                "write_csv" not in cfg.model_fields_set and not cfg.base_filename
                and cfg.input_csv.suffix.lower() == ".csv"
            ),
            meta={
                "extraction_settings": cfg.extraction_settings(),
                "unit_label": cfg.units,
                "datum_label": cfg.vdatum,
                "threshold": r.threshold if np.isfinite(r.threshold) else None,
                "converged": bool(r.converged),
                "module": "peaks_over_threshold",
                "effective_record_years": eff_rl,
                "effective_record_basis": eff_basis,
                "n_valid_samples":        int(n),
                "dt_hours":               float(dt_hours),
                "n_peaks":                int(len(peaks_df)),
                "target_events_per_year": float(cfg.target_events_per_year),
                "source_series":          Path(cfg.input_csv).name,
            })
        print(f"[POT] Peaks written to: {out_csv}")

        self._render_plot(
            df            = series,
            peaks_df      = peaks_df,
            threshold     = r.threshold,
            base_filename = base_filename,
            value_col_label = cfg.value_col,
            units           = cfg.units,
            vdatum          = cfg.vdatum,
            plots_dir       = cfg.plots_dir,
        )

        return POTResult(
            threshold        = r.threshold,
            peaks_df         = peaks_df,
            converged        = r.converged,
            iterations       = r.iterations,
            events_per_year  = r.events_per_year,
            final_percentile = r.final_percentile,
            used_cpp_kernel  = used_cpp,
            effective_record_length_years = eff_rl,
        )


    @staticmethod
    def _render_plot(
        df:              pd.DataFrame,
        peaks_df:        pd.DataFrame,
        threshold:       float,
        base_filename:   str,
        value_col_label: str,
        units:           str,
        vdatum:          str,
        plots_dir:       Path,
    ) -> None:
        plots_dir = Path(plots_dir)
        plots_dir.mkdir(parents=True, exist_ok=True)
        out_path = plots_dir / f"{base_filename}_pot.png"

        full_units = units + (f", {vdatum}" if vdatum else "")

        fig, ax = plt.subplots(figsize=(10, 5))
        plotter = TimeSeriesPlotter(
            ax, datetime_col="datetime", value_col="value",
            ylabel=value_col_label, units=full_units,
            title=f"{value_col_label} — Peaks Over Threshold (PyStorm-POT)",
        )
        plotter.plot(df, label=value_col_label, color=PALETTE["series"])

        ax.plot(peaks_df["datetime"], peaks_df["value"], "o",
                color=PALETTE["peaks"], markersize=4, markeredgecolor="white",
                markeredgewidth=0.4, zorder=5, label="Peaks")
        ax.axhline(threshold, color=PALETTE["threshold"], linestyle="--", linewidth=1.4,
                   label=f"Threshold = {threshold:.2f} {units}")
        plotter.finalize()

        save_figure(fig, out_path, close=True)
        print(f"[POT] Plot saved: {out_path}")
