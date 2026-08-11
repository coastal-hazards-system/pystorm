"""validate_noaa_trends - six-gauge b validation against NOAA's published trends.

Author : Norberto C. Nadal-Caraballo, PhD  <norberto.c.nadal-caraballo@usace.army.mil>

Headless by design - writes a validation table (CSV + Markdown) and prints it.

For each test gauge the script produces three trend estimates and compares
them (Step 10 of CO-OPS 053):

  published   NOAA's published trend b +/- 95% CI (dpapi, metric).
  wld_noaa    the WLD estimator run on NOAA's OWN monthly mean MSL series over
              the full published span - the apples-to-apples check of the
              estimator itself (same input data as the published value).
  wld_hourly  the WLD estimator run on the monthly means built from the
              PyStorm hourly download (the POT module's raw data). Its span is
              the local record, which can be much shorter than the published
              span (e.g. hourly heights start 1920 at The Battery vs monthly
              means from 1856), so differences here can reflect the span, not
              the estimator.

Consumes: water_level_detrending/data/inputs/raw/<station>/water_level_<station>.{parquet,csv}
Writes  : water_level_detrending/data/outputs/validation/noaa_trend_validation.{csv,md}

Run
---
    python scripts/validate_noaa_trends.py             # all six test gauges
    python scripts/validate_noaa_trends.py 8518750     # subset of stations
"""

import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "backend" / "python",
           _ROOT.parents[1] / "common" / "python"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from water_level_detrending import fit_seasonal_trend, monthly_means, trends_overlap
from water_level_detrending.io import (
    fetch_published_monthly_means, fetch_published_trend, read_series,
    resolve_series_path,
)

STATIONS = ["8518750", "8651370", "8735180", "8761724", "8771450", "9755371"]
RAW_DIR  = _ROOT / "data" / "inputs" / "raw"
OUT_DIR  = _ROOT / "data" / "outputs" / "validation"


def _fit_str(fit) -> str:
    """Compact 'b +/- ci' label in mm/yr."""
    return f"{fit.slope_mm:+.2f} +/- {fit.ci_halfwidth_mm:.2f}"


def validate_station(sid: str) -> dict:
    """All three estimates + overlap verdicts for one gauge."""
    print(f"\n[validate] ===== station {sid} =====")
    pub = fetch_published_trend(sid)
    print(f"[validate] published: {pub['trend_mm_per_yr']:+.2f} +/- "
          f"{pub['ci95_mm_per_yr']:.2f} mm/yr "
          f"({pub['start'].year}-{pub['end'].year}, rho_pub "
          f"{pub['autoregressive']})")

    # WLD estimator on NOAA's own monthly means (published span).
    noaa_monthly = fetch_published_monthly_means(sid)
    fit_noaa = fit_seasonal_trend(noaa_monthly)
    ok_noaa = trends_overlap(fit_noaa.slope_mm, fit_noaa.ci_halfwidth_mm,
                             pub["trend_mm_per_yr"], pub["ci95_mm_per_yr"])
    print(f"[validate] wld on NOAA monthly means: {_fit_str(fit_noaa)} mm/yr, "
          f"rho {fit_noaa.rho:.2f} -> CIs "
          f"{'overlap' if ok_noaa else 'DO NOT overlap'}")

    # WLD estimator on the PyStorm hourly download (Parquet or legacy CSV).
    src = resolve_series_path(RAW_DIR / sid / f"water_level_{sid}.parquet")
    hourly, _ = read_series(src, "Date Time", "Water Level")
    local_monthly = monthly_means(hourly)
    fit_local = fit_seasonal_trend(local_monthly)
    ok_local = trends_overlap(fit_local.slope_mm, fit_local.ci_halfwidth_mm,
                              pub["trend_mm_per_yr"], pub["ci95_mm_per_yr"])
    t = local_monthly.loc[local_monthly["complete"], "t"]
    print(f"[validate] wld on hourly record ({int(t.min())}-{int(t.max())}): "
          f"{_fit_str(fit_local)} mm/yr, rho {fit_local.rho:.2f} -> CIs "
          f"{'overlap' if ok_local else 'DO NOT overlap'} with published")

    return {
        "station":            sid,
        "name":               pub["station_name"],
        "pub_b":              pub["trend_mm_per_yr"],
        "pub_ci":             pub["ci95_mm_per_yr"],
        "pub_span":           f"{pub['start'].year}-{pub['end'].year}",
        "pub_rho":            pub["autoregressive"],
        "wld_noaa_b":         fit_noaa.slope_mm,
        "wld_noaa_ci":        fit_noaa.ci_halfwidth_mm,
        "wld_noaa_rho":       fit_noaa.rho,
        "wld_noaa_overlap":   ok_noaa,
        "wld_hourly_b":       fit_local.slope_mm,
        "wld_hourly_ci":      fit_local.ci_halfwidth_mm,
        "wld_hourly_rho":     fit_local.rho,
        "wld_hourly_span":    f"{int(t.min())}-{int(t.max())}",
        "wld_hourly_overlap": ok_local,
    }


def main(stations):
    rows = [validate_station(s) for s in stations]
    df = pd.DataFrame(rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "noaa_trend_validation.csv"
    df.to_csv(csv_path, index=False)

    md_lines = [
        "# WLD trend validation against NOAA published trends",
        "",
        "All trends in mm/yr with 95% CI half-widths. `wld_noaa` runs the WLD",
        "estimator on NOAA's own monthly mean MSL series over the published",
        "span (estimator check); `wld_hourly` runs it on the monthly means",
        "built from the PyStorm hourly download (pipeline check; span-limited).",
        "",
        "| Station | Name | Published (span) | WLD on NOAA means | Overlap | "
        "WLD on hourly (span) | Overlap |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['station']} | {r['name']} "
            f"| {r['pub_b']:+.2f} ± {r['pub_ci']:.2f} ({r['pub_span']}) "
            f"| {r['wld_noaa_b']:+.2f} ± {r['wld_noaa_ci']:.2f} "
            f"| {'yes' if r['wld_noaa_overlap'] else 'NO'} "
            f"| {r['wld_hourly_b']:+.2f} ± {r['wld_hourly_ci']:.2f} "
            f"({r['wld_hourly_span']}) "
            f"| {'yes' if r['wld_hourly_overlap'] else 'NO'} |")
    (OUT_DIR / "noaa_trend_validation.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n[validate] ===== summary =====")
    for r in rows:
        print(f"  {r['station']} {r['name'][:20]:20s} "
              f"pub {r['pub_b']:+.2f}+/-{r['pub_ci']:.2f} ({r['pub_span']})  "
              f"wld_noaa {r['wld_noaa_b']:+.2f}+/-{r['wld_noaa_ci']:.2f} "
              f"[{'ok' if r['wld_noaa_overlap'] else 'X '}]  "
              f"wld_hourly {r['wld_hourly_b']:+.2f}+/-{r['wld_hourly_ci']:.2f} "
              f"({r['wld_hourly_span']}) "
              f"[{'ok' if r['wld_hourly_overlap'] else 'X '}]")
    print(f"\n[validate] wrote {csv_path}")


if __name__ == "__main__":
    main(sys.argv[1:] or STATIONS)
