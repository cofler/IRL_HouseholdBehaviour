"""
summarize_ac_ownership.py

Read ac_ownership_<year>.csv for 2021, 2022, and 2023 and print a side-by-side summary.

Usage (run from repo root):
    python summarize_ac_ownership.py
    python summarize_ac_ownership.py --data-dir data/
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd


def load(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        sys.exit(f"File not found: {path}\nRun scripts/compute_ac_ownership.py first.")
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df["has_ac"] = df["has_ac"].astype(str).str.lower()
    return df


def summarize(df: pd.DataFrame, year: int) -> dict:
    n_total = len(df)
    ac_mask = df["has_ac"] == "true"
    n_ac = ac_mask.sum()
    n_no_ac = (~ac_mask).sum()

    spt  = df.loc[ac_mask, "ac_spt"].dropna()
    sr   = df.loc[ac_mask, "ac_slope_right"].dropna()
    sl   = df.loc[ac_mask, "ac_slope_left"].dropna()
    n_valid_spt = len(spt)

    return {
        "year":          year,
        "n_total":       n_total,
        "n_ac":          n_ac,
        "n_no_ac":       n_no_ac,
        "ac_pct":        n_ac / n_total * 100,
        "n_valid_spt":   n_valid_spt,
        "spt_mean":      spt.mean(),
        "spt_median":    spt.median(),
        "spt_std":       spt.std(),
        "spt_p10":       spt.quantile(0.10),
        "spt_p90":       spt.quantile(0.90),
        "slope_r_mean":  sr.mean(),
        "slope_r_median":sr.median(),
        "slope_l_mean":  sl.mean(),
        "slope_l_median":sl.median(),
    }


def print_summary(summaries: dict) -> None:
    years = sorted(summaries.keys())
    ss = [summaries[y] for y in years]
    header = "  vs  ".join(str(y) for y in years)
    col_w = 12
    sep_w = 28 + 2 + (col_w + 2) * len(years)
    sep = "=" * sep_w
    thin = "-" * sep_w

    def row(label, vals, fmt):
        cells = "  ".join(f"{v:{fmt}}" for v in vals)
        return f"  {label:<28}  {cells}"

    year_header = "  ".join(f"{y:>{col_w}}" for y in years)
    lines = [
        "",
        sep,
        f"  AC Ownership Summary  —  {header}",
        sep,
        f"  {'Metric':<28}  {year_header}",
        thin,
        row("Total pods",       [s["n_total"]  for s in ss], f">{col_w},"),
        row("Pods with AC",     [s["n_ac"]     for s in ss], f">{col_w},"),
        row("Pods without AC",  [s["n_no_ac"]  for s in ss], f">{col_w},"),
        row("AC ownership (%)", [f"{s['ac_pct']:>{col_w-1}.1f}%" for s in ss], f">{col_w}"),
        thin,
    ]

    # Year-over-year changes
    for i in range(1, len(years)):
        diff_pct = ss[i]["ac_pct"] - ss[i-1]["ac_pct"]
        diff_n   = ss[i]["n_ac"]   - ss[i-1]["n_ac"]
        lines.append(
            f"  {f'Change {years[i-1]}→{years[i]}':<28}  "
            + "  ".join(" " * col_w for _ in range(i - 1))
            + (f"  " if i > 1 else "")
            + f"{diff_pct:>+{col_w-2}.1f}%  ({diff_n:>+,} pods)"
        )

    lines += [
        thin,
        f"  Stationary point temperature (UTCI, °C)  [AC pods with valid SPT]",
        row("  Pods with valid SPT", [s["n_valid_spt"]  for s in ss], f">{col_w},"),
        row("  Mean SPT",  [f"{s['spt_mean']:>{col_w-1}.2f}°"   for s in ss], f">{col_w}"),
        row("  Median SPT",[f"{s['spt_median']:>{col_w-1}.2f}°" for s in ss], f">{col_w}"),
        row("  Std SPT",   [f"{s['spt_std']:>{col_w-1}.2f}°"    for s in ss], f">{col_w}"),
        row("  P10 SPT",   [f"{s['spt_p10']:>{col_w-1}.2f}°"    for s in ss], f">{col_w}"),
        row("  P90 SPT",   [f"{s['spt_p90']:>{col_w-1}.2f}°"    for s in ss], f">{col_w}"),
        thin,
        f"  Slopes  [AC pods with valid fit]",
        row("  Mean slope (right/cooling)", [f"{s['slope_r_mean']:>{col_w}.4f}"   for s in ss], f">{col_w}"),
        row("  Median slope (right)",       [f"{s['slope_r_median']:>{col_w}.4f}" for s in ss], f">{col_w}"),
        row("  Mean slope (left)",          [f"{s['slope_l_mean']:>{col_w}.4f}"   for s in ss], f">{col_w}"),
        row("  Median slope (left)",        [f"{s['slope_l_median']:>{col_w}.4f}" for s in ss], f">{col_w}"),
        sep,
        "",
    ]
    print("\n".join(lines))

    # SPT distribution bins
    print("  SPT distribution (°C UTCI, AC pods only):")
    bins = list(range(10, 34, 2))
    for year in years:
        df_year = _loaded[year]
        spt_vals = df_year.loc[df_year["has_ac"] == "true", "ac_spt"].dropna()
        counts, edges = np.histogram(spt_vals, bins=bins)
        total = counts.sum()
        print(f"\n  {year}  (n={total:,})")
        print(f"  {'Range':>10}  {'Count':>7}  {'%':>6}  bar")
        for i, cnt in enumerate(counts):
            bar = "█" * int(cnt / max(counts) * 30) if total > 0 else ""
            pct = cnt / total * 100 if total > 0 else 0
            print(f"  {edges[i]:>5.0f}–{edges[i+1]:<4.0f}  {cnt:>7,}  {pct:>5.1f}%  {bar}")
    print()


_loaded: dict[int, pd.DataFrame] = {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/")
    args = parser.parse_args()

    summaries = {}
    for year in (2021, 2022, 2023):
        path = os.path.join(args.data_dir, f"ac_ownership_{year}.csv")
        df = load(path)
        _loaded[year] = df
        summaries[year] = summarize(df, year)
        print(f"Loaded {year}: {len(df):,} pods")

    print_summary(summaries)


if __name__ == "__main__":
    main()
