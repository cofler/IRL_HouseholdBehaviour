"""
compute_ac_ownership.py

Load raw monthly smart meter files for May-September 2021, merge UTCI, run
detect_ac_ownership(), and save the result to data/ac_ownership_2021.csv.
This file is then consumed by all smartmeter_clustering* scripts.

Usage (run from repo root):
    python scripts/compute_ac_ownership.py
    python scripts/compute_ac_ownership.py --year 2021 --months 5 6 7 8 9
    python scripts/compute_ac_ownership.py --data-dir data/ --utci-dir data/UTCI/
"""

import argparse
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__)))
from clustering_utils import detect_ac_ownership

UTCI_DIR_DEFAULT = os.environ.get("IRL_SM_UTCI_DIR", "data/UTCI/")

parser = argparse.ArgumentParser(description="Compute AC ownership from raw monthly SM files")
parser.add_argument("--year",     type=int, default=2021)
parser.add_argument("--months",   type=int, nargs="+", default=None,
                    help="Months to process (default: 5-9 for pre-2023, 5-7 for 2023+ since data stops at July 2023)")
parser.add_argument("--data-dir", default="data/")
parser.add_argument("--utci-dir", default=UTCI_DIR_DEFAULT)
parser.add_argument("--out",      default=None,
                    help="Output CSV (default: <data-dir>/ac_ownership_<year>.csv)")
args = parser.parse_args()

if args.months is None:
    args.months = [5, 6, 7] if args.year >= 2023 else [5, 6, 7, 8, 9]

out_path = args.out or os.path.join(args.data_dir, f"ac_ownership_{args.year}.csv")

# ---------------------------------------------------------------------------
# 1. Load monthly raw files
# ---------------------------------------------------------------------------

dfs = []
for month in args.months:
    period = f"{args.year}{month:02d}_{args.year}{month:02d}"
    fpath = f"resampled_data_full_{period}.snappy.csv"
    if not os.path.exists(fpath):
        sys.exit(f"ERROR: file not found: {fpath}")
    print(f"Loading {fpath} ...")
    df = pd.read_csv(fpath, index_col=[0, 1], header=[0], skipinitialspace=True)
    df = df.reset_index()
    if "value" in df.columns and "val" not in df.columns:
        df = df.rename(columns={"value": "val"})
    dfs.append(df[["pod", "time", "val", "x", "y"]])

t = pd.concat(dfs, ignore_index=True)
t["time"] = pd.to_datetime(t["time"])
t["pod"]  = t["pod"].astype(str)
t = t.dropna(subset=["val"])
print(f"Loaded {len(t):,} rows, {t['pod'].nunique():,} pods")

# ---------------------------------------------------------------------------
# 2. Build pod lat/lon (rounded to 0.1° as in SM_preproc)
# ---------------------------------------------------------------------------

pod_latlon = (t[["pod", "x", "y"]].drop_duplicates("pod")
                .rename(columns={"x": "lon", "y": "lat"}))
pod_latlon["a_lat"] = (pod_latlon["lat"] * 10).round() / 10
pod_latlon["a_lon"] = (pod_latlon["lon"] * 10).round() / 10

t = t.merge(pod_latlon[["pod", "a_lat", "a_lon"]], on="pod", how="left")
t_utci_idx = (t[["time", "pod", "a_lat", "a_lon"]]
              .dropna(subset=["a_lat", "a_lon"])
              .drop_duplicates(["time", "pod"]))

# ---------------------------------------------------------------------------
# 3. Load / cache UTCI — per-month caches, consistent with SM_preproc
# ---------------------------------------------------------------------------

utci_lookup = {}
for month in args.months:
    month_tag   = f"{args.year}{month:02d}"
    month_cache = os.path.join(args.data_dir, f"UTCI_{month_tag}_cache.pkl")

    if os.path.exists(month_cache):
        print(f"Loading UTCI cache: {month_cache}")
        with open(month_cache, "rb") as f:
            utci_lookup.update(pickle.load(f))
    else:
        utci_files = glob.glob(os.path.join(args.utci_dir, f"UTCI_{month_tag}*.nc"))
        if not utci_files:
            # Fallback: files may be organised in year or month subdirectories
            utci_files = glob.glob(os.path.join(args.utci_dir, "**", f"UTCI_{month_tag}*.nc"), recursive=True)
        if not utci_files:
            dir_ok = os.path.isdir(args.utci_dir)
            sample = os.listdir(args.utci_dir)[:5] if dir_ok else []
            sys.exit(
                f"ERROR: no UTCI NetCDF files found for {month_tag} in {args.utci_dir}\n"
                f"  dir exists: {dir_ok}  |  sample contents: {sample}"
            )
        print(f"Loading {len(utci_files)} UTCI NetCDF file(s) for {month_tag} ...")
        utci_ds = xr.open_mfdataset(utci_files, combine="by_coords")
        utci_4h = utci_ds.resample(time="4H").mean()

        month_rows = t_utci_idx[pd.to_datetime(t_utci_idx["time"]).dt.month == month]
        unique_lookups = month_rows[["time", "a_lat", "a_lon"]].drop_duplicates()
        month_lookup = {}
        for _, row in tqdm(unique_lookups.iterrows(), total=len(unique_lookups),
                           desc=f"UTCI lookup {month_tag}"):
            key = (row["time"], row["a_lat"], row["a_lon"])
            month_lookup[key] = utci_4h.sel(
                latitude=row["a_lat"], longitude=row["a_lon"],
                time=row["time"], method="nearest"
            )["UTCI"].values.item()

        with open(month_cache, "wb") as f:
            pickle.dump(month_lookup, f)
        print(f"UTCI cache saved → {month_cache}")
        utci_lookup.update(month_lookup)

t_utci_idx = t_utci_idx.copy()
t_utci_idx["UTCI"] = t_utci_idx.apply(
    lambda r: utci_lookup.get((r["time"], r["a_lat"], r["a_lon"])), axis=1
)
t = t.merge(t_utci_idx[["time", "pod", "UTCI"]], on=["time", "pod"], how="left")
t = t.dropna(subset=["UTCI"])
t = t[t["UTCI"] < 100]  # drop missing/sentinel values
print(f"After UTCI merge: {len(t):,} rows, {t['pod'].nunique():,} pods")

# ---------------------------------------------------------------------------
# 4. Detect AC ownership
# ---------------------------------------------------------------------------

print("Running detect_ac_ownership ...")
ac_df = detect_ac_ownership(t)
n_ac = (ac_df["has_ac"] == "true").sum()
print(f"  {n_ac:,} / {len(ac_df):,} pods with AC ({n_ac / len(ac_df) * 100:.1f}%)")

ac_df.to_csv(out_path)
print(f"Saved → {out_path}")
