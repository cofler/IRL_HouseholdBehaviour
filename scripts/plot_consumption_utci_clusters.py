"""
plot_consumption_utci_clusters.py – Daily consumption vs UTCI per cluster.

For each cluster in the given period, produces a scatter of daily-mean
consumption (daytime 08:00–20:00) vs daily-mean UTCI, plus a piecewise-
linear fit to identify the thermal setpoint.

Usage:
    python plot_consumption_utci_clusters.py --period 202107
    python plot_consumption_utci_clusters.py --period 202106_202108 --data-dir /path/to/data
    python plot_consumption_utci_clusters.py --period 202107 --outdir /tmp/out

Reads:   data/cluster_<N>_<period>_ctx.csv   (MultiIndex columns)
Writes:  clusters/consumption_utci_<period>/
           cluster_<seq>_cons_utci.png      (one per cluster)
           all_clusters_cons_utci.png       (combined overview)
           setpoints.csv                    (estimated setpoints)
"""

import os
import sys
import glob
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as _stats

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("--period",       type=str, required=True,
                    help="Period string, e.g. 202107 or 202106_202108")
parser.add_argument("--suffix",       type=str, default="ctx",
                    help="Filename suffix after the period (e.g. 'ctx')")
parser.add_argument("--data-dir",     type=str, default=None)
parser.add_argument("--clusters-dir", type=str, default=None)
parser.add_argument("--outdir",       type=str, default=None)
parser.add_argument("--min-obs",      type=int, default=30,
                    help="Min daily observations per cluster for fitting")
parser.add_argument("--n-bp",         type=int, default=100,
                    help="Grid points for breakpoint search")
args = parser.parse_args()

PERIOD       = args.period
SUFFIX       = args.suffix
MIN_OBS      = args.min_obs
N_BP         = args.n_bp

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(SCRIPT_DIR)

def _find_dir(name):
    for base in (SCRIPT_DIR, ROOT_DIR):
        p = os.path.join(base, name)
        if os.path.isdir(p):
            return p
    return os.path.join(SCRIPT_DIR, name)

DATA_DIR     = args.data_dir     or _find_dir("data")
CLUSTERS_DIR = args.clusters_dir or _find_dir("clusters")
_sfx_pat     = f"_{SUFFIX}" if SUFFIX else ""
OUT_DIR      = args.outdir or os.path.join(CLUSTERS_DIR, f"consumption_utci_{PERIOD}{_sfx_pat}")
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# DISCOVER CLUSTER FILES
# ─────────────────────────────────────────────────────────────────────────────
pattern   = os.path.join(DATA_DIR, f"cluster_*_{PERIOD}{_sfx_pat}.csv")
all_files = sorted(glob.glob(pattern))
if not all_files:
    sys.exit(f"No cluster files found matching: {pattern}")

def _cluster_id(path):
    import re
    m = re.search(r"cluster_([^_]+)_\d", os.path.basename(path))
    return int(m.group(1)) if m else 0

all_files  = sorted(all_files, key=_cluster_id)
raw_ids    = [_cluster_id(f) for f in all_files]
# Sequential labels: sort by raw id and number 1..N
_id_remap  = {old: new for new, old in enumerate(raw_ids, start=1)}
seq_labels = [_id_remap[r] for r in raw_ids]
n_clusters = len(all_files)

print(f"Period     : {PERIOD}")
print(f"Data dir   : {DATA_DIR}")
print(f"Output dir : {OUT_DIR}")
print(f"Found {n_clusters} cluster(s): {raw_ids} → sequential {seq_labels}")

# Colour palette (same tab10 logic used in compare_clusters.py)
_tab10 = plt.cm.tab10(np.linspace(0, 1, max(n_clusters, 1)))
colors = {seq: _tab10[min(seq - 1, n_clusters - 1)] for seq in seq_labels}

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def _load_cluster_csv(path):
    df = pd.read_csv(path, header=[0, 1], index_col=0, low_memory=False)
    df.columns = pd.MultiIndex.from_tuples(
        [(str(a).strip(), str(b).strip()) for a, b in df.columns]
    )
    return df

def _extract_timeseries(cluster_df, var):
    if var not in cluster_df.columns.get_level_values(0):
        return pd.DataFrame(columns=["pod", "time", var])
    sub = cluster_df[var].copy()
    sub.index.name = "pod"
    long = sub.stack(future_stack=True).reset_index()
    long.columns = ["pod", "time", var]
    long["time"] = pd.to_datetime(long["time"])
    long[var] = pd.to_numeric(long[var], errors="coerce")
    return long

# ─────────────────────────────────────────────────────────────────────────────
# SETPOINT DETECTION – piecewise linear (1 breakpoint)
# ─────────────────────────────────────────────────────────────────────────────
def _piecewise_sse(x, y, bp):
    """SSE of a 2-segment piecewise linear fit at breakpoint bp."""
    mask_l = x <= bp
    mask_r = x >  bp
    sse = 0.0
    for m in (mask_l, mask_r):
        if m.sum() < 2:
            return np.inf
        slope, intercept, *_ = _stats.linregress(x[m], y[m])
        resid = y[m] - (slope * x[m] + intercept)
        sse  += float(np.dot(resid, resid))
    return sse

def _fit_piecewise(x, y, n_bp=100, utci_range=(15, 45)):
    """
    Grid-search for the best 1-breakpoint piecewise linear fit.

    Returns (bp, slope_l, int_l, slope_r, int_r, r2_pwl, r2_linear).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < MIN_OBS:
        return None

    bp_grid = np.linspace(max(utci_range[0], np.percentile(x, 10)),
                          min(utci_range[1], np.percentile(x, 90)),
                          n_bp)
    sse_vals = [_piecewise_sse(x, y, bp) for bp in bp_grid]
    best_bp  = float(bp_grid[int(np.argmin(sse_vals))])

    def _seg(m):
        if m.sum() < 2:
            return 0.0, np.mean(y[m]) if m.sum() else 0.0
        sl, ic, *_ = _stats.linregress(x[m], y[m])
        return float(sl), float(ic)

    ml = x <= best_bp
    mr = x >  best_bp
    sl_l, ic_l = _seg(ml)
    sl_r, ic_r = _seg(mr)

    # R² for piecewise vs plain linear
    y_hat_pwl = np.where(x <= best_bp,
                         sl_l * x + ic_l,
                         sl_r * x + ic_r)
    ss_res_pwl = float(np.sum((y - y_hat_pwl) ** 2))
    ss_tot     = float(np.sum((y - y.mean()) ** 2))
    r2_pwl     = 1.0 - ss_res_pwl / ss_tot if ss_tot > 0 else np.nan

    sl_lin, ic_lin, r_lin, *_ = _stats.linregress(x, y)
    r2_lin = float(r_lin ** 2)

    return dict(bp=best_bp, sl_l=sl_l, ic_l=ic_l, sl_r=sl_r, ic_r=ic_r,
                r2_pwl=r2_pwl, r2_lin=r2_lin,
                sl_lin=sl_lin, ic_lin=ic_lin)

# ─────────────────────────────────────────────────────────────────────────────
# PER-CLUSTER PLOT
# ─────────────────────────────────────────────────────────────────────────────
setpoints_records = []

# Collect daily data for the combined overview
all_daily = []

for path, raw_id, seq in zip(all_files, raw_ids, seq_labels):
    print(f"\nCluster {raw_id} (seq {seq}) …")
    try:
        raw = _load_cluster_csv(path)
    except Exception as e:
        print(f"  [SKIP] {e}")
        continue

    ts_val  = _extract_timeseries(raw, "val")
    ts_utci = _extract_timeseries(raw, "UTCI")

    if ts_val.empty or ts_utci.empty:
        print(f"  [SKIP] missing val or UTCI")
        continue

    # Daily means per POD (one point per pod per day, no subdaily filtering)
    ts_val["date"]  = ts_val["time"].dt.date
    ts_utci["date"] = ts_utci["time"].dt.date

    daily_val  = ts_val.groupby(["pod", "date"])["val"].mean().reset_index()
    daily_utci = ts_utci.groupby(["pod", "date"])["UTCI"].mean().reset_index()

    daily = daily_val.merge(daily_utci, on=["pod", "date"]).dropna(subset=["val", "UTCI"])
    if daily.empty:
        print(f"  [SKIP] empty after daily groupby")
        continue

    daily["cluster"] = seq
    all_daily.append(daily)

    x = daily["UTCI"].values
    y = daily["val"].values

    fit = _fit_piecewise(x, y, n_bp=N_BP)

    # ── figure ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    col = colors[seq]

    # scatter: pod-day points (subsampled for rendering speed)
    n_sub = min(5000, len(daily))
    sub   = daily.sample(n_sub, random_state=42)
    ax.scatter(sub["UTCI"], sub["val"], s=4, alpha=0.20, color=col, linewidths=0,
               label=f"pod-day means (n={len(daily):,})")

    # piecewise fit
    if fit is not None:
        x_line = np.linspace(x.min(), x.max(), 300)
        y_line = np.where(x_line <= fit["bp"],
                          fit["sl_l"] * x_line + fit["ic_l"],
                          fit["sl_r"] * x_line + fit["ic_r"])
        ax.plot(x_line, y_line, color="crimson", lw=2.0, zorder=4,
                label=f"Piecewise fit (R²={fit['r2_pwl']:.2f})")
        ax.axvline(fit["bp"], color="crimson", lw=1.2, ls="--", zorder=4,
                   label=f"Setpoint ≈ {fit['bp']:.1f} °C")

        # slope annotation
        _ann = (f"slope below: {fit['sl_l']:+.3f} kW/°C\n"
                f"slope above: {fit['sl_r']:+.3f} kW/°C")
        ax.text(0.03, 0.97, _ann, transform=ax.transAxes,
                va="top", ha="left", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

        setpoints_records.append(dict(
            raw_id=raw_id, seq_id=seq,
            setpoint_utci=round(fit["bp"], 2),
            slope_below=round(fit["sl_l"], 4),
            slope_above=round(fit["sl_r"], 4),
            r2_piecewise=round(fit["r2_pwl"], 3),
            r2_linear=round(fit["r2_lin"], 3),
            n_days=daily["date"].nunique(),
            n_pods=daily["pod"].nunique(),
        ))

    ax.set_xlabel("Daily mean UTCI (°C)")
    ax.set_ylabel("Daily mean consumption (kW)")
    ax.set_title(f"Cluster {seq}  –  Daily consumption vs UTCI\n"
                 f"(daily means per pod, period {PERIOD})",
                 fontsize=11)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f"cluster_{seq:02d}_cons_utci.png")
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  Saved: {out_path}")

# ─────────────────────────────────────────────────────────────────────────────
# COMBINED OVERVIEW FIGURE
# ─────────────────────────────────────────────────────────────────────────────
if all_daily:
    combined = pd.concat(all_daily, ignore_index=True)
    seqs_present = sorted(combined["cluster"].unique())
    nc = len(seqs_present)

    ncols = min(4, nc)
    nrows = int(np.ceil(nc / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    for idx, seq in enumerate(seqs_present):
        ax  = axes[idx // ncols][idx % ncols]
        col = colors[seq]
        sub = combined[combined["cluster"] == seq]
        x, y = sub["UTCI"].values, sub["val"].values

        ax.scatter(x, y, s=8, alpha=0.45, color=col, linewidths=0)

        fit = _fit_piecewise(x, y, n_bp=N_BP)
        if fit is not None:
            x_l = np.linspace(x.min(), x.max(), 200)
            y_l = np.where(x_l <= fit["bp"],
                           fit["sl_l"] * x_l + fit["ic_l"],
                           fit["sl_r"] * x_l + fit["ic_r"])
            ax.plot(x_l, y_l, color="crimson", lw=1.6)
            ax.axvline(fit["bp"], color="crimson", lw=1.0, ls="--",
                       label=f"SP≈{fit['bp']:.1f}°C")
            ax.legend(fontsize=7.5)

        ax.set_title(f"Cluster {seq}", fontsize=10, color=col, fontweight="bold")
        ax.set_xlabel("UTCI (°C)", fontsize=8)
        ax.set_ylabel("cons. (kW)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)

    # hide empty subplots
    for idx in range(len(seqs_present), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle(f"Daily consumption vs UTCI – all clusters  ({PERIOD})",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_all = os.path.join(OUT_DIR, "all_clusters_cons_utci.png")
    plt.savefig(out_all, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nCombined overview: {out_all}")

# ─────────────────────────────────────────────────────────────────────────────
# SETPOINTS CSV
# ─────────────────────────────────────────────────────────────────────────────
if setpoints_records:
    df_sp = pd.DataFrame(setpoints_records).sort_values("seq_id")
    out_sp = os.path.join(OUT_DIR, "setpoints.csv")
    df_sp.to_csv(out_sp, index=False)
    print(f"\nSetpoints summary:")
    print(df_sp.to_string(index=False))
    print(f"Saved: {out_sp}")
else:
    print("\n[WARN] No setpoints estimated.")

print("\nDone.")
