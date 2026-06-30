"""
compare_clusters.py  –  Generic cluster comparison plots.

Usage:
    python compare_clusters.py --c1 1  --c2 7 --period 202106_202108
    python compare_clusters.py --c1 3  --c2 11 --period 202107
    python compare_clusters.py --c1 5  --c2 9  --period 202106 --outdir /tmp/out

Reads cluster CSV files produced by smartmeter_clustering.py:
    data/cluster_<N>_<period>_ctx.csv   (MultiIndex columns: (variable, timestamp))

All data – consumption, UTCI, context variables, and lat/lon – is sourced
exclusively from those cluster CSV files. No other data file is required.

All plots are saved to:   clusters/cl<A>_vs_cl<B>_<period>/  (or --outdir)

Plot inventory
──────────────
Consumption (val)
  cons_daily_profile.png         mean hourly profile, line + CI band (2 styles)
  cons_weekly_heatmap.png        hour×weekday heatmap side-by-side
  cons_dow_bars.png              day-of-week grouped bars + violin alternatives
  cons_distribution.png          violin + CDF overlay
  cons_monthly_trend.png         daily-total area chart over the period
  cons_utci_scatter.png          hexbin UTCI vs consumption

UTCI
  utci_daily_profile.png         mean hourly UTCI profile + CI
  utci_distribution.png          histogram + KDE + boxplot
  utci_monthly_trend.png         daily-mean UTCI over the period

Context variables
  ctx_income.png                 income brackets – grouped bars, stacked bars, difference bars
  ctx_income_radar.png           radar/spider chart of income shares
  ctx_income_per_pod.png         per-POD distribution (hist+KDE) for each income bracket
  ctx_demographics.png           urbanization, vintage (mean), GVI, AC ownership (box + hist)
  ctx_all_radar.png              radar of all normalised static context vars
  ctx_2d_scatter.png             cross-scatter: urbanization × vintage/GVI/AC, coloured by cluster
  ctx_diverging.png              all vars sorted by |C1−C2| – diverging bars + dot-plot
  ctx_correlations.png           correlation matrices per cluster + difference matrix
  ctx_map_income_<bracket>.png   province choropleth per income bracket (C1|C2|diff)
  ctx_map_urbanization.png       province choropleth – urbanization   (C1|C2|diff)
  ctx_map_vintage.png            province choropleth – building vintage (C1|C2|diff)
  ctx_map_gvi.png                province choropleth – GVI index      (C1|C2|diff)
  ctx_map_ac_ownership.png       province choropleth – AC ownership   (C1|C2|diff)

Location
  map_scatter.png                POD scatter on Italy (scatter + kernel-density style)
  map_province.png               province-level POD-count choropleth
"""

import os
import sys
import warnings
import argparse

import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG – all overridable via CLI
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("--c1",          type=str,   default="cluster_2_202107_ctx.csv",  help="First cluster filename (e.g. cluster_3_202107_ctx.csv)")
parser.add_argument("--c2",          type=str,   default="cluster_11_202107_ctx.csv", help="Second cluster filename")
parser.add_argument("--period",      type=str,   default=None,    help="Period string e.g. 202107 (auto-detected from filename if omitted)")
parser.add_argument("--income-year", type=int,   default=None,    help="Income year (default: derived from --period)")
parser.add_argument("--data-dir",    type=str,   default=None,    help="Path to data/ directory (overrides auto-detect)")
parser.add_argument("--clusters-dir",type=str,   default=None,    help="Path to clusters/ directory (overrides auto-detect)")
parser.add_argument("--outdir",      type=str,   default=None,    help="Output directory (overrides default clusters/cl<A>_vs_cl<B>_<period>/)")
parser.add_argument("--summary-only", action="store_true",          help="Only produce summary_figure.png; skip all other plots")
args, _ = parser.parse_known_args()

def _cluster_id(fname):
    """Extract short cluster ID from filename, e.g. '3' from cluster_3_202107_ctx.csv."""
    stem = os.path.splitext(os.path.basename(fname))[0]
    m = re.search(r"cluster_([^_]+)_\d{6}", stem)
    return m.group(1) if m else stem

def _period_from_fname(fname):
    """Extract period string from filename: YYYYMM_YYYYMM (multi-month) or YYYYMM."""
    m = re.search(r"(\d{6}_\d{6}|\d{6})", os.path.basename(fname))
    return m.group(1) if m else None

def _suffix_from_fname(fname):
    """Extract trailing non-numeric segment, e.g. 'ctx' from cluster_3_202107_ctx.csv."""
    stem = os.path.splitext(os.path.basename(fname))[0]
    last = stem.rsplit("_", 1)[-1]
    return "" if last.isdigit() else last

C1 = _cluster_id(args.c1)
C2 = _cluster_id(args.c2)
PERIOD = args.period or _period_from_fname(args.c1) or "unknown"
SUFFIX = _suffix_from_fname(args.c1)
# Derive income year from period YYYYMM if not explicitly given
INCOME_YEAR = args.income_year if args.income_year is not None else int(PERIOD[:4])
ALPHA_CI = 0.20
PAL      = {C1: "#2166ac", C2: "#d6604d"}   # placeholder – overridden below with tab10 palette
LABELS   = {C1: f"Cluster {C1}", C2: f"Cluster {C2}"}  # overridden below after DATA_DIR is known

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(SCRIPT_DIR)

def _find_dir(name):
    """Return the first existing directory named `name` near the script."""
    for base in [SCRIPT_DIR, ROOT_DIR]:
        p = os.path.join(base, name)
        if os.path.isdir(p):
            return p
    return os.path.join(SCRIPT_DIR, name)   # will be created

DATA_DIR     = args.data_dir     if args.data_dir     else _find_dir("data")
CLUSTERS_DIR = args.clusters_dir if args.clusters_dir else _find_dir("clusters")

# ── Sequential cluster numbering (same logic as plot_clusters_from_saved.py) ──
import glob as _glob
_sfx_pat  = f"_{SUFFIX}" if SUFFIX else ""
_all_files = sorted(_glob.glob(os.path.join(DATA_DIR, f"cluster_*_{PERIOD}{_sfx_pat}.csv")))
_all_ids   = sorted(
    int(_cluster_id(f)) for f in _all_files
    if _cluster_id(f).isdigit()
)
_id_remap  = {str(old): str(new) for new, old in enumerate(_all_ids, start=1)}
seq_C1     = _id_remap.get(C1, C1)
seq_C2     = _id_remap.get(C2, C2)
LABELS     = {C1: f"Cluster {seq_C1}", C2: f"Cluster {seq_C2}"}

# ── Cluster colours – same tab10 palette as cluster_map.py ───────────────────
_n_clusters = max(len(_all_ids), 1)
_tab10      = plt.cm.tab10(np.linspace(0, 1, _n_clusters))
def _seq_color(seq_label):
    idx = int(seq_label) - 1  # sequential labels are 1-based
    return _tab10[min(idx, _n_clusters - 1)]
PAL = {C1: _seq_color(seq_C1), C2: _seq_color(seq_C2)}

_sfx    = f"_{SUFFIX}" if SUFFIX else ""
OUT_DIR = args.outdir if args.outdir else os.path.join(CLUSTERS_DIR, f"cl{seq_C1}_vs_cl{seq_C2}_{PERIOD}{_sfx}")
os.makedirs(OUT_DIR,      exist_ok=True)
os.makedirs(CLUSTERS_DIR, exist_ok=True)

print(f"Sequential mapping: {_id_remap}")
print(f"Output dir : {OUT_DIR}")

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def _load_cluster_csv(fname):
    """Load a cluster CSV (MultiIndex columns) from data/<fname>."""
    path = os.path.join(DATA_DIR, os.path.basename(fname))
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cluster file not found: {path}")
    print(f"  Loading {path} …")
    df = pd.read_csv(path, header=[0, 1], index_col=0, low_memory=False)
    # Normalise column level values (strip whitespace)
    df.columns = pd.MultiIndex.from_tuples(
        [(str(a).strip(), str(b).strip()) for a, b in df.columns]
    )
    return df


def _extract_timeseries(cluster_df, var):
    """Stack a (pod × timestamp) slice into a long DataFrame."""
    if var not in cluster_df.columns.get_level_values(0):
        return pd.DataFrame(columns=["pod", "time", var])
    sub = cluster_df[var].copy()
    sub.index.name = "pod"
    long = sub.stack(future_stack=True).reset_index()
    long.columns = ["pod", "time", var]
    long["time"] = pd.to_datetime(long["time"])
    long[var] = pd.to_numeric(long[var], errors="coerce")
    return long


def _extract_context(cluster_df, cols):
    """Return one row per pod with static context variable values."""
    available = [c for c in cols if c in cluster_df.columns.get_level_values(0)]
    if not available:
        return pd.DataFrame(index=cluster_df.index)
    # each context col is repeated across timestamps → take first timestamp
    rows = {}
    for col in available:
        raw = cluster_df[col].iloc[:, 0]
        num = pd.to_numeric(raw, errors="coerce")
        if num.isna().all():
            # handle boolean strings "True"/"False" (e.g. AC_ownership in CSV)
            lower = raw.astype(str).str.lower()
            if lower.isin(["true", "false"]).any():
                num = lower.map({"true": 1.0, "false": 0.0})
        rows[col] = num
    return pd.DataFrame(rows, index=cluster_df.index)


# ── context column definitions (built after INCOME_YEAR is known) ─────────────
INCOME_COLS = [
    f"freq_less_10k_{INCOME_YEAR}",
    f"freq_10k_15k_{INCOME_YEAR}",
    f"freq_15k_26k_{INCOME_YEAR}",
    f"freq_26k_55k_{INCOME_YEAR}",
    f"freq_55k_75k_{INCOME_YEAR}",
    f"freq_75k_120k_{INCOME_YEAR}",
    f"freq_more_120k_{INCOME_YEAR}",
]
INCOME_LABELS = ["<10k", "10–15k", "15–26k", "26–55k", "55–75k", "75–120k", ">120k"]
DEMO_COLS  = ["urbanization", "vintage_mean", "GVI_mean", "AC_ownership"]
PRICE_COLS = ["price_fixed", "price_var_monthly"]

ALL_STATIC_COLS = INCOME_COLS + DEMO_COLS + PRICE_COLS

# Display labels for context columns that need special handling
_COL_LABEL = {
    "urbanization":   "Urbanization",
    "vintage_mean":   "Building vintage (mean)",
    "GVI_mean":       "GVI index",
    "AC_ownership":   "AC ownership",
    "price_fixed":    "Price fixed (€/kWh)",
    "price_var_monthly": "Price variable (€/kWh)",
}

def _col_display(col):
    if col in _COL_LABEL:
        return _COL_LABEL[col]
    return (col.replace(f"_{INCOME_YEAR}", "")
               .replace("freq_", "")
               .replace("AC_ownership", "AC ownership")
               .replace("GVI_mean", "GVI")
               .replace("_", " "))

print(f"Config: C1={C1}  C2={C2}  period={PERIOD}  income_year={INCOME_YEAR}")

# ── load ─────────────────────────────────────────────────────────────────────
print(f"\nLoading cluster {C1} and cluster {C2} …")
try:
    raw = {C1: _load_cluster_csv(args.c1), C2: _load_cluster_csv(args.c2)}
except FileNotFoundError as e:
    sys.exit(str(e))

ts_val  = {c: _extract_timeseries(raw[c], "val")  for c in (C1, C2)}
ts_utci = {c: _extract_timeseries(raw[c], "UTCI") for c in (C1, C2)}
ctx     = {c: _extract_context(raw[c], ALL_STATIC_COLS) for c in (C1, C2)}

# Merge timeseries for joint use
for c in (C1, C2):
    ts_val[c]["cluster"]  = c
    ts_utci[c]["cluster"] = c

val_all  = pd.concat(ts_val.values(),  ignore_index=True)
utci_all = pd.concat(ts_utci.values(), ignore_index=True)

# Temporal helpers
val_all["date"]     = val_all["time"].dt.date
val_all["hour"]     = val_all["time"].dt.hour
val_all["weekday"]  = val_all["time"].dt.dayofweek   # 0=Mon
val_all["week"]     = val_all["time"].dt.isocalendar().week.astype(int)

utci_all["date"]    = utci_all["time"].dt.date
utci_all["hour"]    = utci_all["time"].dt.hour
utci_all["weekday"] = utci_all["time"].dt.dayofweek

print(f"  Cluster {C1}: {len(raw[C1])} PODs, {len(ts_val[C1])} val rows")
print(f"  Cluster {C2}: {len(raw[C2])} PODs, {len(ts_val[C2])} val rows")

# ─────────────────────────────────────────────────────────────────────────────
# LAT / LON – loaded from wip_with_all_var.csv (not stored in cluster CSVs)
# ─────────────────────────────────────────────────────────────────────────────
print("\nLoading lat/lon …")
latlon = {}

def _load_pod_ll(pod_ll_df, raw_c):
    pods_c = raw_c.index.astype(str)
    ll_c = pod_ll_df.reindex(pods_c).dropna()
    return ll_c if not ll_c.empty else None

wip_path = os.path.join(DATA_DIR, "wip_with_all_var.csv")
if os.path.exists(wip_path):
    wip_ll = pd.read_csv(wip_path, usecols=["pod", "lat", "lon"], low_memory=False)
    wip_ll["pod"] = wip_ll["pod"].astype(str)
    pod_ll = wip_ll.drop_duplicates("pod").set_index("pod")[["lat", "lon"]]
    for c in (C1, C2):
        ll_c = _load_pod_ll(pod_ll, raw[c])
        if ll_c is not None:
            latlon[c] = ll_c
    print(f"  PODs with coords (wip_with_all_var): C{C1}={len(latlon.get(C1, []))}  C{C2}={len(latlon.get(C2, []))}")

if not latlon:
    # Fallback: extract lat/lon from cluster CSV columns if present
    for c in (C1, C2):
        top_lvl = raw[c].columns.get_level_values(0)
        if "lat" in top_lvl and "lon" in top_lvl:
            ll_c = pd.DataFrame({
                "lat": pd.to_numeric(raw[c]["lat"].iloc[:, 0], errors="coerce"),
                "lon": pd.to_numeric(raw[c]["lon"].iloc[:, 0], errors="coerce"),
            }, index=raw[c].index).dropna()
            if not ll_c.empty:
                latlon[c] = ll_c
    if latlon:
        print(f"  PODs with coords (cluster CSV): C{C1}={len(latlon.get(C1, []))}  C{C2}={len(latlon.get(C2, []))}")

if not latlon:
    # Fallback: use context_variables_preprocessing (reads from cache dem_contextvariables_{year}.csv)
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        from context_variables_preprocessing import context_variables_preprocessing
        _ctx_locs = context_variables_preprocessing(year=INCOME_YEAR)
        _pod_ll = (_ctx_locs[["pod", "lat", "lon"]]
                   .dropna(subset=["lat", "lon"])
                   .assign(pod=lambda d: d["pod"].astype(str))
                   .drop_duplicates("pod")
                   .set_index("pod"))
        for c in (C1, C2):
            ll_c = _load_pod_ll(_pod_ll, raw[c])
            if ll_c is not None:
                latlon[c] = ll_c
        print(f"  PODs with coords (context_variables_preprocessing): C{C1}={len(latlon.get(C1, []))}  C{C2}={len(latlon.get(C2, []))}")
    except Exception as _loc_err:
        print(f"  WARNING: could not load lat/lon – {_loc_err}")

has_loc = bool(latlon)

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def savefig(name, fig=None):
    if SUFFIX:
        base, ext = os.path.splitext(name)
        name = f"{base}_{SUFFIX}{ext}"
    path = os.path.join(OUT_DIR, name)
    (fig or plt).savefig(path, dpi=160, bbox_inches="tight")
    plt.close("all")
    print(f"  → {path}")


def ci_band(ax, x, mean, std, color, alpha=ALPHA_CI, **kw):
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=alpha, **kw)


def cluster_legend(ax, clusters=(C1, C2)):
    handles = [Patch(facecolor=PAL[c], label=LABELS[c]) for c in clusters]
    ax.legend(handles=handles, fontsize=9, framealpha=0.9)


# ─────────────────────────────────────────────────────────────────────────────
# 17. SUMMARY FIGURE  (income stacked | daily profile | location map)
# ─────────────────────────────────────────────────────────────────────────────
print("[17] Summary figure …")

# ── Income bracket palette – reuse the same tab10 colours as section 11 ──────
_inc_avail_s   = [c for c in INCOME_COLS if c in ctx[C1].columns and c in ctx[C2].columns]
_colours_inc_s = plt.cm.tab10(np.linspace(0, 0.9, len(_inc_avail_s) if _inc_avail_s else 7))
_inc_labels_s  = INCOME_LABELS[:len(_inc_avail_s)] if _inc_avail_s else INCOME_LABELS

# ── Palette for summary figure panels (natural tab10 assignment) ──────────────
PAL_SWAP = {C1: PAL[C1], C2: PAL[C2]}

# ── Build 1×3 figure ──────────────────────────────────────────────────────────
_fig_sum, (_ax_inc, _ax_prof, _ax_map) = plt.subplots(
    1, 3, figsize=(22, 7),
    gridspec_kw={"width_ratios": [1, 1, 1.6]},
)

# ── Panel A – Income stacked bars ─────────────────────────────────────────────
if _inc_avail_s:
    _base_s = {c: 0.0 for c in (C1, C2)}
    for _j, (_col_s, _lab_s) in enumerate(zip(_inc_avail_s, _inc_labels_s)):
        for _i, _c in enumerate((C1, C2)):
            _h = ctx[_c][_col_s].mean() * 100
            _ax_inc.bar(_i, _h, bottom=_base_s[_c], color=_colours_inc_s[_j],
                        alpha=0.85, label=_lab_s if _i == 0 else "")
            _base_s[_c] += _h
    _ax_inc.set_xticks([0, 1])
    _ax_inc.set_xticklabels([LABELS[C1], LABELS[C2]])
    _ax_inc.get_xticklabels()[0].set_color(PAL_SWAP[C1])
    _ax_inc.get_xticklabels()[1].set_color(PAL_SWAP[C2])
    _ax_inc.set_ylabel("Mean share (%)")
    _ax_inc.set_title("Income distribution", fontsize=11)
    _ax_inc.legend(fontsize=7, loc="upper right", ncol=1)
    _ax_inc.grid(axis="y", alpha=0.3)
else:
    _ax_inc.text(0.5, 0.5, "Income data\nnot available",
                 ha="center", va="center", transform=_ax_inc.transAxes)

# ── Panel B – Combined daily profile (val>0, both clusters, swapped colours, ±1σ fill)
_hourly_pos = (
    val_all[val_all["val"] > 0]
    .groupby(["cluster", "hour"])["val"]
    .agg(["mean", "std"])
    .reset_index()
    .rename(columns={"mean": "mu", "std": "sigma"})
)
for _c in (C1, C2):
    _row = _hourly_pos[_hourly_pos["cluster"] == _c].sort_values("hour")
    _h, _mu, _sig = _row["hour"].values, _row["mu"].values, _row["sigma"].values
    _ax_prof.fill_between(_h, _mu - _sig, _mu + _sig,
                          color=PAL_SWAP[_c], alpha=0.25)
    _ax_prof.plot(_h, _mu, color=PAL_SWAP[_c], lw=2.5, label=LABELS[_c])
_ax_prof.set_xlabel("Hour of day")
_ax_prof.set_ylabel("Mean consumption (kWh)")
_ax_prof.set_title("Mean daily profile", fontsize=11, fontweight="bold")
_ax_prof.set_xticks(range(0, 24, 4))
_ax_prof.grid(alpha=0.3)
_prof_handles = [
    plt.Line2D([0], [0], color=PAL_SWAP[_c], lw=2.5, label=LABELS[_c])
    for _c in (C1, C2)
]
_ax_prof.legend(handles=_prof_handles, fontsize=9)

# ── Panel C – Pie-chart cluster map (only C1 & C2, same style as cluster_map)
if has_loc:
    try:
        import geopandas as gpd
        from shapely.geometry import Point
        from collections import defaultdict

        _map_frames = []
        for _c in (C1, C2):
            if _c in latlon:
                _ll = latlon[_c].copy()
                _ll["cluster"] = _c
                _map_frames.append(_ll)

        if _map_frames:
            _cdf_map = pd.concat(_map_frames).reset_index()
            _map_colors = {C1: PAL_SWAP[C1], C2: PAL_SWAP[C2]}

            _italy_shape_map = None
            _regions_url = (
                "https://raw.githubusercontent.com/openpolis/geojson-italy"
                "/master/geojson/limits_IT_regions.geojson"
            )
            _world_url = (
                "https://naciscdn.org/naturalearth/110m/cultural/"
                "ne_110m_admin_0_countries.zip"
            )
            try:
                _regions_s = gpd.read_file(_regions_url)
                _regions_s.boundary.plot(ax=_ax_map, linewidth=0.8,
                                         edgecolor="gray", alpha=0.7, zorder=1)
                _regions_s.plot(ax=_ax_map, facecolor="none", edgecolor="gray",
                                linewidth=1.2, zorder=1)
                _italy_shape_map = _regions_s.unary_union
            except Exception:
                try:
                    _world_s = gpd.read_file(_world_url)
                    _italy_s  = _world_s[_world_s.NAME == "Italy"]
                    _italy_s.boundary.plot(ax=_ax_map, linewidth=1.2,
                                           edgecolor="gray", alpha=0.7, zorder=1)
                    _italy_shape_map = _italy_s.geometry.iloc[0]
                except Exception:
                    pass

            _ax_map.set_xlim(6.5, 18.5)
            _ax_map.set_ylim(36.0, 47.2)
            _ax_map.set_autoscale_on(False)

            _grid_sz  = 15 / 100.0
            _pie_scl  = 0.55
            _loc_cl   = defaultdict(list)
            for _, _r in _cdf_map.iterrows():
                _glo = np.round(_r["lon"] / _grid_sz) * _grid_sz
                _gla = np.round(_r["lat"] / _grid_sz) * _grid_sz
                _loc_cl[(round(_glo, 4), round(_gla, 4))].append(_r["cluster"])

            if _italy_shape_map is not None:
                _loc_cl = {
                    (lo, la): cl for (lo, la), cl in _loc_cl.items()
                    if (_italy_shape_map.contains(Point(lo, la))
                        or _italy_shape_map.boundary.distance(Point(lo, la)) < 0.1)
                }

            for (_lo, _la), _cl_list in _loc_cl.items():
                _cnt = {}
                for _c in _cl_list:
                    _cnt[_c] = _cnt.get(_c, 0) + 1
                _r = (0.1 + 0.05 * np.log(len(_cl_list) + 1)) * _pie_scl
                _cs = sorted(_cnt.keys())
                _wedges, _ = _ax_map.pie(
                    [_cnt[_c] for _c in _cs],
                    colors=[_map_colors[_c] for _c in _cs],
                    center=(_lo, _la),
                    radius=_r,
                    wedgeprops=dict(width=_r, edgecolor="white", linewidth=0.5),
                )
                for _w in _wedges:
                    _w.set_zorder(2)

            _ax_map.set_xlim(6.5, 18.5)
            _ax_map.set_ylim(36.0, 47.2)

            for _c in (C1, C2):
                if _c in latlon:
                    _ax_map.scatter([], [], c=[_map_colors[_c]],
                                    label=LABELS[_c], s=80)
            _ax_map.legend(fontsize=9, loc="upper right")
            _ax_map.grid(alpha=0.25, zorder=0)
            _ax_map.set_title("User locations", fontsize=11)

    except ImportError:
        _ax_map.text(0.5, 0.5, "geopandas not available",
                     ha="center", va="center", transform=_ax_map.transAxes)
else:
    _ax_map.text(0.5, 0.5, "No lat/lon data",
                 ha="center", va="center", transform=_ax_map.transAxes)

plt.tight_layout()
_fig_sum.subplots_adjust(wspace=0.08)
savefig("summary_figure.png", _fig_sum)

if args.summary_only:
    print(f"\nAll plots saved to: {OUT_DIR}")
    sys.exit(0)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CONSUMPTION – DAILY PROFILE
#    Two styles: (a) standard line+CI  (b) filled-area with transparency
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Consumption – daily profile …")

hourly = (
    val_all.groupby(["cluster", "hour"])["val"]
    .agg(["mean", "std"])
    .reset_index()
    .rename(columns={"mean": "mu", "std": "sigma"})
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for ax, title, draw_raw in zip(axes, ["Style A – line + CI band", "Style B – filled area"], [False, True]):
    for c in (C1, C2):
        row = hourly[hourly["cluster"] == c]
        h, mu, sigma = row["hour"].values, row["mu"].values, row["sigma"].values
        if draw_raw:
            ax.fill_between(h, mu - sigma, mu + sigma, color=PAL[c], alpha=0.35, label=f"{LABELS[c]} ±1σ")
            ax.plot(h, mu, color=PAL[c], lw=2.5)
        else:
            ax.plot(h, mu, color=PAL[c], lw=2, label=LABELS[c])
            ci_band(ax, h, mu, sigma, PAL[c])
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean consumption (kWh)" if ax is axes[0] else "")
    ax.set_title(title, fontsize=11)
    ax.set_xticks(range(0, 24, 4))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

fig.suptitle(f"Average hourly consumption – Cluster {C1} vs {C2}", fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("cons_daily_profile.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 2. CONSUMPTION – HOUR × WEEKDAY HEATMAP
# ─────────────────────────────────────────────────────────────────────────────
print("[2] Consumption – hour×weekday heatmap …")

DAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
vmin = val_all.groupby(["cluster", "weekday", "hour"])["val"].mean().min()
vmax = val_all.groupby(["cluster", "weekday", "hour"])["val"].mean().max()

for ax, c in zip(axes, (C1, C2)):
    piv = (
        val_all[val_all["cluster"] == c]
        .groupby(["weekday", "hour"])["val"]
        .mean()
        .unstack("hour")
    )
    im = ax.imshow(piv.values, aspect="auto", cmap="YlOrRd",
                   vmin=vmin, vmax=vmax, origin="upper")
    ax.set_yticks(range(7))
    ax.set_yticklabels(DAY_LABELS)
    ax.set_xticks(range(0, 24, 4))
    ax.set_xticklabels([f"{h}h" for h in range(0, 24, 4)])
    ax.set_title(LABELS[c], fontsize=12, fontweight="bold", color=PAL[c])
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Day of week" if ax is axes[0] else "")
    plt.colorbar(im, ax=ax, label="Mean kWh", shrink=0.8)

fig.suptitle(f"Consumption heatmap (hour × weekday) – Cluster {C1} vs {C2}",
             fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("cons_weekly_heatmap.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 3. CONSUMPTION – DAY-OF-WEEK BARS + VIOLIN
# ─────────────────────────────────────────────────────────────────────────────
print("[3] Consumption – day-of-week bars + violin …")

# Compute daily totals per pod per day (sum over all sub-hourly readings in a day)
daily = (
    val_all.groupby(["cluster", "pod", "date"])["val"]
    .sum()
    .reset_index()
    .rename(columns={"val": "daily_kwh"})
)
daily["weekday"] = pd.to_datetime(daily["date"]).dt.dayofweek

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Grouped bars
dow_mu = daily.groupby(["cluster", "weekday"])["daily_kwh"].mean().reset_index()
bar_w = 0.35
for i, c in enumerate((C1, C2)):
    sub = dow_mu[dow_mu["cluster"] == c].sort_values("weekday")
    x = sub["weekday"].values + (i - 0.5) * bar_w
    ax1.bar(x, sub["daily_kwh"], width=bar_w * 0.9, color=PAL[c],
            alpha=0.85, label=LABELS[c])
ax1.set_xticks(range(7))
ax1.set_xticklabels(DAY_LABELS)
ax1.set_ylabel("Mean daily consumption (kWh)")
ax1.set_title("Mean daily total by weekday")
ax1.legend(fontsize=9)
ax1.grid(axis="y", alpha=0.3)

# Violin
data_by_cluster = [
    daily[daily["cluster"] == c]["daily_kwh"].dropna().values for c in (C1, C2)
]
parts = ax2.violinplot(data_by_cluster, positions=[1, 2], widths=0.5,
                       showmedians=True, showextrema=True)
for i, (body, c) in enumerate(zip(parts["bodies"], (C1, C2))):
    body.set_facecolor(PAL[c])
    body.set_alpha(0.7)
for key in ["cmedians", "cmins", "cmaxes", "cbars"]:
    parts[key].set_color("black")
ax2.set_xticks([1, 2])
ax2.set_xticklabels([LABELS[C1], LABELS[C2]])
ax2.set_ylabel("Daily total (kWh)")
ax2.set_title("Daily total distribution (violin)")
ax2.grid(axis="y", alpha=0.3)
cluster_legend(ax2)

fig.suptitle(f"Day-of-week patterns – Cluster {C1} vs {C2}", fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("cons_dow_bars.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 4. CONSUMPTION – DISTRIBUTION (violin row + overlaid CDF + boxplots)
# ─────────────────────────────────────────────────────────────────────────────
print("[4] Consumption – distribution …")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel A – boxplot
bp = axes[0].boxplot(
    data_by_cluster, positions=[1, 2], widths=0.5,
    patch_artist=True,
    medianprops=dict(color="black", linewidth=2),
    flierprops=dict(marker="o", markersize=2, alpha=0.3),
)
for patch, c in zip(bp["boxes"], (C1, C2)):
    patch.set_facecolor(PAL[c])
    patch.set_alpha(0.7)
axes[0].set_xticks([1, 2])
axes[0].set_xticklabels([LABELS[C1], LABELS[C2]])
axes[0].set_ylabel("Daily total (kWh)")
axes[0].set_title("Box plot")
axes[0].grid(axis="y", alpha=0.3)

# Panel B – overlaid histogram
for c in (C1, C2):
    d = daily[daily["cluster"] == c]["daily_kwh"].dropna()
    axes[1].hist(d, bins=60, density=True, color=PAL[c], alpha=0.45, label=LABELS[c])
    kde = gaussian_kde(d)
    xs = np.linspace(d.min(), d.max(), 300)
    axes[1].plot(xs, kde(xs), color=PAL[c], lw=2)
axes[1].set_xlabel("Daily total (kWh)")
axes[1].set_title("Histogram + KDE")
axes[1].legend(fontsize=9)
axes[1].grid(alpha=0.3)

# Panel C – ECDF
for c in (C1, C2):
    d = np.sort(daily[daily["cluster"] == c]["daily_kwh"].dropna().values)
    p = np.arange(1, len(d) + 1) / len(d)
    axes[2].plot(d, p, color=PAL[c], lw=2, label=LABELS[c])
axes[2].set_xlabel("Daily total (kWh)")
axes[2].set_ylabel("Cumulative probability")
axes[2].set_title("ECDF")
axes[2].legend(fontsize=9)
axes[2].grid(alpha=0.3)

fig.suptitle(f"Consumption distribution – Cluster {C1} vs {C2}", fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("cons_distribution.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 5. CONSUMPTION – MONTHLY TREND (daily totals over time)
# ─────────────────────────────────────────────────────────────────────────────
print("[5] Consumption – monthly trend …")

daily_trend = (
    daily.groupby(["cluster", "date"])["daily_kwh"]
    .agg(["mean", "std"])
    .reset_index()
    .rename(columns={"mean": "mu", "std": "sigma"})
)
daily_trend["date"] = pd.to_datetime(daily_trend["date"])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

for ax, norm in [(ax1, False), (ax2, True)]:
    for c in (C1, C2):
        sub = daily_trend[daily_trend["cluster"] == c].sort_values("date")
        mu = sub["mu"].values
        sigma = sub["sigma"].values
        if norm:
            ref = np.nanmean(mu)
            mu = (mu - ref) / ref * 100 if ref != 0 else mu
            sigma = sigma / ref * 100 if ref != 0 else sigma
        ax.plot(sub["date"], mu, color=PAL[c], lw=1.8, label=LABELS[c])
        ci_band(ax, sub["date"], mu, sigma, PAL[c])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    ax.tick_params(axis="x", rotation=30)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    label = "% deviation from own mean" if norm else "Mean daily total (kWh)"
    ax.set_ylabel(label)
    title = "Normalised (% from cluster mean)" if norm else "Absolute daily totals"
    ax.set_title(title, fontsize=11)

fig.suptitle(f"Consumption trend over period – Cluster {C1} vs {C2}",
             fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("cons_monthly_trend.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 6. CONSUMPTION vs UTCI – SCATTER / HEXBIN
# ─────────────────────────────────────────────────────────────────────────────
print("[6] Consumption vs UTCI scatter …")

merged = {}
for c in (C1, C2):
    v = ts_val[c][["pod", "time", "val"]].copy()
    u = ts_utci[c][["pod", "time", "UTCI"]].copy()
    m = v.merge(u, on=["pod", "time"])
    m = m.dropna(subset=["val", "UTCI"])
    merged[c] = m

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# A – scatter (subsample)
for c in (C1, C2):
    sub = merged[c].sample(min(3000, len(merged[c])), random_state=42)
    axes[0].scatter(sub["UTCI"], sub["val"], c=PAL[c], alpha=0.12, s=5, label=LABELS[c])
axes[0].set_xlabel("UTCI (°C)")
axes[0].set_ylabel("Consumption (kWh)")
axes[0].set_title("Scatter (subsample)")
axes[0].legend(fontsize=9, markerscale=4)
axes[0].grid(alpha=0.3)

# B & C – hexbin per cluster
for ax, c in zip(axes[1:], (C1, C2)):
    m = merged[c]
    hb = ax.hexbin(m["UTCI"], m["val"], gridsize=35, cmap="YlOrRd", mincnt=1)
    plt.colorbar(hb, ax=ax, label="Count")
    ax.set_xlabel("UTCI (°C)")
    ax.set_ylabel("Consumption (kWh)")
    ax.set_title(f"Hexbin – {LABELS[c]}", color=PAL[c], fontweight="bold")
    ax.grid(alpha=0.3)

fig.suptitle(f"Consumption vs UTCI – Cluster {C1} vs {C2}", fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("cons_utci_scatter.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 7. UTCI – DAILY PROFILE
# ─────────────────────────────────────────────────────────────────────────────
print("[7] UTCI – daily profile …")

utci_hourly = (
    utci_all.groupby(["cluster", "hour"])["UTCI"]
    .agg(["mean", "std"])
    .reset_index()
    .rename(columns={"mean": "mu", "std": "sigma"})
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for ax, title in zip((ax1, ax2), ["Line + CI band", "Filled area"]):
    for c in (C1, C2):
        row = utci_hourly[utci_hourly["cluster"] == c]
        h, mu, sigma = row["hour"].values, row["mu"].values, row["sigma"].values
        ax.fill_between(h, mu - sigma, mu + sigma, color=PAL[c], alpha=0.25,
                        label=f"{LABELS[c]} ±1σ" if title == "Filled area" else "")
        ax.plot(h, mu, color=PAL[c], lw=2,
                label=LABELS[c] if title == "Line + CI band" else "")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("UTCI (°C)" if ax is ax1 else "")
    ax.set_title(title, fontsize=11)
    ax.set_xticks(range(0, 24, 4))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

fig.suptitle(f"Average UTCI profile – Cluster {C1} vs {C2}", fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("utci_daily_profile.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 8. UTCI – DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
print("[8] UTCI – distribution …")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

utci_data = {c: utci_all[utci_all["cluster"] == c]["UTCI"].dropna().values for c in (C1, C2)}

# Histogram + KDE
for c in (C1, C2):
    d = utci_data[c]
    axes[0].hist(d, bins=60, density=True, color=PAL[c], alpha=0.45, label=LABELS[c])
    kde = gaussian_kde(d)
    xs = np.linspace(d.min(), d.max(), 300)
    axes[0].plot(xs, kde(xs), color=PAL[c], lw=2)
axes[0].set_xlabel("UTCI (°C)")
axes[0].set_title("Histogram + KDE")
axes[0].legend(fontsize=9)
axes[0].grid(alpha=0.3)

# Box plot
bp = axes[1].boxplot(
    [utci_data[C1], utci_data[C2]],
    positions=[1, 2], widths=0.5, patch_artist=True,
    medianprops=dict(color="black", linewidth=2),
    flierprops=dict(marker=".", markersize=2, alpha=0.2),
)
for patch, c in zip(bp["boxes"], (C1, C2)):
    patch.set_facecolor(PAL[c]); patch.set_alpha(0.7)
axes[1].set_xticks([1, 2])
axes[1].set_xticklabels([LABELS[C1], LABELS[C2]])
axes[1].set_ylabel("UTCI (°C)")
axes[1].set_title("Box plot")
axes[1].grid(axis="y", alpha=0.3)

# ECDF
for c in (C1, C2):
    d = np.sort(utci_data[c])
    p = np.arange(1, len(d) + 1) / len(d)
    axes[2].plot(d, p, color=PAL[c], lw=2, label=LABELS[c])
axes[2].set_xlabel("UTCI (°C)")
axes[2].set_ylabel("Cumulative probability")
axes[2].set_title("ECDF")
axes[2].legend(fontsize=9)
axes[2].grid(alpha=0.3)

fig.suptitle(f"UTCI distribution – Cluster {C1} vs {C2}", fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("utci_distribution.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 9. UTCI – MONTHLY TREND
# ─────────────────────────────────────────────────────────────────────────────
print("[9] UTCI – monthly trend …")

utci_trend = (
    utci_all.groupby(["cluster", "date"])["UTCI"]
    .agg(["mean", "std"])
    .reset_index()
    .rename(columns={"mean": "mu", "std": "sigma"})
)
utci_trend["date"] = pd.to_datetime(utci_trend["date"])

fig, ax = plt.subplots(figsize=(14, 5))
for c in (C1, C2):
    sub = utci_trend[utci_trend["cluster"] == c].sort_values("date")
    ax.plot(sub["date"], sub["mu"], color=PAL[c], lw=1.8, label=LABELS[c])
    ci_band(ax, sub["date"], sub["mu"], sub["sigma"], PAL[c])
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
ax.tick_params(axis="x", rotation=30)
ax.set_ylabel("Mean daily UTCI (°C)")
ax.set_title(f"UTCI daily trend – Cluster {C1} vs {C2}", fontsize=13, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
savefig("utci_monthly_trend.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 10. UTCI × WEEKDAY HEATMAP
# ─────────────────────────────────────────────────────────────────────────────
print("[10] UTCI – weekday heatmap …")

utci_all_wd = utci_all.copy()
utci_all_wd["weekday"] = utci_all_wd["time"].dt.dayofweek

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
uv = utci_all_wd.groupby(["cluster", "weekday", "hour"])["UTCI"].mean()
vmin_u = uv.min(); vmax_u = uv.max()

for ax, c in zip(axes, (C1, C2)):
    piv = (
        utci_all_wd[utci_all_wd["cluster"] == c]
        .groupby(["weekday", "hour"])["UTCI"]
        .mean()
        .unstack("hour")
    )
    im = ax.imshow(piv.values, aspect="auto", cmap="RdYlBu_r",
                   vmin=vmin_u, vmax=vmax_u, origin="upper")
    ax.set_yticks(range(7))
    ax.set_yticklabels(DAY_LABELS)
    ax.set_xticks(range(0, 24, 4))
    ax.set_xticklabels([f"{h}h" for h in range(0, 24, 4)])
    ax.set_title(LABELS[c], fontsize=12, fontweight="bold", color=PAL[c])
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Day of week" if ax is axes[0] else "")
    plt.colorbar(im, ax=ax, label="Mean UTCI (°C)", shrink=0.8)

fig.suptitle(f"UTCI heatmap (hour × weekday) – Cluster {C1} vs {C2}",
             fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("utci_weekly_heatmap.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 11. CONTEXT – INCOME DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
print("[11] Context – income …")

inc_avail = [c for c in INCOME_COLS if c in ctx[C1].columns and c in ctx[C2].columns]

if inc_avail:
    # Mean income share per bracket per cluster
    inc_mu = {c: ctx[c][inc_avail].mean() * 100 for c in (C1, C2)}

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # A – grouped bar chart
    x = np.arange(len(INCOME_LABELS[:len(inc_avail)]))
    bar_w = 0.35
    for i, c in enumerate((C1, C2)):
        axes[0].bar(x + (i - 0.5) * bar_w, inc_mu[c].values, width=bar_w * 0.9,
                    color=PAL[c], alpha=0.85, label=LABELS[c])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(INCOME_LABELS[:len(inc_avail)], rotation=25, ha="right")
    axes[0].set_ylabel("Mean share (%)")
    axes[0].set_title("Grouped bars")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)

    # B – stacked bar chart
    bottoms = {c: np.zeros(len(inc_avail)) for c in (C1, C2)}
    colours_inc = plt.cm.tab10(np.linspace(0, 0.9, len(inc_avail)))
    for j, (col, lab) in enumerate(zip(inc_avail, INCOME_LABELS)):
        for i, c in enumerate((C1, C2)):
            val_ = ctx[c][col].mean() * 100
            axes[1].bar(i, val_, bottom=bottoms[c][j], color=colours_inc[j],
                        alpha=0.85, label=lab if i == 0 else "")
            bottoms[c][j + 1 if j + 1 < len(inc_avail) else j] = (
                bottoms[c][j] + val_ if j + 1 < len(inc_avail) else 0
            )
    # Fix stacking: redo properly
    axes[1].cla()
    base = {c: np.zeros(1) for c in (C1, C2)}
    for j, (col, lab) in enumerate(zip(inc_avail, INCOME_LABELS)):
        for i, c in enumerate((C1, C2)):
            h = ctx[c][col].mean() * 100
            axes[1].bar(i, h, bottom=base[c], color=colours_inc[j],
                        alpha=0.85, label=lab if i == 0 else "")
            base[c] = base[c] + h
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels([LABELS[C1], LABELS[C2]])
    axes[1].set_ylabel("Mean share (%)")
    axes[1].legend(fontsize=8, loc="upper right", ncol=1)
    axes[1].grid(axis="y", alpha=0.3)

    # C – difference bars (C1 – C2)
    diff = inc_mu[C1].values - inc_mu[C2].values
    cols_diff = [PAL[C1] if d > 0 else PAL[C2] for d in diff]
    axes[2].bar(x, diff, color=cols_diff, alpha=0.8, edgecolor="white")
    axes[2].axhline(0, color="black", lw=1)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(INCOME_LABELS[:len(inc_avail)], rotation=25, ha="right")
    axes[2].set_ylabel(f"Δ (%) = {LABELS[C1]} – {LABELS[C2]}")
    axes[2].set_title("Difference (C1 − C2)")
    axes[2].grid(axis="y", alpha=0.3)
    pos_patch = Patch(facecolor=PAL[C1], label=f"{LABELS[C1]} higher")
    neg_patch = Patch(facecolor=PAL[C2], label=f"{LABELS[C2]} higher")
    axes[2].legend(handles=[pos_patch, neg_patch], fontsize=9)

    fig.suptitle(f"Income distribution – Cluster {C1} vs {C2}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    savefig("ctx_income.png", fig)

    # ── Radar chart of income brackets ──────────────────────────────────────
    angles = np.linspace(0, 2 * np.pi, len(inc_avail), endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for c in (C1, C2):
        vals = (inc_mu[c].values / inc_mu[c].values.max() * 100).tolist()
        vals += vals[:1]
        ax.plot(angles, vals, color=PAL[c], lw=2, label=LABELS[c])
        ax.fill(angles, vals, color=PAL[c], alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(INCOME_LABELS[:len(inc_avail)], fontsize=9)
    ax.set_title(f"Income bracket radar – Cluster {C1} vs {C2}",
                 fontsize=12, fontweight="bold", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    plt.tight_layout()
    savefig("ctx_income_radar.png", fig)

else:
    print("  Income columns not available – skipping income plots")

# ─────────────────────────────────────────────────────────────────────────────
# 12. CONTEXT – URBANIZATION + VINTAGE (box + hist overlaid)
# ─────────────────────────────────────────────────────────────────────────────
print("[12] Context – demographics / environment …")

demo_avail = [col for col in DEMO_COLS if col in ctx[C1].columns and col in ctx[C2].columns]

if demo_avail:
    ncols_d = len(demo_avail)
    fig, axes = plt.subplots(2, ncols_d, figsize=(5 * ncols_d, 10))
    if ncols_d == 1:
        axes = axes.reshape(2, 1)

    for j, col in enumerate(demo_avail):
        data_col = {c: ctx[c][col].dropna().values for c in (C1, C2)}
        col_lbl = _col_display(col)
        _is_binary = set(np.unique(np.concatenate(list(data_col.values())))) <= {0.0, 1.0}

        ax_h = axes[0, j]
        ax_b = axes[1, j]

        if _is_binary:
            # Binary variable (e.g. AC_ownership): stacked bar showing % with/without
            pct_true  = {c: data_col[c].mean() * 100 for c in (C1, C2)}
            pct_false = {c: 100 - pct_true[c]        for c in (C1, C2)}
            x = [0, 1]
            ax_h.bar(x, [pct_true[C1],  pct_true[C2]],
                     color=[PAL[C1], PAL[C2]], alpha=0.85, label="Yes (1)")
            ax_h.bar(x, [pct_false[C1], pct_false[C2]],
                     bottom=[pct_true[C1], pct_true[C2]],
                     color=[PAL[C1], PAL[C2]], alpha=0.35, label="No (0)")
            ax_h.set_xticks(x)
            ax_h.set_xticklabels([LABELS[C1], LABELS[C2]], fontsize=9)
            ax_h.set_ylabel("Share (%)")
            ax_h.set_ylim(0, 100)
            ax_h.grid(axis="y", alpha=0.3)
            if j == 0:
                ax_h.legend(fontsize=8)
            for xi, c in zip(x, (C1, C2)):
                ax_h.text(xi, pct_true[c] / 2, f"{pct_true[c]:.1f}%",
                          ha="center", va="center", fontsize=9, fontweight="bold", color="white")
            # Bottom: bar of proportion only
            ax_b.bar(x, [pct_true[C1], pct_true[C2]],
                     color=[PAL[C1], PAL[C2]], alpha=0.85)
            ax_b.set_xticks(x)
            ax_b.set_xticklabels([LABELS[C1], LABELS[C2]], fontsize=9)
            ax_b.set_ylabel("% with = 1")
            ax_b.set_ylim(0, 100)
            ax_b.grid(axis="y", alpha=0.3)
        else:
            # Continuous variable: overlaid histogram + KDE (top), boxplot (bottom)
            for c in (C1, C2):
                ax_h.hist(data_col[c], bins=40, density=True, color=PAL[c], alpha=0.45, label=LABELS[c])
                if len(data_col[c]) > 2:
                    kde = gaussian_kde(data_col[c])
                    xs = np.linspace(data_col[c].min(), data_col[c].max(), 200)
                    ax_h.plot(xs, kde(xs), color=PAL[c], lw=2)
            ax_h.grid(alpha=0.3)
            if j == 0:
                ax_h.set_ylabel("Density")
                ax_h.legend(fontsize=9)
            bp = ax_b.boxplot(
                [data_col[C1], data_col[C2]],
                positions=[1, 2], widths=0.5, patch_artist=True,
                medianprops=dict(color="black", linewidth=2),
                flierprops=dict(marker=".", markersize=3, alpha=0.3),
            )
            for patch, c in zip(bp["boxes"], (C1, C2)):
                patch.set_facecolor(PAL[c]); patch.set_alpha(0.7)
            ax_b.set_xticks([1, 2])
            ax_b.set_xticklabels([LABELS[C1], LABELS[C2]], fontsize=9)
            ax_b.grid(axis="y", alpha=0.3)
            if j == 0:
                ax_b.set_ylabel("Value")

        ax_h.set_title(col_lbl, fontsize=11)
        ax_h.set_xlabel(col_lbl)

    fig.suptitle(f"Demographic & environmental context – Cluster {C1} vs {C2}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    savefig("ctx_demographics.png", fig)
else:
    print("  Demo columns not available – skipping")

# ─────────────────────────────────────────────────────────────────────────────
# 13. CONTEXT – ALL-VARIABLES RADAR CHART
# ─────────────────────────────────────────────────────────────────────────────
print("[13] Context – all-vars radar …")

radar_cols = [c for c in ALL_STATIC_COLS if c in ctx[C1].columns and c in ctx[C2].columns]

if len(radar_cols) >= 3:
    mu_all = {c: ctx[c][radar_cols].mean() for c in (C1, C2)}
    # Normalise each column to [0,1] using combined range
    norms = {}
    for col in radar_cols:
        combined = np.concatenate([ctx[C1][col].dropna().values, ctx[C2][col].dropna().values])
        mn, mx = combined.min(), combined.max()
        norms[col] = (mn, mx)

    def _norm(val, col):
        mn, mx = norms[col]
        return (val - mn) / (mx - mn) if mx != mn else 0.5

    angles_r = np.linspace(0, 2 * np.pi, len(radar_cols), endpoint=False).tolist()
    angles_r += angles_r[:1]

    short_labels = [
        _col_display(col).replace(" ", "\n") for col in radar_cols
    ]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    for c in (C1, C2):
        vals_r = [_norm(mu_all[c][col], col) for col in radar_cols]
        vals_r += vals_r[:1]
        ax.plot(angles_r, vals_r, color=PAL[c], lw=2, label=LABELS[c])
        ax.fill(angles_r, vals_r, color=PAL[c], alpha=0.12)
    ax.set_xticks(angles_r[:-1])
    ax.set_xticklabels(short_labels, fontsize=7.5)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7)
    ax.set_title(f"Normalised context variables – Cluster {C1} vs {C2}",
                 fontsize=12, fontweight="bold", pad=25)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=10)
    plt.tight_layout()
    savefig("ctx_all_radar.png", fig)
else:
    print("  Insufficient context columns for radar – skipping")

# ─────────────────────────────────────────────────────────────────────────────
# 14. CONTEXT – PRICING BREAKDOWN
# ─────────────────────────────────────────────────────────────────────────────
print("[14] Context – pricing …")

price_avail = [c for c in PRICE_COLS if c in ctx[C1].columns and c in ctx[C2].columns]

if price_avail:
    fig, axes = plt.subplots(1, len(price_avail), figsize=(6 * len(price_avail), 5))
    if len(price_avail) == 1:
        axes = [axes]
    for ax, col in zip(axes, price_avail):
        data_p = {c: ctx[c][col].dropna().values for c in (C1, C2)}
        bp = ax.boxplot(
            [data_p[C1], data_p[C2]],
            positions=[1, 2], widths=0.5, patch_artist=True,
            medianprops=dict(color="black", linewidth=2),
            flierprops=dict(marker=".", markersize=3, alpha=0.3),
        )
        for patch, c in zip(bp["boxes"], (C1, C2)):
            patch.set_facecolor(PAL[c]); patch.set_alpha(0.7)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([LABELS[C1], LABELS[C2]])
        ax.set_title(col.replace("_", " ").title())
        ax.set_ylabel("€/kWh")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Pricing context – Cluster {C1} vs {C2}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    savefig("ctx_pricing.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 14b. CONTEXT – PER-POD DISTRIBUTION FOR EACH INCOME BRACKET
#       Shows the spread *within* each cluster, not just the mean
# ─────────────────────────────────────────────────────────────────────────────
print("[14b] Context – per-POD income distributions …")

if inc_avail:
    n_inc = len(inc_avail)
    fig, axes = plt.subplots(2, n_inc, figsize=(4 * n_inc, 9))
    if n_inc == 1:
        axes = axes.reshape(2, 1)

    for j, (col, lab) in enumerate(zip(inc_avail, INCOME_LABELS[:n_inc])):
        data_inc = {c: ctx[c][col].dropna().values * 100 for c in (C1, C2)}

        # Top: overlaid histogram + KDE per cluster
        ax_h = axes[0, j]
        for c in (C1, C2):
            d = data_inc[c]
            ax_h.hist(d, bins=30, density=True, color=PAL[c], alpha=0.40, label=LABELS[c])
            if len(d) > 2:
                kde = gaussian_kde(d, bw_method=0.3)
                xs = np.linspace(max(d.min() - 1, 0), d.max() + 1, 200)
                ax_h.plot(xs, kde(xs), color=PAL[c], lw=2)
        ax_h.set_title(lab, fontsize=10, fontweight="bold")
        ax_h.grid(alpha=0.3)
        if j == 0:
            ax_h.set_ylabel("Density\n(share in % across PODs)", fontsize=8)
            ax_h.legend(fontsize=8)
        ax_h.tick_params(labelsize=8)

        # Bottom: violin
        parts = axes[1, j].violinplot(
            [data_inc[C1], data_inc[C2]],
            positions=[1, 2], widths=0.5,
            showmedians=True, showextrema=True,
        )
        for body, c in zip(parts["bodies"], (C1, C2)):
            body.set_facecolor(PAL[c]); body.set_alpha(0.65)
        for key in ["cmedians", "cmins", "cmaxes", "cbars"]:
            parts[key].set_color("black")
        axes[1, j].set_xticks([1, 2])
        axes[1, j].set_xticklabels([f"C{C1}", f"C{C2}"], fontsize=8)
        axes[1, j].grid(axis="y", alpha=0.3)
        if j == 0:
            axes[1, j].set_ylabel("Share (%)", fontsize=8)

    fig.suptitle(
        f"Per-POD income bracket distributions – Cluster {C1} vs {C2}",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    savefig("ctx_income_per_pod.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 14c. CONTEXT – 2-D CROSS SCATTER (urbanization × vintage, coloured by cluster)
# ─────────────────────────────────────────────────────────────────────────────
print("[14c] Context – 2-D cross-scatter …")

cross_pairs = [
    ("urbanization", "vintage_mean", "Urbanization", "Building vintage (mean)"),
    ("urbanization", "GVI_mean",     "Urbanization", "GVI index"),
    ("vintage_mean", "GVI_mean",     "Building vintage (mean)", "GVI index"),
    ("urbanization", "AC_ownership", "Urbanization", "AC ownership (0/1)"),
]
# add income concentration axis if available
_dom_inc = inc_avail[3] if len(inc_avail) > 3 else None   # 26–55k = largest middle bracket
if _dom_inc:
    cross_pairs.append((_dom_inc, "urbanization",
                        f"Income share {INCOME_LABELS[3]} (%)", "Urbanization"))

valid_cross = [(a, b, la, lb) for a, b, la, lb in cross_pairs
               if a in ctx[C1].columns and b in ctx[C1].columns
               and a in ctx[C2].columns and b in ctx[C2].columns]

if valid_cross:
    fig, axes = plt.subplots(1, len(valid_cross), figsize=(6 * len(valid_cross), 6))
    if len(valid_cross) == 1:
        axes = [axes]

    for ax, (xcol, ycol, xlbl, ylbl) in zip(axes, valid_cross):
        for c in (C1, C2):
            xv = ctx[c][xcol].dropna()
            yv = ctx[c][ycol].reindex(xv.index).dropna()
            xv = xv.reindex(yv.index)
            xscale = 100 if "freq_" in xcol else 1
            ax.scatter(xv * xscale, yv, c=PAL[c], s=15, alpha=0.35, label=LABELS[c])
            # cluster centroid marker
            ax.scatter(xv.mean() * xscale, yv.mean(),
                       c=PAL[c], s=180, marker="D", edgecolors="black",
                       linewidths=1.2, zorder=5, label=f"{LABELS[c]} centroid")
        ax.set_xlabel(xlbl, fontsize=10)
        ax.set_ylabel(ylbl, fontsize=10)
        ax.set_title(f"{xlbl.split()[0]} × {ylbl.split()[0]}", fontsize=11)
        ax.grid(alpha=0.3)
        # deduplicate legend
        handles, labels_ = ax.get_legend_handles_labels()
        by_label = dict(zip(labels_, handles))
        ax.legend(by_label.values(), by_label.keys(), fontsize=8, markerscale=1.5)

    fig.suptitle(f"Context variable cross-plots – Cluster {C1} vs {C2}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    savefig("ctx_2d_scatter.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 14d. CONTEXT – ALL-VARIABLES DIVERGING BAR (sorted by |C1-C2| difference)
# ─────────────────────────────────────────────────────────────────────────────
print("[14d] Context – diverging sorted bar …")

all_ctx_avail = [col for col in ALL_STATIC_COLS
                 if col in ctx[C1].columns and col in ctx[C2].columns]

if all_ctx_avail:
    # normalise each variable to its combined [0,1] range for comparability
    def _norm_combined(col):
        a = ctx[C1][col].dropna().values
        b = ctx[C2][col].dropna().values
        combined = np.concatenate([a, b])
        mn, mx = combined.min(), combined.max()
        if mx == mn:
            return 0.5, 0.5
        return (a.mean() - mn) / (mx - mn), (b.mean() - mn) / (mx - mn)

    rows = []
    for col in all_ctx_avail:
        n1, n2 = _norm_combined(col)
        rows.append({
            "col": col,
            "label": _col_display(col),
            "c1": n1,
            "c2": n2,
            "diff": n1 - n2,
        })
    div_df = pd.DataFrame(rows).sort_values("diff")

    fig, axes = plt.subplots(1, 2, figsize=(16, max(6, len(div_df) * 0.45 + 2)))

    # A – diverging bars (C1 - C2, normalised)
    y = np.arange(len(div_df))
    colours_div = [PAL[C1] if d >= 0 else PAL[C2] for d in div_df["diff"]]
    axes[0].barh(y, div_df["diff"], color=colours_div, alpha=0.82, edgecolor="white")
    axes[0].axvline(0, color="black", lw=1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(div_df["label"], fontsize=8)
    axes[0].set_xlabel("Normalised difference (C1 − C2)")
    axes[0].set_title("Sorted diverging bars\n(normalised to [0,1])", fontsize=11)
    pos_patch = Patch(facecolor=PAL[C1], label=f"{LABELS[C1]} higher")
    neg_patch = Patch(facecolor=PAL[C2], label=f"{LABELS[C2]} higher")
    axes[0].legend(handles=[pos_patch, neg_patch], fontsize=9, loc="lower right")
    axes[0].grid(axis="x", alpha=0.3)

    # B – dot-plot: C1 and C2 normalised means, one dot per variable
    axes[1].scatter(div_df["c1"], y, color=PAL[C1], s=60, zorder=3, label=LABELS[C1])
    axes[1].scatter(div_df["c2"], y, color=PAL[C2], s=60, zorder=3, label=LABELS[C2])
    for i, row in div_df.reset_index(drop=True).iterrows():
        axes[1].plot([row["c1"], row["c2"]], [i, i], color="grey",
                     lw=1, alpha=0.5, zorder=2)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(div_df["label"], fontsize=8)
    axes[1].set_xlabel("Normalised mean value [0,1]")
    axes[1].set_title("Dot-plot: C1 vs C2\n(normalised to [0,1])", fontsize=11)
    axes[1].legend(fontsize=9, loc="lower right")
    axes[1].set_xlim(-0.05, 1.05)
    axes[1].grid(axis="x", alpha=0.3)

    fig.suptitle(f"Context variable comparison – Cluster {C1} vs {C2}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    savefig("ctx_diverging.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 14e. CONTEXT – CORRELATION MATRICES (per cluster, side-by-side)
# ─────────────────────────────────────────────────────────────────────────────
print("[14e] Context – correlation matrices …")

if len(all_ctx_avail) >= 3:
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    short = [_col_display(c).replace(" ", "\n") for c in all_ctx_avail]

    corr_data = {}
    for c in (C1, C2):
        corr_data[c] = ctx[c][all_ctx_avail].corr()

    diff_corr = corr_data[C1] - corr_data[C2]
    vmax_diff = np.abs(diff_corr.values).max()

    for ax, (c, title, cmap, vcenter, vlim) in zip(axes, [
        (C1,   LABELS[C1],              "coolwarm",  0,    (-1, 1)),
        (C2,   LABELS[C2],              "coolwarm",  0,    (-1, 1)),
        (None, f"Δ corr  (C{C1}−C{C2})", "RdBu_r",   0,    (-vmax_diff, vmax_diff)),
    ]):
        mat = corr_data[c].values if c is not None else diff_corr.values
        im = ax.imshow(mat, cmap=cmap, vmin=vlim[0], vmax=vlim[1], aspect="auto")
        ax.set_xticks(range(len(all_ctx_avail)))
        ax.set_yticks(range(len(all_ctx_avail)))
        ax.set_xticklabels(short, fontsize=6.5, rotation=45, ha="right")
        ax.set_yticklabels(short, fontsize=6.5)
        ax.set_title(title, fontsize=11, fontweight="bold",
                     color=PAL[c] if c is not None else "black")
        plt.colorbar(im, ax=ax, shrink=0.75, label="Pearson r" if c else "Δ r")
        # annotate values
        for i in range(len(all_ctx_avail)):
            for j in range(len(all_ctx_avail)):
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                        fontsize=5.5, color="white" if abs(mat[i,j]) > 0.5 else "black")

    fig.suptitle(f"Context variable correlations – Cluster {C1} vs {C2}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    savefig("ctx_correlations.png", fig)

# ─────────────────────────────────────────────────────────────────────────────
# 14f. CONTEXT – GEOGRAPHIC CHOROPLETHS (income brackets, urbanization, vintage)
#       3 panels per variable: C1 | C2 | C1 − C2 difference
#       Requires geopandas + municipalities_map.shp
# ─────────────────────────────────────────────────────────────────────────────
print("[14f] Context – geographic choropleths …")

mun_shp_ctx = os.path.join(DATA_DIR, "municipalities_map.shp")
_geo_ctx_ok = has_loc and os.path.exists(mun_shp_ctx)

if _geo_ctx_ok:
    try:
        import geopandas as gpd

        # ── load and dissolve to provinces once ─────────────────────────────
        _mun = gpd.read_file(mun_shp_ctx, encoding="utf-8")
        _mun = _mun.rename(columns={"PRO_COM_T": "istat"})[["istat", "geometry"]].to_crs("EPSG:4326")
        _mun["prov"] = _mun["istat"].str[:3]
        _prov_polys = _mun.dissolve(by="prov", as_index=False)[["prov", "geometry"]]
        _italy_outline = gpd.GeoDataFrame(geometry=[_mun.unary_union], crs="EPSG:4326")

        # ── build a per-cluster GeoDataFrame with context variables ──────────
        _pod_ctx_gdfs = {}
        for c in (C1, C2):
            if c not in latlon:
                continue
            ll = latlon[c].dropna()
            ctx_c = ctx[c].copy()
            ctx_c.index = ctx_c.index.astype(str)
            ll.index = ll.index.astype(str)
            merged_ctx = ll.join(ctx_c, how="inner")
            gdf = gpd.GeoDataFrame(
                merged_ctx.reset_index().rename(columns={"index": "pod"}),
                geometry=gpd.points_from_xy(merged_ctx["lon"], merged_ctx["lat"]),
                crs="EPSG:4326",
            )
            _pod_ctx_gdfs[c] = gdf

        def _province_mean(gdf, col):
            """Spatial-join points → provinces, return n_pods-weighted mean per prov."""
            joined = gpd.sjoin(
                gdf[["pod", col, "geometry"]].dropna(subset=[col]),
                _prov_polys[["prov", "geometry"]],
                how="left", predicate="within",
            ).dropna(subset=["prov"])
            agg = (
                joined.groupby("prov")
                .agg(n_pods=("pod", "count"), mean_val=(col, "mean"))
                .reset_index()
            )
            return _prov_polys.merge(agg, on="prov", how="left")

        def _plot_ctx_choropleth(col, var_label, cmap_name, scale=1.0):
            """3-panel choropleth: C1 | C2 | difference.  Returns figure."""
            prov_c = {}
            for c in (C1, C2):
                if c not in _pod_ctx_gdfs or col not in _pod_ctx_gdfs[c].columns:
                    continue
                prov_c[c] = _province_mean(_pod_ctx_gdfs[c], col)

            if len(prov_c) < 2:
                print(f"    Skipping {col}: missing data for one cluster")
                return None

            # shared colour scale from valid data
            all_vals = np.concatenate([
                prov_c[c]["mean_val"].dropna().values * scale for c in (C1, C2)
            ])
            if len(all_vals) == 0:
                return None
            vmin_c = np.nanpercentile(all_vals, 2)
            vmax_c = np.nanpercentile(all_vals, 98)

            fig_c, axes_c = plt.subplots(1, 3, figsize=(21, 10))
            for ax, c, title_c, cmap_c in [
                (axes_c[0], C1,   LABELS[C1],              cmap_name),
                (axes_c[1], C2,   LABELS[C2],              cmap_name),
                (axes_c[2], None, f"Δ = C{C1} − C{C2}",   "RdBu_r"),
            ]:
                _italy_outline.plot(ax=ax, facecolor="#f0f0f0",
                                    edgecolor="#aaaaaa", linewidth=0.3, zorder=0)

                if c is None:
                    # difference map
                    merged_diff = prov_c[C1].merge(
                        prov_c[C2][["prov", "mean_val"]],
                        on="prov", how="outer", suffixes=("_c1", "_c2"),
                    )
                    merged_diff["diff_val"] = (
                        merged_diff["mean_val_c1"].fillna(0) * scale
                        - merged_diff["mean_val_c2"].fillna(0) * scale
                    )
                    diff_gdf = gpd.GeoDataFrame(
                        _prov_polys.merge(merged_diff[["prov", "diff_val"]], on="prov", how="left"),
                        geometry="geometry", crs="EPSG:4326",
                    )
                    dv = np.abs(diff_gdf["diff_val"].dropna()).max()
                    dv = dv if dv > 0 else 1.0
                    diff_gdf[diff_gdf["diff_val"].isna()].plot(
                        ax=ax, facecolor="#e8e8e8", edgecolor="#cccccc", linewidth=0.3, zorder=1
                    )
                    diff_gdf.dropna(subset=["diff_val"]).plot(
                        column="diff_val", ax=ax, cmap="RdBu_r",
                        vmin=-dv, vmax=dv,
                        edgecolor="#888888", linewidth=0.2, legend=False, zorder=2,
                    )
                    sm = plt.cm.ScalarMappable(
                        cmap="RdBu_r",
                        norm=plt.Normalize(vmin=-dv, vmax=dv),
                    )
                    sm.set_array([])
                    fig_c.colorbar(sm, ax=ax, shrink=0.55, label=var_label)
                    ax.set_title(title_c, fontsize=12, fontweight="bold")
                else:
                    prov_c[c][prov_c[c]["mean_val"].isna()].plot(
                        ax=ax, facecolor="#e8e8e8", edgecolor="#cccccc", linewidth=0.3, zorder=1
                    )
                    sub_plot = prov_c[c].copy()
                    sub_plot["mean_val"] = sub_plot["mean_val"] * scale
                    sub_plot.dropna(subset=["mean_val"]).plot(
                        column="mean_val", ax=ax, cmap=cmap_c,
                        vmin=vmin_c, vmax=vmax_c,
                        edgecolor="#888888", linewidth=0.2, legend=False, zorder=2,
                    )
                    sm = plt.cm.ScalarMappable(
                        cmap=cmap_c,
                        norm=plt.Normalize(vmin=vmin_c, vmax=vmax_c),
                    )
                    sm.set_array([])
                    fig_c.colorbar(sm, ax=ax, shrink=0.55, label=var_label)
                    ax.set_title(title_c, fontsize=12, fontweight="bold",
                                 color=PAL[c])

                ax.set_xlim(6.5, 18.5); ax.set_ylim(36.0, 47.2)
                ax.set_xlabel("Longitude"); ax.grid(alpha=0.2)
                if ax is axes_c[0]:
                    ax.set_ylabel("Latitude")

            fig_c.suptitle(
                f"{var_label} per province – Cluster {C1} vs {C2}",
                fontsize=13, fontweight="bold",
            )
            plt.tight_layout()
            return fig_c

        # ── income brackets (one figure per bracket) ─────────────────────────
        INC_CMAPS = ["Blues", "Purples", "Greens", "Oranges", "YlOrBr", "Reds", "PuRd"]
        for col, lab, cmap_n in zip(inc_avail, INCOME_LABELS[:len(inc_avail)], INC_CMAPS):
            if col not in (list(_pod_ctx_gdfs.get(C1, pd.DataFrame()).columns) +
                           list(_pod_ctx_gdfs.get(C2, pd.DataFrame()).columns)):
                continue
            fig_map = _plot_ctx_choropleth(col, f"Income {lab} (%)", cmap_n, scale=100)
            if fig_map is not None:
                fname = f"ctx_map_income_{lab.replace('–', '-').replace('<', 'lt').replace('>', 'gt')}.png"
                savefig(fname, fig_map)

        # ── urbanization ────────────────────────────────────────────────────
        if "urbanization" in all_ctx_avail:
            fig_map = _plot_ctx_choropleth("urbanization", "Urbanization (GHS)", "YlOrBr")
            if fig_map is not None:
                savefig("ctx_map_urbanization.png", fig_map)

        # ── building vintage ────────────────────────────────────────────────
        if "vintage_mean" in all_ctx_avail:
            fig_map = _plot_ctx_choropleth("vintage_mean", "Building vintage (mean epoch)", "plasma")
            if fig_map is not None:
                savefig("ctx_map_vintage.png", fig_map)

        # ── GVI index ────────────────────────────────────────────────────────
        if "GVI_mean" in all_ctx_avail:
            fig_map = _plot_ctx_choropleth("GVI_mean", "GVI index", "YlGn")
            if fig_map is not None:
                savefig("ctx_map_gvi.png", fig_map)

        # ── AC ownership ─────────────────────────────────────────────────────
        if "AC_ownership" in all_ctx_avail:
            fig_map = _plot_ctx_choropleth("AC_ownership", "AC ownership (fraction)", "OrRd", scale=100)
            if fig_map is not None:
                savefig("ctx_map_ac_ownership.png", fig_map)

    except ImportError:
        print("  geopandas not available – skipping geographic context maps")
    except Exception as exc:
        import traceback
        print(f"  Geographic context maps failed: {exc}")
        traceback.print_exc()
else:
    if not has_loc:
        print("  No lat/lon data – skipping geographic context maps")
    else:
        print(f"  {mun_shp_ctx} not found – skipping geographic context maps")

# ─────────────────────────────────────────────────────────────────────────────
# 15. LOCATION – SCATTER MAP
# ─────────────────────────────────────────────────────────────────────────────
print("[15] Location – scatter map …")

if has_loc:
    try:
        import geopandas as gpd
        from shapely.geometry import Point

        world_url = (
            "https://naciscdn.org/naturalearth/110m/cultural/"
            "ne_110m_admin_0_countries.zip"
        )
        try:
            world = gpd.read_file(world_url)
            italy  = world[world.NAME == "Italy"]
            geo_ok = True
        except Exception:
            geo_ok = False

        fig, axes = plt.subplots(1, 2, figsize=(16, 12))

        for ax in axes:
            if geo_ok:
                italy.boundary.plot(ax=ax, linewidth=1.2, edgecolor="black", zorder=1)
            ax.set_xlim(6.5, 18.5)
            ax.set_ylim(36.0, 47.2)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            ax.grid(alpha=0.25)

        # Panel A – scatter
        for c in (C1, C2):
            if c in latlon:
                ll = latlon[c]
                axes[0].scatter(ll["lon"], ll["lat"], c=PAL[c], s=12, alpha=0.4,
                                label=LABELS[c], zorder=2)
        axes[0].set_title("POD scatter", fontsize=11)
        axes[0].legend(fontsize=10, markerscale=2)

        # Panel B – KDE contours
        for c in (C1, C2):
            if c in latlon and len(latlon[c]) >= 10:
                ll = latlon[c].dropna()
                try:
                    kde = gaussian_kde(ll[["lon", "lat"]].values.T)
                    xg = np.linspace(6.5, 18.5, 120)
                    yg = np.linspace(36.0, 47.2, 120)
                    XX, YY = np.meshgrid(xg, yg)
                    ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
                    axes[1].contourf(XX, YY, ZZ, levels=8,
                                     colors=[PAL[c]] * 9, alpha=0.18)
                    axes[1].contour(XX, YY, ZZ, levels=5, colors=PAL[c],
                                    linewidths=1.2, alpha=0.7)
                except Exception:
                    axes[1].scatter(ll["lon"], ll["lat"], c=PAL[c], s=8, alpha=0.3,
                                    label=LABELS[c], zorder=2)
        axes[1].set_title("KDE density contours", fontsize=11)
        handles = [Patch(facecolor=PAL[c], label=LABELS[c]) for c in (C1, C2) if c in latlon]
        axes[1].legend(handles=handles, fontsize=10)

        fig.suptitle(f"POD locations – Cluster {C1} vs {C2}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        savefig("map_scatter.png", fig)

    except ImportError:
        print("  geopandas not available – skipping location maps")
else:
    print("  No lat/lon data – skipping location maps")

# ─────────────────────────────────────────────────────────────────────────────
# 16. LOCATION – PROVINCE CHOROPLETH
# ─────────────────────────────────────────────────────────────────────────────
print("[16] Location – province choropleth …")

if has_loc:
    mun_shp = os.path.join(DATA_DIR, "municipalities_map.shp")
    if os.path.exists(mun_shp):
        try:
            import geopandas as gpd
            from shapely.geometry import Point

            mun = gpd.read_file(mun_shp, encoding="utf-8")
            mun = mun.rename(columns={"PRO_COM_T": "istat"})[["istat", "geometry"]].to_crs("EPSG:4326")
            mun["prov"] = mun["istat"].str[:3]
            province_polys = mun.dissolve(by="prov", as_index=False)[["prov", "geometry"]]

            # Build a GeoDataFrame for each cluster's PODs
            pod_gdfs = {}
            for c in (C1, C2):
                if c not in latlon:
                    continue
                ll = latlon[c].dropna()
                gdf = gpd.GeoDataFrame(
                    ll.reset_index(),
                    geometry=gpd.points_from_xy(ll["lon"], ll["lat"]),
                    crs="EPSG:4326",
                )
                pod_gdfs[c] = gdf

            # Pre-compute POD counts for both clusters to determine a shared colour scale
            _prov_plots = {}
            for c in (C1, C2):
                if c not in pod_gdfs:
                    continue
                _joined = gpd.sjoin(pod_gdfs[c], province_polys[["prov", "geometry"]],
                                    how="left", predicate="within")
                _pcounts = (
                    _joined.dropna(subset=["prov"])
                    .groupby("prov").size().reset_index(name="n_pods")
                )
                _prov_plots[c] = province_polys.merge(_pcounts, on="prov", how="left")

            _all_pod_counts = np.concatenate([
                _prov_plots[c]["n_pods"].dropna().values for c in _prov_plots
            ]) if _prov_plots else np.array([1])
            _vmax_shared = float(_all_pod_counts.max()) if len(_all_pod_counts) > 0 else 1.0

            fig, axes = plt.subplots(1, 2, figsize=(16, 12))

            _italy_boundary = mun.dissolve()

            for ax, c in zip(axes, (C1, C2)):
                if c not in _prov_plots:
                    ax.set_visible(False)
                    continue

                prov_plot = _prov_plots[c]
                cmap_c = "Blues" if c == C1 else "Reds"

                # Italy outline
                _italy_boundary.boundary.plot(ax=ax, linewidth=0.4,
                                              edgecolor="#aaaaaa", zorder=0)
                # Province fill – shared scale
                prov_plot[prov_plot["n_pods"].isna()].plot(
                    ax=ax, facecolor="#e8e8e8", edgecolor="#cccccc", linewidth=0.3, zorder=1
                )
                prov_plot.dropna(subset=["n_pods"]).plot(
                    column="n_pods", ax=ax,
                    cmap=cmap_c,
                    vmin=0, vmax=_vmax_shared,
                    edgecolor="#888888", linewidth=0.3,
                    legend=False,
                    zorder=2,
                )
                _sm = plt.cm.ScalarMappable(
                    cmap=cmap_c,
                    norm=plt.Normalize(vmin=0, vmax=_vmax_shared),
                )
                _sm.set_array([])
                fig.colorbar(_sm, ax=ax, label="# PODs", shrink=0.5)

                ax.set_xlim(6.5, 18.5)
                ax.set_ylim(36.0, 47.2)
                ax.set_title(LABELS[c], fontsize=12, fontweight="bold", color=PAL[c])
                ax.set_xlabel("Longitude")
                ax.set_ylabel("Latitude" if ax is axes[0] else "")
                ax.grid(alpha=0.2)

            fig.suptitle(f"POD density per province – Cluster {C1} vs {C2}",
                         fontsize=13, fontweight="bold")
            plt.tight_layout()
            savefig("map_province.png", fig)

        except Exception as exc:
            print(f"  Province map failed: {exc}")
    else:
        print(f"  {mun_shp} not found – skipping province map")

# ─────────────────────────────────────────────────────────────────────────────
# 22. SUMMARY TABLE – key statistics printed to text file
# ─────────────────────────────────────────────────────────────────────────────
print("[22] Writing summary statistics …")

summary_path = os.path.join(OUT_DIR, "summary_stats.txt")
with open(summary_path, "w") as f:
    f.write(f"=== Cluster {C1} vs Cluster {C2} – Summary Statistics ===\n\n")
    f.write(f"Period: {PERIOD}\n\n")

    for c in (C1, C2):
        f.write(f"{'─' * 50}\n")
        f.write(f"Cluster {c}  ({len(raw[c])} PODs)\n")
        f.write(f"{'─' * 50}\n")

        # Consumption
        v = daily[daily["cluster"] == c]["daily_kwh"].dropna()
        f.write(f"Consumption (daily total, kWh):\n")
        f.write(f"  mean={v.mean():.3f}  median={v.median():.3f}  std={v.std():.3f}\n")
        f.write(f"  p10={v.quantile(0.10):.3f}  p90={v.quantile(0.90):.3f}\n\n")

        # UTCI
        u = utci_all[utci_all["cluster"] == c]["UTCI"].dropna()
        f.write(f"UTCI (°C):\n")
        f.write(f"  mean={u.mean():.2f}  median={u.median():.2f}  std={u.std():.2f}\n")
        f.write(f"  p10={u.quantile(0.10):.2f}  p90={u.quantile(0.90):.2f}\n\n")

        # Contract type (fixed vs variable)
        if not ctx[c].empty and "price_var_monthly" in ctx[c].columns:
            _n_total = len(ctx[c])
            _n_var   = (ctx[c]["price_var_monthly"] > 0).sum()
            _n_fix   = _n_total - _n_var
            f.write(f"Contract type (fixed vs variable):\n")
            f.write(f"  Fixed:    {_n_fix} ({_n_fix / _n_total * 100:.1f} %)\n")
            f.write(f"  Variable: {_n_var} ({_n_var / _n_total * 100:.1f} %)\n\n")

        # Context vars
        if not ctx[c].empty:
            f.write("Context variables (means):\n")
            for col in ctx[c].columns:
                mu_ = ctx[c][col].mean()
                f.write(f"  {col}: {mu_:.4f}\n")
        f.write("\n")

print(f"  → {summary_path}")

print(f"\nAll plots saved to: {OUT_DIR}")
print("Done.")
