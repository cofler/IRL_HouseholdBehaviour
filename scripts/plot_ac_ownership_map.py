"""
plot_ac_ownership_map.py

Plots two side-by-side maps at two geographic resolutions:
  left  – smart meter coverage (number of pods per unit)
  right – AC ownership rate (% of pods with air conditioning)

  maps/province/ac_ownership.png  – province-level choropleth
  maps/detail/ac_ownership.png    – CAP for multi-CAP municipalities, ISTAT otherwise

AC ownership is read from data/ac_ownership_2021.csv produced by compute_ac_ownership.py.
Coverage is derived from the context variables (all pods, independent of AC detection).

Usage (run from repo root):
    python plot_ac_ownership_map.py
    python plot_ac_ownership_map.py --year 2021 --data-dir data/ --outdir plots/ac/
    python plot_ac_ownership_map.py --year 2023  # uses May-Jul; ac-file and cluster-period auto-derived
    python plot_ac_ownership_map.py --ac-file data/ac_ownership_2021.csv
"""

import argparse
import os
import sys
import warnings

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from context_variable_maps import (
    build_geo_layer,
    load_full_municipalities,
    load_multi_cap_set,
    _add_colorbar,
)
from context_variables_preprocessing import context_variables_preprocessing
from figure_style import apply_base_style, set_panel_scale, fontsizes, GRID_ALPHA, DPI

warnings.filterwarnings('ignore')

apply_base_style()

CMAP_AC  = 'YlOrRd'
CMAP_COV = 'Blues'

# Both map figures are 20" wide; anchor all text to that width.
_MAP_FIG_W = 20
_MAP_FS = fontsizes(_MAP_FIG_W)


# ---------------------------------------------------------------------------
# Load has_ac from pre-computed CSV
# ---------------------------------------------------------------------------

def load_ac_ownership(ac_file: str) -> pd.Series:
    """
    Load has_ac ("true"/"false") from data/ac_ownership_2021.csv.

    Returns
    -------
    pd.Series indexed by pod (str), values "true" | "false"
    """
    if not os.path.exists(ac_file):
        raise FileNotFoundError(
            f"AC ownership file not found: {ac_file}\n"
            "Run scripts/compute_ac_ownership.py first."
        )
    df = pd.read_csv(ac_file, index_col=0)
    df.index = df.index.astype(str)
    df['has_ac'] = df['has_ac'].astype(str).str.lower()
    combined = df['has_ac']
    n_ac = (combined == 'true').sum()
    print(f"[1/5] {len(combined):,} pods — "
          f"{n_ac:,} with AC ({n_ac / len(combined) * 100:.1f}% overall)")
    return combined


# ---------------------------------------------------------------------------
# AC penetration per geographic unit (CAP or ISTAT)
# ---------------------------------------------------------------------------

def compute_ac_per_geo_unit(
    pod_ac: pd.Series,
    ctx_df: pd.DataFrame,
    multi_cap_set: set,
) -> pd.DataFrame:
    """
    Compute AC penetration rate per geographic unit at the highest available resolution:
    CAP (postal code) for multi-CAP municipalities, ISTAT (municipality) otherwise.

    Parameters
    ----------
    pod_ac        : Series indexed by pod (str), values "true"/"false"
    ctx_df        : DataFrame with columns pod, CAP, istat
    multi_cap_set : set of CAP codes belonging to municipalities with multiple CAPs

    Returns
    -------
    DataFrame with columns: geo_key, geo_type ("cap"|"istat"), n_pods, ac_pct (0-100)
    """
    ctx = ctx_df[['pod', 'CAP', 'istat']].copy()
    ctx['pod']   = ctx['pod'].astype(str)
    ctx['CAP']   = ctx['CAP'].astype(str)
    ctx['istat'] = ctx['istat'].astype(str)

    merged = ctx.merge(pod_ac.rename('has_ac'), left_on='pod', right_index=True, how='inner')
    merged['ac_num'] = (merged['has_ac'] == 'true').astype(float)

    is_multi  = merged['CAP'].isin(multi_cap_set)
    df_multi  = merged[is_multi]
    df_single = merged[~is_multi]

    def _agg(df, key_col, geo_type):
        g = df.groupby(key_col).agg(
            n_pods=('pod',   'count'),
            ac_pct=('ac_num', 'mean'),
        ).reset_index()
        g['ac_pct']   = g['ac_pct'] * 100   # fraction → percentage
        g['geo_key']  = (g[key_col].astype(str).str.zfill(6)
                         if geo_type == 'istat' else g[key_col].astype(str))
        g['geo_type'] = geo_type
        return g[['geo_key', 'geo_type', 'n_pods', 'ac_pct']]

    return pd.concat(
        [_agg(df_multi, 'CAP', 'cap'), _agg(df_single, 'istat', 'istat')],
        ignore_index=True,
    )


# ---------------------------------------------------------------------------
# Province-level aggregation (n_pods-weighted mean of CAP/ISTAT units)
# ---------------------------------------------------------------------------

def build_province_ac(
    mun_full: gpd.GeoDataFrame,
    plot_gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """
    Build province polygons with n_pods-weighted mean AC penetration from CAP/ISTAT units.
    All Italian provinces are returned; those without data get NaN.
    """
    mun = mun_full.copy()
    mun['prov'] = mun['istat'].str[:3]
    prov_polys  = mun.dissolve(by='prov', as_index=False)[['prov', 'geometry']]

    # Assign each CAP/ISTAT unit to a province via centroid spatial join
    units = plot_gdf[['geo_key', 'n_pods', 'ac_pct', 'geometry']].copy()
    units = units.set_geometry(units.geometry.centroid)

    joined = gpd.sjoin(
        units,
        prov_polys[['prov', 'geometry']],
        how='left', predicate='within',
    )

    prov_rows = []
    for prov, grp in joined.dropna(subset=['prov']).groupby('prov'):
        w    = grp['n_pods']
        v    = grp['ac_pct']
        if (int(w.sum())) < 10:
            continue
        mask = v.notna() & (w > 0)
        ac_w = float(np.average(v[mask], weights=w[mask])) if mask.sum() > 0 else np.nan
        prov_rows.append({'prov': prov, 'n_pods': int(w.sum()), 'ac_pct': ac_w})

    prov_df = pd.DataFrame(prov_rows)
    return gpd.GeoDataFrame(
        prov_polys.merge(prov_df, on='prov', how='left'),
        geometry='geometry', crs='EPSG:4326',
    )


# ---------------------------------------------------------------------------
# Coverage (n_pods per geographic unit, from cluster CSV pod lists)
# ---------------------------------------------------------------------------

def load_cluster_pods(data_dir: str, period: str) -> set:
    """
    Return the set of pod IDs present in all cluster_*_{period}_ac_ctx.csv files.
    Files have a 2-row MultiIndex header; we read only the index column (pod IDs).
    """
    import glob as _glob
    files = _glob.glob(os.path.join(data_dir, f"cluster_*_{period}_ac_ctx.csv"))
    if not files:
        raise FileNotFoundError(
            f"No cluster ctx files found for period {period} in {data_dir}\n"
            "Run scripts/smartmeter_clustering.py first."
        )
    pod_ids: set = set()
    for f in sorted(files):
        # skip the 2-row MultiIndex header; read only the index (pod ID) column
        idx = pd.read_csv(f, skiprows=2, usecols=[0], header=None)[0].astype(str)
        pod_ids.update(idx)
    print(f"      {len(pod_ids):,} clustered pods from {len(files)} files (period: {period})")
    return pod_ids


def compute_coverage_per_geo_unit(
    ctx_df: pd.DataFrame,
    multi_cap_set: set,
    pod_filter: set = None,
) -> pd.DataFrame:
    """
    Count distinct pods per geographic unit (same CAP/ISTAT resolution logic as AC).
    If pod_filter is given, only those pods are counted (e.g. clustered pods).
    Returns DataFrame with columns: geo_key, geo_type, n_pods.
    """
    ctx = ctx_df[['pod', 'CAP', 'istat']].copy()
    ctx['pod']   = ctx['pod'].astype(str)
    ctx['CAP']   = ctx['CAP'].astype(str)
    ctx['istat'] = ctx['istat'].astype(str)
    ctx = ctx.drop_duplicates('pod')
    if pod_filter is not None:
        ctx = ctx[ctx['pod'].isin(pod_filter)]

    is_multi  = ctx['CAP'].isin(multi_cap_set)

    def _agg(df, key_col, geo_type):
        g = df.groupby(key_col).agg(n_pods=('pod', 'count')).reset_index()
        g['geo_key']  = (g[key_col].astype(str).str.zfill(6)
                         if geo_type == 'istat' else g[key_col].astype(str))
        g['geo_type'] = geo_type
        return g[['geo_key', 'geo_type', 'n_pods']]

    return pd.concat(
        [_agg(ctx[is_multi], 'CAP', 'cap'), _agg(ctx[~is_multi], 'istat', 'istat')],
        ignore_index=True,
    )


def build_province_coverage(
    mun_full: gpd.GeoDataFrame,
    cov_gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Province polygons with total pod count (sum over CAP/ISTAT units)."""
    mun = mun_full.copy()
    mun['prov'] = mun['istat'].str[:3]
    prov_polys  = mun.dissolve(by='prov', as_index=False)[['prov', 'geometry']]

    units = cov_gdf[['geo_key', 'n_pods', 'geometry']].copy()
    units = units.set_geometry(units.geometry.centroid)

    joined = gpd.sjoin(
        units,
        prov_polys[['prov', 'geometry']],
        how='left', predicate='within',
    )

    prov_rows = [
        {'prov': prov, 'n_pods': int(grp['n_pods'].sum())}
        for prov, grp in joined.dropna(subset=['prov']).groupby('prov')
    ]
    prov_df = pd.DataFrame(prov_rows)
    prov_df = prov_df[prov_df.n_pods > 10]
    return gpd.GeoDataFrame(
        prov_polys.merge(prov_df, on='prov', how='left'),
        geometry='geometry', crs='EPSG:4326',
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_NORM_AC = mcolors.Normalize(vmin=0, vmax=100)


def _draw_map(gdf, col, cmap, norm, italy_gdf, ax, missing_color='#e8e8e8', edge=True):
    italy_gdf.plot(ax=ax, facecolor='#f0f0f0', edgecolor='#999999', linewidth=0.4, zorder=0)
    kw = dict(column=col, ax=ax, cmap=cmap, norm=norm, legend=False, zorder=1)
    if edge:
        kw.update(edgecolor='#aaaaaa', linewidth=0.3,
                  missing_kwds={'color': missing_color, 'edgecolor': '#aaaaaa', 'linewidth': 0.3})
    else:
        kw.update(edgecolor='none', linewidth=0)
    gdf.plot(**kw)


def _finalize_ax(fig, ax, cmap, norm, cbar_label, title, period, is_freq=False):
    _add_colorbar(fig, ax, cmap, norm, cbar_label, is_freq=is_freq,
                  label_fs=_MAP_FS['label'])
    ax.set_title(f'{title}\n(Year: {period})', fontsize=_MAP_FS['title'],
                 fontweight='bold', pad=8)
    ax.set_xlim(6.5, 18.5)
    ax.set_ylim(36.0, 47.2)
    ax.grid(alpha=GRID_ALPHA, linewidth=0.4)


def plot_province(prov_gdf, italy_gdf, period, outdir):
    # Both panels are built from the SAME province layer (prov_gdf), so the covered
    # area (the non-grey provinces) is identical by construction: the left panel colours
    # the number of consumers used for the AC estimate, the right colours the AC rate.
    n_pods_vals = prov_gdf['n_pods'].dropna()
    norm_cov = mcolors.LogNorm(vmin=max(n_pods_vals.min(), 1), vmax=n_pods_vals.max())

    set_panel_scale(_MAP_FIG_W)
    fig, (ax_cov, ax_ac) = plt.subplots(1, 2, figsize=(20, 13))

    _draw_map(prov_gdf, 'n_pods', CMAP_COV, norm_cov, italy_gdf, ax_cov, edge=True)
    _finalize_ax(fig, ax_cov, CMAP_COV, norm_cov, 'Consumers used (pods)',
                 'Coverage – Consumers per province', period, is_freq=False)

    _draw_map(prov_gdf, 'ac_pct', CMAP_AC, _NORM_AC, italy_gdf, ax_ac, edge=True)
    _finalize_ax(fig, ax_ac, CMAP_AC, _NORM_AC, 'AC ownership (%)',
                 'AC ownership – Province average', period, is_freq=True)

    plt.tight_layout()
    os.makedirs(os.path.join(outdir, 'province'), exist_ok=True)
    fpath = os.path.join(outdir, 'province', f"ac_ownership_{period}.png")
    plt.savefig(fpath, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {fpath}")


def plot_detail(plot_gdf, cov_gdf, italy_gdf, period, outdir):
    n_pods_vals = cov_gdf['n_pods'].dropna()
    norm_cov = mcolors.LogNorm(vmin=max(n_pods_vals.min(), 1), vmax=n_pods_vals.max())

    set_panel_scale(_MAP_FIG_W)
    fig, (ax_cov, ax_ac) = plt.subplots(1, 2, figsize=(20, 13))

    _draw_map(cov_gdf, 'n_pods', CMAP_COV, norm_cov, italy_gdf, ax_cov, edge=False)
    _finalize_ax(fig, ax_cov, CMAP_COV, norm_cov, 'Smart meter pods',
                 'Coverage – CAP / municipality', period, is_freq=False)

    _draw_map(plot_gdf, 'ac_pct', CMAP_AC, _NORM_AC, italy_gdf, ax_ac, edge=False)
    _finalize_ax(fig, ax_ac, CMAP_AC, _NORM_AC, 'AC ownership (%)',
                 'AC ownership – CAP / municipality', period, is_freq=True)

    plt.tight_layout()
    os.makedirs(os.path.join(outdir, 'detail'), exist_ok=True)
    fpath = os.path.join(outdir, 'detail', f"ac_ownership_{period}.png")
    plt.savefig(fpath, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {fpath}")


# ---------------------------------------------------------------------------
# Per-province consumer counts (the n used to produce the province AC estimate)
# ---------------------------------------------------------------------------

def write_province_counts(prov_gdf: gpd.GeoDataFrame, period: str, outdir: str) -> None:
    """
    Persist the per-province number of consumers (pods) that fed the AC estimate,
    alongside the province-level AC ownership rate.

    prov_gdf is the output of build_province_ac(): one row per Italian province with
    n_pods (consumers used) and n_pods-weighted ac_pct. Provinces without an AC
    estimate (no matched pods) are dropped. The 'prov' code is the 3-digit ISTAT
    province code (first 3 digits of the municipality code).

    Writes plots/ac/province/province_consumer_counts_{period}.csv with columns:
        prov, n_consumers, n_with_ac, ac_pct
    """
    df = prov_gdf[['prov', 'n_pods', 'ac_pct']].copy()
    df = df.dropna(subset=['ac_pct'])  # keep only provinces with an AC estimate
    df = df.rename(columns={'n_pods': 'n_consumers'})
    df['n_consumers'] = df['n_consumers'].astype(int)
    df['n_with_ac']   = (df['n_consumers'] * df['ac_pct'] / 100).round().astype(int)
    df['ac_pct']      = df['ac_pct'].round(2)
    df = df[['prov', 'n_consumers', 'n_with_ac', 'ac_pct']].sort_values('prov')

    os.makedirs(os.path.join(outdir, 'province'), exist_ok=True)
    fpath = os.path.join(outdir, 'province', f"province_consumer_counts_{period}.csv")
    df.to_csv(fpath, index=False)
    print(f"  Saved → {fpath}  "
          f"({len(df)} provinces, {int(df['n_consumers'].sum()):,} consumers)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


parser = argparse.ArgumentParser(
    description='Map AC ownership rates at CAP/municipality and province resolution.'
)
parser.add_argument(
    '--ac-file', type=str, default=None,
    help='Pre-computed AC ownership CSV (default: <data-dir>/ac_ownership_<year>.csv)',
)
parser.add_argument(
    '--year', type=int, default=2021,
    help='Year for context variables and income geography data (default: 2021)',
)
parser.add_argument(
    '--data-dir', type=str, default='data/',
    help='Path to data directory containing shapefiles (default: data/)',
)
parser.add_argument(
    '--outdir', type=str, default='plots/ac/',
    help='Root output directory; province/ and detail/ sub-dirs are created (default: plots/ac/)',
)
parser.add_argument(
    '--cluster-period', type=str, default=None,
    help='Period tag for cluster_*_{period}_ctx.csv files (default: <year>07, i.e. July only)',
)
args = parser.parse_args()

data_dir = args.data_dir
outdir   = args.outdir
year     = args.year

if args.ac_file is None:
    args.ac_file = os.path.join(data_dir, f"ac_ownership_{year}.csv")
if args.cluster_period is None:
    args.cluster_period = f"{year}07"

print(f"\n=== AC Ownership Map  |  context year: {year} ===\n")

# 1. Load AC ownership from pre-computed CSV
pod_ac = load_ac_ownership(args.ac_file)

# 2. Load context variables (provides CAP, istat, lat, lon per pod)
print("\n[2/5] Loading context variables...")
ctx_df = context_variables_preprocessing(year=year)
ctx_df['pod'] = ctx_df['pod'].astype(str)
overlap = pod_ac.index.isin(ctx_df['pod'])
print(f"      {ctx_df['pod'].nunique():,} pods in context data  "
        f"({overlap.sum():,} / {len(pod_ac):,} AC pods matched)")

# Load cluster pod list for coverage map
print(f"\n      Loading cluster pods (period: {args.cluster_period}) ...")
cluster_pods = load_cluster_pods(data_dir, args.cluster_period)

# 3. Compute AC penetration and coverage per geographic unit
print("\n[3/5] Computing AC penetration and coverage per geographic unit...")
multi_cap_set = load_multi_cap_set(data_dir, year)
ac_geo  = compute_ac_per_geo_unit(pod_ac, ctx_df, multi_cap_set)
cov_geo = compute_coverage_per_geo_unit(ctx_df, multi_cap_set, pod_filter=cluster_pods)
n_cap   = (ac_geo.geo_type == 'cap').sum()
n_istat = (ac_geo.geo_type == 'istat').sum()
print(f"      AC: {len(ac_geo):,} geographic units  "
        f"({n_cap:,} CAP  ·  {n_istat:,} ISTAT)")
print(f"      AC penetration range: "
        f"{ac_geo['ac_pct'].min():.1f}% – {ac_geo['ac_pct'].max():.1f}%  "
        f"(median {ac_geo['ac_pct'].median():.1f}%)")
print(f"      Coverage: {len(cov_geo):,} geographic units  "
        f"({cov_geo['n_pods'].sum():,} total pods)")

# 4. Load polygons and build map layers
print("\n[4/5] Loading geographic polygons...")
# AC layer (only pods matched to AC detection)
istat_keys = set(ac_geo.loc[ac_geo.geo_type == 'istat', 'geo_key'])
cap_keys   = set(ac_geo.loc[ac_geo.geo_type == 'cap',  'geo_key'])
geo_layer  = build_geo_layer(data_dir, istat_keys, cap_keys)
plot_gdf   = gpd.GeoDataFrame(
    geo_layer.merge(ac_geo[['geo_key', 'n_pods', 'ac_pct']], on='geo_key', how='inner'),
    geometry='geometry', crs='EPSG:4326',
)

# Coverage layer (all context pods)
cov_istat_keys = set(cov_geo.loc[cov_geo.geo_type == 'istat', 'geo_key'])
cov_cap_keys   = set(cov_geo.loc[cov_geo.geo_type == 'cap',  'geo_key'])
cov_layer      = build_geo_layer(data_dir, cov_istat_keys, cov_cap_keys)
cov_gdf        = gpd.GeoDataFrame(
    cov_layer.merge(cov_geo[['geo_key', 'n_pods']], on='geo_key', how='inner'),
    geometry='geometry', crs='EPSG:4326',
)
print(f"      {len(plot_gdf):,} polygons with AC data  ·  "
        f"{len(cov_gdf):,} polygons with coverage data")

mun_full      = load_full_municipalities(data_dir)
italy_gdf     = gpd.GeoDataFrame(geometry=[mun_full.union_all()], crs='EPSG:4326')
prov_gdf      = build_province_ac(mun_full, plot_gdf)
n_shown = int(prov_gdf['n_pods'].notna().sum())
print(f"      {n_shown} / {len(prov_gdf)} provinces shown "
      f"(> 10 consumers; same set on both province panels)")

# 5. Plot + persist per-province consumer counts
print(f"\n[5/5] Plotting maps → {outdir}")
plot_province(prov_gdf, italy_gdf, str(year), outdir)
plot_detail(plot_gdf,  cov_gdf,    italy_gdf, str(year), outdir)
write_province_counts(prov_gdf, str(year), outdir)

print("\nDone.")
