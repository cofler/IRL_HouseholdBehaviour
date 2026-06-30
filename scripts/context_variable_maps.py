"""
context_variable_maps.py

Plots POD context variables on a map of Italy.  Two complementary maps are
produced for each variable, saved in separate sub-directories:

  maps/province/  – province-level choropleth (n_pods-weighted mean per province)
  maps/detail/    – precise CAP / ISTAT choropleth (raw values where data exist,
                    Italy outline as background for unsampled areas)

Geographic resolution follows the same logic as context_variables_preprocessing.py:
  - Municipalities with a single CAP  → ISTAT (municipality) polygon
  - Municipalities with multiple CAPs → CAP (zip code) polygon

Both maps share the same colormap and colour scale per variable so they are
directly comparable.  Frequency variables (freq_*) are shown in % (×100) on a
fixed 0–50 % scale so income brackets are directly comparable.

Usage (from repo root):
    python scripts/context_variable_maps.py
    python scripts/context_variable_maps.py --year 2021 --variables urbanization vintage_mean
    python scripts/context_variable_maps.py --variables freq_less_10k --outdir maps/ --cmap Blues
"""

import argparse
import os
import warnings

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_DIR = 'data/'

# Frequency variable base names (will be plotted on a fixed 0–100 % scale)
FREQ_VARS = {
    'freq_less_10k',
    'freq_10k_15k',
    'freq_15k_26k',
    'freq_26k_55k',
    'freq_55k_75k',
    'freq_75k_120k',
    'freq_more_120k',
}

VAR_LABELS = {
    'freq_less_10k':  'Income share <10k€ (%)',
    'freq_10k_15k':   'Income share 10–15k€ (%)',
    'freq_15k_26k':   'Income share 15–26k€ (%)',
    'freq_26k_55k':   'Income share 26–55k€ (%)',
    'freq_55k_75k':   'Income share 55–75k€ (%)',
    'freq_75k_120k':  'Income share 75–120k€ (%)',
    'freq_more_120k': 'Income share >120k€ (%)',
    'urbanization':   'Urbanization (GHS mean built surface)',
    'vintage_mean':   'Building vintage – mean epoch',
    'vintage_std':    'Building vintage – std epoch',
    'n_pods':         'Number of PODs',
}

DEFAULT_VARS = list(VAR_LABELS.keys())

# Per-variable colormaps
VAR_CMAPS = {
    # Income shares – all on the same warm sequential scale so brackets compare visually
    'freq_less_10k':  'YlOrRd',
    'freq_10k_15k':   'YlOrRd',
    'freq_15k_26k':   'YlOrRd',
    'freq_26k_55k':   'YlOrRd',
    'freq_55k_75k':   'YlOrRd',
    'freq_75k_120k':  'YlOrRd',
    'freq_more_120k': 'YlOrRd',
    # Built environment
    'urbanization':   'YlOrBr',   # yellow → brown, earthy tones for density
    # Building age – plasma is perceptually uniform; low value (1950) = dark purple, high (2015) = yellow
    'vintage_mean':   'plasma',
    'vintage_std':    'Oranges',  # spread in construction year
    # POD count – inferno: black/dark-purple (few) → orange → bright-yellow (many)
    'n_pods':         'inferno',
}

PROVINCE_ALPHA = 1.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _detect_col(df: pd.DataFrame, base: str, year: int):
    """Return the actual column name for a base variable, trying 'base' then 'base_{year}'."""
    if base in df.columns:
        return base
    suffixed = f"{base}_{year}"
    if suffixed in df.columns:
        return suffixed
    return None


def load_multi_cap_set(data_dir: str, year: int) -> set:
    """Return the set of CAP codes belonging to multiple-CAP municipalities."""
    path = os.path.join(data_dir, f"income_multiplecap_{year}.csv")
    mc = pd.read_csv(path, sep=",", dtype="str")
    return set(mc['CAP'].dropna().unique())


def aggregate_context(ctx_df: pd.DataFrame, multi_cap_caps: set, agg_cols: list) -> pd.DataFrame:
    """
    Split PODs into single-CAP (istat) and multi-CAP (CAP) groups and
    aggregate context variables per geographic unit.

    Context variables are identical for all PODs in the same geographic unit
    (they were assigned at the unit level during preprocessing), so we take
    the first value in each group.

    Returns a DataFrame with columns:
        geo_key   – istat code or CAP code
        geo_type  – 'istat' | 'cap'
        n_pods    – number of PODs in this unit
        <agg_cols>
    """
    ctx_df = ctx_df.copy()
    ctx_df['CAP']   = ctx_df['CAP'].astype(str)
    ctx_df['istat'] = ctx_df['istat'].astype(str)

    is_multi  = ctx_df['CAP'].isin(multi_cap_caps)
    df_multi  = ctx_df[is_multi].copy()
    df_single = ctx_df[~is_multi].copy()

    valid_cols = [c for c in agg_cols if c in ctx_df.columns]

    def _group(df, key_col, geo_type):
        grp = df.groupby(key_col, as_index=False).agg(
            n_pods=('pod', 'count'),
            **{c: (c, 'first') for c in valid_cols if c in df.columns}
        )
        grp['geo_key']  = grp[key_col]
        grp['geo_type'] = geo_type
        return grp

    multi_agg  = _group(df_multi,  'CAP',   'cap')
    single_agg = _group(df_single, 'istat', 'istat')

    return pd.concat([multi_agg, single_agg], ignore_index=True)


def build_geo_layer(data_dir: str, istat_keys: set, cap_keys: set) -> gpd.GeoDataFrame:
    """
    Load municipality (ISTAT) and zip-code (CAP) polygons for the given keys only.

    Returns a GeoDataFrame with columns: geo_key, geo_type, geometry  (EPSG:4326)
    """
    mun = gpd.read_file(os.path.join(data_dir, "municipalities_map.shp"), encoding='utf-8')
    mun = mun.rename(columns={"PRO_COM_T": "istat"})[['istat', 'geometry']].to_crs("EPSG:4326")
    mun['geo_key']  = mun['istat']
    mun['geo_type'] = 'istat'
    mun = mun[mun['istat'].isin(istat_keys)]

    cap = gpd.read_file(os.path.join(data_dir, "zipcode_map.shp"))
    cap = cap[['CAP', 'geometry']].to_crs("EPSG:4326")
    cap['geo_key']  = cap['CAP']
    cap['geo_type'] = 'cap'
    cap = cap[cap['CAP'].isin(cap_keys)]

    return gpd.GeoDataFrame(
        pd.concat([
            mun[['geo_key', 'geo_type', 'geometry']],
            cap[['geo_key', 'geo_type', 'geometry']],
        ], ignore_index=True),
        geometry='geometry',
        crs="EPSG:4326",
    )


def build_province_layer(
    mun_gdf_full: gpd.GeoDataFrame,
    plot_gdf: gpd.GeoDataFrame,
    agg_cols: list,
) -> gpd.GeoDataFrame:
    """
    Build province-level polygons with n_pods-weighted mean context variables.

    Province codes are derived from ISTAT codes (first 3 digits).
    Each CAP/ISTAT unit in plot_gdf is assigned to a province via centroid
    spatial join, then variable values are averaged weighted by n_pods.

    All Italian provinces are returned (those without data have NaN values).

    Returns a GeoDataFrame with columns: prov, geometry, n_pods, <agg_cols>
    """
    # Dissolve all municipalities → province polygons (whole of Italy)
    mun = mun_gdf_full.copy()
    mun['prov'] = mun['istat'].str[:3]
    province_polys = mun.dissolve(by='prov', as_index=False)[['prov', 'geometry']]

    # Assign each plot unit to a province via centroid spatial join
    units = plot_gdf[['geo_key', 'n_pods', 'geometry'] +
                     [c for c in agg_cols if c in plot_gdf.columns]].copy()
    units = units.set_geometry(units.geometry.centroid)   # use centroids for the join

    joined = gpd.sjoin(
        units,
        province_polys[['prov', 'geometry']],
        how='left',
        predicate='within',
    )

    # n_pods-weighted mean per province
    def _weighted_mean(grp, col):
        v = grp[col]
        w = grp['n_pods'].fillna(0)
        mask = v.notna() & (w > 0)
        if mask.sum() == 0:
            return np.nan
        return np.average(v[mask], weights=w[mask])

    prov_rows = []
    for prov, grp in joined.groupby('prov'):
        row = {'prov': prov, 'n_pods': int(grp['n_pods'].sum())}
        for col in agg_cols:
            if col in grp.columns:
                row[col] = _weighted_mean(grp, col)
        prov_rows.append(row)

    prov_df = pd.DataFrame(prov_rows)
    result = province_polys.merge(prov_df, on='prov', how='left')
    return gpd.GeoDataFrame(result, geometry='geometry', crs="EPSG:4326")


def load_full_municipalities(data_dir: str) -> gpd.GeoDataFrame:
    """Load the full Italian municipalities shapefile (all municipalities)."""
    mun = gpd.read_file(os.path.join(data_dir, "municipalities_map.shp"), encoding='utf-8')
    mun = mun.rename(columns={"PRO_COM_T": "istat"})[['istat', 'geometry']].to_crs("EPSG:4326")
    return mun


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _scale_and_norm(base_name: str, plot_gdf: gpd.GeoDataFrame, col: str):
    """
    Return (scale, norm) for a variable.

    Frequency variables: scale=100, fixed vmin=0 vmax=50.
    All others:          scale=1,   auto vmin/vmax from plot_gdf (2–98th pct).
    Returns None if no valid data exists.
    """
    is_freq = base_name in FREQ_VARS
    if is_freq:
        return 100.0, mcolors.Normalize(vmin=0.0, vmax=50.0)

    valid = plot_gdf[col].dropna()
    if valid.empty:
        return None, None

    if base_name == 'n_pods':
        vmin = max(valid.min(), 1)
        vmax = valid.max()
        return 1.0, mcolors.LogNorm(vmin=vmin, vmax=vmax)

    vmin = np.nanpercentile(valid, 2)
    vmax = np.nanpercentile(valid, 98)
    return 1.0, mcolors.Normalize(vmin=vmin, vmax=vmax)


def _add_colorbar(fig, ax, cmap, norm, label, is_freq, label_fs=11):
    sm = ScalarMappable(cmap=plt.get_cmap(cmap), norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, shrink=0.65)
    cbar.set_label(label, fontsize=label_fs)
    cbar.ax.tick_params(labelsize=label_fs * 0.85)
    if is_freq:
        cbar.ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f'{x:.0f}%')
        )


def _finalize(ax, title, year):
    ax.set_title(f'{title}\n(year {year})', fontsize=12, fontweight='bold', pad=10)
    ax.set_xlim(6.5, 18.5)
    ax.set_ylim(36.0, 47.2)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.grid(alpha=0.25, linewidth=0.4)


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

def plot_variable_province(
    plot_gdf: gpd.GeoDataFrame,
    col: str,
    label: str,
    year: int,
    outdir: str,
    base_name: str = '',
    italy_gdf: gpd.GeoDataFrame | None = None,
    province_gdf: gpd.GeoDataFrame | None = None,
    cmap: str = 'YlOrRd',
):
    """Province-level choropleth: n_pods-weighted mean per province."""
    scale, norm = _scale_and_norm(base_name, plot_gdf, col)
    if norm is None:
        print(f"    [SKIP] '{col}' has no valid data.")
        return

    fig, ax = plt.subplots(figsize=(10, 13))

    if italy_gdf is not None:
        italy_gdf.plot(ax=ax, facecolor='#f0f0f0', edgecolor='#999999',
                       linewidth=0.4, zorder=0)

    prov_scaled = province_gdf.copy()
    prov_scaled[col] = prov_scaled[col] * scale
    prov_scaled.plot(
        column=col, ax=ax,
        cmap=cmap, norm=norm,
        edgecolor='#aaaaaa', linewidth=0.3,
        alpha=PROVINCE_ALPHA,
        legend=False, zorder=1,
        missing_kwds={'color': '#e8e8e8', 'edgecolor': '#aaaaaa',
                      'linewidth': 0.3, 'alpha': 1.0},
    )

    _add_colorbar(fig, ax, cmap, norm, label, base_name in FREQ_VARS)
    _finalize(ax, f'{label} – province average', year)
    plt.tight_layout()

    fpath = os.path.join(outdir, f"{col}_{year}.png")
    plt.savefig(fpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved → {fpath}")


def plot_variable_detail(
    plot_gdf: gpd.GeoDataFrame,
    col: str,
    label: str,
    year: int,
    outdir: str,
    base_name: str = '',
    italy_gdf: gpd.GeoDataFrame | None = None,
    cmap: str = 'YlOrRd',
):
    """Precise CAP / ISTAT choropleth: raw values where data exist."""
    scale, norm = _scale_and_norm(base_name, plot_gdf, col)
    if norm is None:
        print(f"    [SKIP] '{col}' has no valid data.")
        return

    plot_scaled = plot_gdf.copy()
    plot_scaled[col] = plot_scaled[col] * scale

    fig, ax = plt.subplots(figsize=(10, 13))

    if italy_gdf is not None:
        italy_gdf.plot(ax=ax, facecolor='#f0f0f0', edgecolor='#999999',
                       linewidth=0.4, zorder=0)

    plot_scaled.plot(
        column=col, ax=ax,
        cmap=cmap, norm=norm,
        edgecolor='none', linewidth=0,
        legend=False, zorder=1,
        missing_kwds={'color': 'none', 'edgecolor': 'none'},
    )

    _add_colorbar(fig, ax, cmap, norm, label, base_name in FREQ_VARS)
    _finalize(ax, f'{label} – CAP / ISTAT', year)
    plt.tight_layout()

    fpath = os.path.join(outdir, f"{col}_{year}.png")
    plt.savefig(fpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved → {fpath}")


# ---------------------------------------------------------------------------
# In-memory entry point (called from smartmeter_clustering.py)
# ---------------------------------------------------------------------------

def plot_context_maps_from_pods(cluster_loc, data_dir=DATA_DIR, year=2021, outdir='maps/'):
    """
    Province + municipality choropleth of context variables, built directly
    from the in-memory cluster_loc DataFrame (one row per POD, with lat/lon
    and all context variable columns already populated).

    Uses individual POD lat/lon points for spatial assignment, which is more
    robust than polygon-centroid joins.

    Parameters:
    -----------
    cluster_loc : DataFrame with 'pod', 'lat', 'lon' and context var columns
    data_dir    : path to the directory containing municipalities_map.shp
    year        : reference year (used only for column name detection and file naming)
    outdir      : root output directory; province/ and detail/ sub-dirs are created
    """
    outdir_prov   = os.path.join(outdir, 'province')
    outdir_detail = os.path.join(outdir, 'detail')
    os.makedirs(outdir_prov,   exist_ok=True)
    os.makedirs(outdir_detail, exist_ok=True)

    # ----------------------------------------------------------------
    # 1. Load shapefiles
    # ----------------------------------------------------------------
    print("[context maps] Loading municipalities shapefile...")
    mun_full = load_full_municipalities(data_dir)
    italy_gdf = gpd.GeoDataFrame(geometry=[mun_full.unary_union], crs="EPSG:4326")

    mun_full['prov'] = mun_full['istat'].str[:3]
    province_polys = mun_full.dissolve(by='prov', as_index=False)[['prov', 'geometry']]
    mun_polys = mun_full[['istat', 'geometry']].copy()

    # ----------------------------------------------------------------
    # 2. Build POD GeoDataFrame (unique lat/lon to avoid redundant joins)
    # ----------------------------------------------------------------
    df = cluster_loc.dropna(subset=['lat', 'lon']).copy()
    df['pod'] = df['pod'].astype(str)
    points_gdf = gpd.GeoDataFrame(
        df.reset_index(drop=True),
        geometry=gpd.points_from_xy(df['lon'], df['lat']),
        crs="EPSG:4326",
    )
    print(f"[context maps] {len(points_gdf):,} PODs with valid location")

    # ----------------------------------------------------------------
    # 3. Detect context variable columns in cluster_loc
    # ----------------------------------------------------------------
    var_col_map = {}
    for base in DEFAULT_VARS:
        if base == 'n_pods':
            var_col_map[base] = 'n_pods'
            continue
        col = _detect_col(df, base, year)
        if col is not None:
            var_col_map[base] = col
        else:
            print(f"[context maps] WARN: '{base}' not found in cluster_loc, skipping.")

    context_cols = [c for b, c in var_col_map.items() if c != 'n_pods']

    # ----------------------------------------------------------------
    # 4. Province-level aggregation via spatial join (points → provinces)
    # ----------------------------------------------------------------
    print("[context maps] Spatial join: PODs → provinces...")
    prov_joined = gpd.sjoin(
        points_gdf[['pod', 'geometry'] + [c for c in context_cols if c in points_gdf.columns]],
        province_polys[['prov', 'geometry']],
        how='left', predicate='within',
    )
    valid_prov = prov_joined.dropna(subset=['prov'])
    prov_agg = valid_prov.groupby('prov').agg(
        n_pods=('pod', 'count'),
        **{c: (c, 'mean') for c in context_cols if c in valid_prov.columns}
    ).reset_index()
    province_plot = gpd.GeoDataFrame(
        province_polys.merge(prov_agg, on='prov', how='left'),
        geometry='geometry', crs='EPSG:4326',
    )
    n_prov = province_plot['n_pods'].notna().sum()
    print(f"[context maps] {n_prov}/{len(province_plot)} provinces with data")

    # ----------------------------------------------------------------
    # 5. Municipality-level aggregation via spatial join (points → municipalities)
    # ----------------------------------------------------------------
    print("[context maps] Spatial join: PODs → municipalities...")
    mun_joined = gpd.sjoin(
        points_gdf[['pod', 'geometry'] + [c for c in context_cols if c in points_gdf.columns]],
        mun_polys[['istat', 'geometry']],
        how='left', predicate='within',
    )
    valid_mun = mun_joined.dropna(subset=['istat'])
    mun_agg = valid_mun.groupby('istat').agg(
        n_pods=('pod', 'count'),
        **{c: (c, 'mean') for c in context_cols if c in valid_mun.columns}
    ).reset_index()
    mun_plot = gpd.GeoDataFrame(
        mun_polys.merge(mun_agg, on='istat', how='inner'),
        geometry='geometry', crs='EPSG:4326',
    )
    print(f"[context maps] {len(mun_plot):,} municipalities with data")

    # ----------------------------------------------------------------
    # 6. Plot each variable at both resolutions
    # ----------------------------------------------------------------
    print(f"[context maps] Plotting {len(var_col_map)} variable(s)...")
    for base_name, actual_col in var_col_map.items():
        label = VAR_LABELS.get(base_name, base_name)
        cmap  = VAR_CMAPS.get(base_name, 'YlOrRd')
        is_freq = base_name in FREQ_VARS

        # Determine shared scale/norm from province data (representative spread)
        col_in_prov = actual_col if actual_col in province_plot.columns else None
        if col_in_prov is None:
            print(f"[context maps] SKIP '{base_name}': column not in aggregated data")
            continue

        scale, norm = _scale_and_norm(base_name, province_plot, col_in_prov)
        if norm is None:
            print(f"[context maps] SKIP '{base_name}': no valid data")
            continue

        # Province map
        fig, ax = plt.subplots(figsize=(10, 13))
        italy_gdf.plot(ax=ax, facecolor='#f0f0f0', edgecolor='#999999', linewidth=0.4, zorder=0)
        prov_scaled = province_plot.copy()
        prov_scaled[col_in_prov] = prov_scaled[col_in_prov] * scale
        prov_scaled.plot(
            column=col_in_prov, ax=ax,
            cmap=cmap, norm=norm,
            edgecolor='#aaaaaa', linewidth=0.3,
            legend=False, zorder=1,
            missing_kwds={'color': '#e8e8e8', 'edgecolor': '#aaaaaa',
                          'linewidth': 0.3, 'alpha': 1.0},
        )
        _add_colorbar(fig, ax, cmap, norm, label, is_freq)
        _finalize(ax, f'{label} – province average', year)
        plt.tight_layout()
        fpath = os.path.join(outdir_prov, f"{actual_col}_{year}.png")
        plt.savefig(fpath, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    province → {fpath}")

        # Municipality detail map
        col_in_mun = actual_col if actual_col in mun_plot.columns else None
        if col_in_mun is None:
            continue
        fig, ax = plt.subplots(figsize=(10, 13))
        italy_gdf.plot(ax=ax, facecolor='#f0f0f0', edgecolor='#999999', linewidth=0.4, zorder=0)
        mun_scaled = mun_plot.copy()
        mun_scaled[col_in_mun] = mun_scaled[col_in_mun] * scale
        mun_scaled.plot(
            column=col_in_mun, ax=ax,
            cmap=cmap, norm=norm,
            edgecolor='none', linewidth=0,
            legend=False, zorder=1,
        )
        _add_colorbar(fig, ax, cmap, norm, label, is_freq)
        _finalize(ax, f'{label} – municipality', year)
        plt.tight_layout()
        fpath = os.path.join(outdir_detail, f"{actual_col}_{year}.png")
        plt.savefig(fpath, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    detail   → {fpath}")

    print(f"[context maps] Done. Maps saved to {outdir_prov}/ and {outdir_detail}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            'Plot POD context variables on Italy map at CAP / ISTAT resolution. '
            'Frequency variables are shown as percentages on a fixed 0–100 %% scale. '
            'A semi-transparent province-level background layer shows the weighted '
            'mean value for provinces that are only partially sampled.'
        )
    )
    parser.add_argument('--year', type=int, default=2021,
                        help='Reference year for context variables (default: 2021)')
    parser.add_argument('--variables', nargs='+', default=None,
                        help='Base variable name(s) to plot. '
                             'Accepts e.g. urbanization vintage_mean freq_less_10k n_pods. '
                             'Defaults to all known variables.')
    parser.add_argument('--data-dir', type=str, default=DATA_DIR,
                        help=f'Path to data directory (default: {DATA_DIR})')
    parser.add_argument('--outdir', type=str, default='maps/',
                        help='Output directory for PNG files (default: maps/)')
    parser.add_argument('--cmap', type=str, default=None,
                        help='Override colormap for all variables (default: per-variable)')
    args = parser.parse_args()

    year     = args.year
    data_dir = args.data_dir
    outdir   = args.outdir
    os.makedirs(outdir, exist_ok=True)

    requested_bases = args.variables or DEFAULT_VARS

    # ----------------------------------------------------------------
    # 1. Load context variables CSV
    # ----------------------------------------------------------------
    ctx_path = os.path.join(data_dir, f"dem_contextvariables_{year}.csv")
    print(f"\n[1/6] Loading context variables: {ctx_path}")
    ctx_df = pd.read_csv(ctx_path)
    print(f"      {len(ctx_df):,} rows · {ctx_df['pod'].nunique():,} unique PODs")

    # Map each requested base name → actual column in CSV
    var_col_map = {}  # base_name → actual_col_in_csv (or 'n_pods')
    for v in requested_bases:
        if v == 'n_pods':
            var_col_map[v] = 'n_pods'
            continue
        col = _detect_col(ctx_df, v, year)
        if col is not None:
            var_col_map[v] = col
        else:
            print(f"      [WARN] '{v}' not found (tried '{v}' and '{v}_{year}'), skipping.")

    if not var_col_map:
        print("No valid variables to plot. Exiting.")
        return

    agg_cols = [c for base, c in var_col_map.items() if c != 'n_pods']

    # ----------------------------------------------------------------
    # 2. Determine multi-CAP set (same rule as context_variables_preprocessing)
    # ----------------------------------------------------------------
    print(f"\n[2/6] Loading multi-CAP list for year {year}...")
    multi_cap_caps = load_multi_cap_set(data_dir, year)
    print(f"      {len(multi_cap_caps):,} multi-CAP zip codes")

    # ----------------------------------------------------------------
    # 3. Aggregate context per geographic unit
    # ----------------------------------------------------------------
    print("\n[3/6] Aggregating context variables per geographic unit...")
    ctx_agg = aggregate_context(ctx_df, multi_cap_caps, agg_cols)
    n_istat = (ctx_agg.geo_type == 'istat').sum()
    n_cap   = (ctx_agg.geo_type == 'cap').sum()
    print(f"      {len(ctx_agg):,} geographic units  "
          f"({n_istat:,} ISTAT municipalities · {n_cap:,} CAP zip codes)")

    # ----------------------------------------------------------------
    # 4. Load matching polygons + build plot GeoDataFrame
    # ----------------------------------------------------------------
    print("\n[4/6] Loading geographic polygons...")
    istat_keys = set(ctx_agg.loc[ctx_agg.geo_type == 'istat', 'geo_key'])
    cap_keys   = set(ctx_agg.loc[ctx_agg.geo_type == 'cap',  'geo_key'])
    geo_layer  = build_geo_layer(data_dir, istat_keys, cap_keys)
    print(f"      {len(geo_layer):,} polygons loaded")

    merge_cols = ['geo_key', 'n_pods'] + agg_cols
    plot_gdf = geo_layer.merge(ctx_agg[merge_cols], on='geo_key', how='inner')
    plot_gdf = gpd.GeoDataFrame(plot_gdf, geometry='geometry', crs="EPSG:4326")
    print(f"      {len(plot_gdf):,} polygons with context data")

    # ----------------------------------------------------------------
    # 5. Build Italy outline + province background layer
    # ----------------------------------------------------------------
    print("\n[5/6] Building Italy outline and province layer...")
    mun_full = load_full_municipalities(data_dir)
    italy_gdf = gpd.GeoDataFrame(geometry=[mun_full.unary_union], crs="EPSG:4326")

    province_gdf = build_province_layer(mun_full, plot_gdf, agg_cols)
    n_prov_data = province_gdf[agg_cols[0]].notna().sum() if agg_cols else 0
    print(f"      {len(province_gdf):,} province polygons "
          f"({n_prov_data} with data)")

    # ----------------------------------------------------------------
    # 6. Plot – province average + precise CAP/ISTAT
    # ----------------------------------------------------------------
    outdir_prov   = os.path.join(outdir, 'province')
    outdir_detail = os.path.join(outdir, 'detail')
    os.makedirs(outdir_prov,   exist_ok=True)
    os.makedirs(outdir_detail, exist_ok=True)

    print(f"\n[6/6] Plotting {len(var_col_map)} variable(s)…")
    for base_name, actual_col in var_col_map.items():
        label = VAR_LABELS.get(base_name, base_name)
        cmap  = args.cmap or VAR_CMAPS.get(base_name, 'YlOrRd')
        print(f"  • {base_name}  (column: '{actual_col}', cmap: {cmap})")

        plot_variable_province(
            plot_gdf, actual_col, label, year, outdir_prov,
            base_name=base_name,
            italy_gdf=italy_gdf,
            province_gdf=province_gdf,
            cmap=cmap,
        )
        plot_variable_detail(
            plot_gdf, actual_col, label, year, outdir_detail,
            base_name=base_name,
            italy_gdf=italy_gdf,
            cmap=cmap,
        )

    print(f"\nDone. Maps saved to {outdir_prov}/ and {outdir_detail}/")


if __name__ == '__main__':
    main()
