# -*- coding: utf-8 -*-
"""
Recreate cluster plots and province map from saved cluster CSV files.

Usage:
    python plot_clusters_from_saved.py            # uses default PERIOD = "202107"
    python plot_clusters_from_saved.py -p 202107
"""

import argparse
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Use Cambria across all figures (falls back to DejaVu Serif if not installed).
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Cambria", "Times New Roman", "DejaVu Serif"]

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from clustering_utils import plot_clusters
from cluster_map import cluster_map, cluster_map_province
from context_variables_preprocessing import context_variables_preprocessing

# ── Args ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('-p', '--period', type=str, default='202107')
parser.add_argument('--data-dir', type=str, default='data/')
args = parser.parse_args()

PERIOD   = args.period
DATA_DIR = args.data_dir
INCOME_YEAR = int(PERIOD[:4])

os.makedirs('plots', exist_ok=True)

# ── Load cluster files ─────────────────────────────────────────────────────────
cluster_files = sorted(glob.glob(os.path.join(DATA_DIR, f"cluster_*_{PERIOD}_ac_ctx.csv")))
if not cluster_files:
    raise FileNotFoundError(
        f"No cluster files found matching data/cluster_*_{PERIOD}_ac_ctx.csv"
    )
print(f"Found {len(cluster_files)} cluster files for period {PERIOD}")
print("  Files:", [os.path.basename(f) for f in cluster_files])

frames = []
for fpath in cluster_files:
    # filename: cluster_<N>_<PERIOD>_ctx.csv
    cl_id = int(os.path.basename(fpath).split('_')[1])
    df = pd.read_csv(fpath, index_col=0, header=[0, 1])
    # Keep only the val and UTCI timeseries columns
    ts_df = df.loc[:, df.columns.get_level_values(0).isin(['val', 'UTCI'])]
    # Tag each pod with its cluster
    ts_df['_cluster'] = cl_id
    frames.append(ts_df)

full_df = pd.concat(frames)
cluster_labels = full_df.pop('_cluster').values

# Reconstruct filtered_t1 (MultiIndex columns: (val|UTCI, timestamp))
filtered_t1 = full_df.copy()
# Ensure timestamp level is datetime
filtered_t1.columns = pd.MultiIndex.from_tuples(
    [(var, pd.to_datetime(ts)) for var, ts in filtered_t1.columns]
)
filtered_t1 = filtered_t1.sort_index(axis=1)   # UTCI cols first, then val cols (alphabetical)

# ── Remap cluster IDs to sequential 1-based numbering ─────────────────────────
original_ids  = np.unique(cluster_labels)
id_remap      = {old: new for new, old in enumerate(sorted(original_ids), start=1)}
cluster_labels = np.array([id_remap[c] for c in cluster_labels])

unique_clusters = np.arange(1, len(original_ids) + 1)
n_clusters = len(unique_clusters)
print(f"Loaded {len(filtered_t1)} PODs across {n_clusters} clusters")

# ── Colors ─────────────────────────────────────────────────────────────────────
# CLUSTER_COLORS: manually editable map of sequential cluster ID (1..n_clusters)
# → matplotlib color spec.  Any cluster not listed falls back to tab20.
# Applies to maps and time-series cluster plots produced below.
CLUSTER_COLORS = {
    4: "#8EABD4FF",   
    2: "#A48AD3FF",   
    6: "#E995EBFF",   
    3: "#BADE86FF",   
    7: "#2B8AAEFF",   
    11: "#624894FF",   
    10: "#DE757BFF",   
    5: "#779359FF",   
    9: "#40007FFF", 
    2: "#7B1537FF",
    1: "#246843FF"
}
import matplotlib.colors as _mcolors

def _to_rgba_safe(c):
    """Convert to RGBA tuple; if matplotlib<3.4 chokes on #RRGGBBAA, drop the alpha."""
    if isinstance(c, str) and c.startswith("#") and len(c) == 9:
        try:
            return _mcolors.to_rgba(c)
        except (ValueError, TypeError):
            return _mcolors.to_rgba(c[:7])
    return _mcolors.to_rgba(c)

_tab20 = plt.cm.tab20(np.linspace(0, 1, n_clusters))
colors = np.array([
    _to_rgba_safe(CLUSTER_COLORS[int(cid)]) if int(cid) in CLUSTER_COLORS else _tab20[i]
    for i, cid in enumerate(unique_clusters)
])
cluster_color_map = {cid: colors[i] for i, cid in enumerate(unique_clusters)}

print("Cluster → RGBA:")
for i, cid in enumerate(unique_clusters):
    r, g, b, a = colors[i]
    print(f"  Cluster {cid:<3} #{int(r*255):02X}{int(g*255):02X}{int(b*255):02X} (alpha={a:.2f})")

# ── Pod locations from context variables ──────────────────────────────────────
context_vars = context_variables_preprocessing(year=INCOME_YEAR)
pod_locs = context_vars[['pod', 'lat', 'lon']].dropna(subset=['lat', 'lon'])
pod_locs['pod'] = pod_locs['pod'].astype(str)
pod_locs = pod_locs.drop_duplicates('pod').set_index('pod')

# Build cluster_loc: pod / cluster (sequential) / lat / lon
cluster_df = pd.DataFrame({
    'pod':     filtered_t1.index.astype(str),
    'cluster': cluster_labels,   # already remapped
})
cluster_loc = cluster_df.merge(pod_locs[['lat', 'lon']], left_on='pod', right_index=True, how='left')
cluster_loc = cluster_loc.dropna(subset=['lat', 'lon'])

print(f"PODs with location: {len(cluster_loc)} / {len(cluster_df)}")

# ── Maps ───────────────────────────────────────────────────────────────────────
cluster_map(cluster_loc, cluster_loc['cluster'].values, aggregation_factor=15, pie_size_scale=0.3, cluster_color_map=cluster_color_map)
cluster_map_province(cluster_loc, cluster_loc['cluster'].values, data_dir=DATA_DIR, cluster_color_map=cluster_color_map)

# ── Cluster time-series plots ──────────────────────────────────────────────────
plot_clusters(filtered_t1, unique_clusters, cluster_labels, colors, PERIOD)

plt.show()
