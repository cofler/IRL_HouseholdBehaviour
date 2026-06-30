#!/usr/bin/env python3
"""
Parse logs_val_retrain_*.txt files and produce a metric summary + plots.

Summaries are printed to stdout and saved as a CSV.  Four plots are saved:
  1. retrain_val_combined_total.png          – histogram of all combined scores
  2. retrain_val_combined_by_cluster.png     – scatter + mean bar per cluster × period
  3. retrain_val_combined_by_year.png        – scatter + mean bar per year × period
  4. retrain_val_all_metrics.png             – all 6 metrics, mean per year × period

Usage:
    python summarize_retrain_val.py [--log-dir .] [--out summary_retrain_val.csv]
                                    [--plot-dir .] [--active-runs active_plot_runs.txt]
"""

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ── metric extraction ────────────────────────────────────────────────────────

METRIC_RE = {
    'combined_score':             re.compile(r'Combined score\s*:\s*([\d.eE+\-]+)'),
    'wasserstein_distance':       re.compile(r'Wasserstein distance\s*:\s*([\d.eE+\-]+)'),
    'consumption_error_kwh':      re.compile(r'Consumption error \(kWh\)\s*:\s*([\d.eE+\-]+)'),
    'ks_d_actions':               re.compile(r'KS D-statistic \(actions\)\s*:\s*([\d.eE+\-]+)'),
    'temporal_corr_4h':           re.compile(r'Temporal corr 4h\s*:\s*([\d.eE+\-]+)'),
    'temporal_corr_daily':        re.compile(r'Temporal corr daily\s*:\s*([\d.eE+\-]+)'),
}
METRIC_LABELS = {
    'combined_score':         'Combined score',
    'wasserstein_distance':   'Wasserstein dist.',
    'consumption_error_kwh':  'Consumption error (kWh)',
    'ks_d_actions':           'KS D-stat (actions)',
    'temporal_corr_4h':       'Temporal corr 4h',
    'temporal_corr_daily':    'Temporal corr daily',
}

# Two filename shapes are supported:
#   logs_val_retrain_{run_id}_cluster_{N}_{YYYYMM}_{YYYYMM}_ac_ctx_{period}.txt
#   logs_val_retrain_{run_id}_subcluster_cl{N}_sc{M}_{YYYYMM}_{YYYYMM}_ac_ctx_{period}.txt
FNAME_RE = re.compile(
    r'logs_val_retrain_'
    r'([a-z0-9]+)'                                   # run_id
    r'_(?:cluster_(\d+)|subcluster_cl(\d+)_sc(\d+))' # cluster N  OR  subcluster clN_scM
    r'_(\d{4})\d{2}'                                 # training year (first 4 digits of start period)
    r'_\d{6}'                                        # end period (ignored)
    r'_ac_ctx'
    r'_(apr2w|aug2w)'                                # validation period label
    r'\.txt$'
)

PERIOD_COLORS = {'apr2w': '#e07b39', 'aug2w': '#4a90d9'}
PERIOD_LABELS = {'apr2w': 'April last 2w', 'aug2w': 'August first 2w'}


def load_active_run_ids(path):
    """Return set of run_ids from active_plot_runs.txt.

    File format per line: `run_id & cluster_file & standardize [& extra_args]`.
    Lines starting with `#` and blank lines are ignored.
    """
    active = set()
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            run_id = line.split('&', 1)[0].strip()
            if run_id:
                active.add(run_id)
    return active


def parse_log(path):
    """Return dict metric→float from the RETRAIN VALIDATION METRICS SUMMARY block,
    or None if the block is absent (SKIP / crashed run)."""
    try:
        text = open(path).read()
    except OSError:
        return None
    if 'RETRAIN VALIDATION METRICS SUMMARY' not in text:
        return None
    metrics = {}
    for name, pat in METRIC_RE.items():
        m = pat.search(text)
        if m:
            metrics[name] = float(m.group(1))
    return metrics if len(metrics) == len(METRIC_RE) else None


# ── summary helpers ──────────────────────────────────────────────────────────

METRICS = list(METRIC_RE.keys())


def _summary_table(df, groupby, label):
    print(f'\n── {label} ──────────────────────────────────────────────────────')
    g = df.groupby(groupby)
    tbl = g[METRICS].mean().round(4)
    tbl.insert(0, 'n', g.size())
    print(tbl.to_string())


# ── plotting helpers ─────────────────────────────────────────────────────────

def _grouped_bar_scatter(ax, df, x_col, metric, title, xlabel, levels=None):
    """Bar (mean) + jittered scatter per x_col × period."""
    if levels is None:
        levels = sorted(df[x_col].unique())
    periods = sorted(df['period'].unique())
    n_per   = len(periods)
    width   = 0.7 / n_per
    offsets = {p: (i - (n_per - 1) / 2) * width for i, p in enumerate(periods)}
    x_pos   = np.arange(len(levels))

    for period in periods:
        sub   = df[df['period'] == period]
        means = [sub[sub[x_col] == lvl][metric].mean() for lvl in levels]
        ax.bar(x_pos + offsets[period], means, width,
               label=PERIOD_LABELS.get(period, period),
               color=PERIOD_COLORS.get(period), alpha=0.75, zorder=2)
        for xi, lvl in zip(x_pos, levels):
            vals   = sub[sub[x_col] == lvl][metric].values
            jitter = np.random.default_rng(0).uniform(-width * 0.3, width * 0.3, len(vals))
            ax.scatter(xi + offsets[period] + jitter, vals,
                       color=PERIOD_COLORS.get(period), s=35, zorder=3,
                       edgecolors='white', linewidths=0.5, alpha=0.95)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(l) for l in levels])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_title(title)
    ax.legend(fontsize=8)


def make_plots(df, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)
    periods = sorted(df['period'].unique())

    # 1. Total histogram ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df['combined_score'], bins=max(5, len(df) // 2),
            color='steelblue', edgecolor='white')
    ax.set_xlabel('Combined score')
    ax.set_ylabel('Count')
    ax.set_title(f'Combined score – all runs (n={len(df)})')
    fig.tight_layout()
    p = os.path.join(plot_dir, 'retrain_val_combined_total.png')
    fig.savefig(p, dpi=150); plt.close(fig); print(f'Saved {p}')

    # 2. By cluster ───────────────────────────────────────────────────────────
    # Sort subclusters numerically next to their parent (e.g. 2, 2.4, 2.6, 3).
    cl_levels = sorted(
        df['cluster_label'].unique(),
        key=lambda s: (int(s.split('.')[0]),
                       int(s.split('.')[1]) if '.' in s else -1),
    )
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(cl_levels)), 5))
    _grouped_bar_scatter(ax, df, 'cluster_label', 'combined_score',
                         'Combined score by cluster and period\n(bar = mean, dots = runs)',
                         'Cluster (N or N.subcluster)',
                         levels=cl_levels)
    fig.tight_layout()
    p = os.path.join(plot_dir, 'retrain_val_combined_by_cluster.png')
    fig.savefig(p, dpi=150); plt.close(fig); print(f'Saved {p}')

    # 3. By year ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(max(6, 2.5 * df['year'].nunique()), 5))
    _grouped_bar_scatter(ax, df, 'year', 'combined_score',
                         'Combined score by year and period\n(bar = mean, dots = runs)',
                         'Training year')
    fig.tight_layout()
    p = os.path.join(plot_dir, 'retrain_val_combined_by_year.png')
    fig.savefig(p, dpi=150); plt.close(fig); print(f'Saved {p}')

    # 4. All metrics by year × period ─────────────────────────────────────────
    ncols = 3
    nrows = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()
    years = sorted(df['year'].unique())
    for ax, metric in zip(axes, METRICS):
        for period in periods:
            sub   = df[df['period'] == period].groupby('year')[metric].agg(['mean', 'std'])
            ax.errorbar(sub.index, sub['mean'], yerr=sub['std'].fillna(0),
                        marker='o', label=PERIOD_LABELS.get(period, period),
                        color=PERIOD_COLORS.get(period), capsize=4)
        ax.set_title(METRIC_LABELS.get(metric, metric), fontsize=10)
        ax.set_xlabel('Year')
        ax.set_xticks(years)
        ax.legend(fontsize=8)
    for ax in axes[len(METRICS):]:
        ax.set_visible(False)
    fig.suptitle('All metrics – mean ± std by year and period', fontsize=12)
    fig.tight_layout()
    p = os.path.join(plot_dir, 'retrain_val_all_metrics.png')
    fig.savefig(p, dpi=150); plt.close(fig); print(f'Saved {p}')


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--log-dir',  default='.', help='Directory containing log files')
    ap.add_argument('--out',      default='summary_retrain_val.csv', help='Output CSV path')
    ap.add_argument('--plot-dir', default='.', help='Directory for output plots')
    ap.add_argument('--active-runs', default='active_plot_runs.txt',
                    help='File listing run_ids to include (same format as for reward_plotting_simple.py)')
    args = ap.parse_args()

    active_ids = load_active_run_ids(args.active_runs)
    if not active_ids:
        print(f'No active run_ids found in {args.active_runs}'); return
    print(f'Loaded {len(active_ids)} active run_id(s) from {args.active_runs}')

    files = sorted(glob.glob(os.path.join(args.log_dir, 'logs_val_retrain_*.txt')))
    if not files:
        print(f'No log files found in {args.log_dir}'); return

    rows, n_skip, n_parse_err, n_inactive = [], 0, 0, 0
    for fpath in files:
        fname = os.path.basename(fpath)
        m = FNAME_RE.match(fname)
        if not m:
            print(f'[WARN] Unrecognised filename: {fname}'); n_parse_err += 1; continue
        run_id = m.group(1)
        if m.group(2) is not None:                # plain cluster
            cl_num, sc_num = int(m.group(2)), None
            cluster_label = str(cl_num)
        else:                                     # subcluster
            cl_num, sc_num = int(m.group(3)), int(m.group(4))
            cluster_label = f'{cl_num}.{sc_num}'
        year, period = int(m.group(5)), m.group(6)
        if run_id not in active_ids:
            n_inactive += 1; continue
        metrics = parse_log(fpath)
        if metrics is None:
            n_skip += 1; continue
        rows.append({'run_id': run_id, 'cluster': cl_num, 'subcluster': sc_num,
                     'cluster_label': cluster_label, 'year': year,
                     'period': period, 'file': fname, **metrics})

    print(f'Found {len(files)} files: {len(rows)} with metrics, '
          f'{n_skip} skipped/no-metrics, {n_inactive} not in active list, '
          f'{n_parse_err} unrecognised names.')
    if not rows:
        print('No data to summarise.'); return

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f'Saved full data to {args.out}')

    _summary_table(df, 'year',                              'Mean metrics by year')
    _summary_table(df, 'cluster_label',                     'Mean metrics by cluster')
    _summary_table(df, 'period',                            'Mean metrics by period')
    _summary_table(df, ['year', 'cluster_label', 'period'], 'Mean metrics by year × cluster × period')

    print('\n── Overall (all runs) ───────────────────────────────────────────')
    total = df[METRICS].mean().round(4).rename('mean').to_frame()
    total.insert(1, 'std', df[METRICS].std().round(4))
    total.insert(2, 'n',   len(df))
    print(total.to_string())

    make_plots(df, args.plot_dir)


if __name__ == '__main__':
    main()
