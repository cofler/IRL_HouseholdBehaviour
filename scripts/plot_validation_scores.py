# -*- coding: utf-8 -*-
"""
Plot AIRL combined scores per period and per cluster for the validation task.

Each year shows only ~Apr-Aug (the empty Sep-Mar months are collapsed, with a
divider between years), and the periods carry data -- for every period, 3 dots
(one per cluster: 1, 9, 2) placed at the combined-score value.

    Training dots   (circles)  : real scores from the sweep results.
    Validation dots (triangles): retrain-validation scores (apr2w / aug2w, 2021 &
                                 2022 only; smart-meter data ends Jul 2023, so 2023
                                 has no validation).

Faint background shading marks the period regions (green = training, light blue =
validation).

Run from the project root:
    python scripts/plot_validation_scores.py
Output: plots/validation_scores_2021_2023.png  (+ .pdf)
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerLine2D, HandlerTuple
from matplotlib.patches import Patch
import pandas as pd

# Use Cambria across the figure (falls back to DejaVu Serif if not installed).
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Cambria", "Times New Roman", "DejaVu Serif"]


class _DropHandlerLine2D(HandlerLine2D):
    """HandlerLine2D that draws the legend marker shifted down by `drop` points."""

    def __init__(self, drop=2.0, **kw):
        super().__init__(**kw)
        self._drop = drop

    def create_artists(self, *args, **kw):
        artists = super().create_artists(*args, **kw)
        for a in artists:
            a.set_ydata(a.get_ydata() - self._drop)
        return artists

# ─────────────────────────────────────────────────────────────────────────────
# DATA  — Training scores are sweep results; validation scores are retrain-
#         validation results (summarize_retrain_validation.py).
# ─────────────────────────────────────────────────────────────────────────────
YEARS = [2021, 2022, 2023]
CLUSTER_ORDER = [2, 8, 9, 1]             # left→right dodge order at each period

# Real training combined scores (sweep results): {year: {cluster: score}}
TRAIN_SCORES = {
    2021: {1: 0.1976, 8: 0.1798, 2: 0.2144, 9: 0.2504 },
    2022: {1: 0.2411, 8: 0.1959, 2: 0.2031, 9: 0.1906},
    2023: {1: 0.2622, 8: 0.1837, 2: 0.2247, 9: 0.1914},
}

TRAIN_WASSERSTEIN_DISTANCE = {
    2021: {1: 0.0597, 8: 0.0744, 2: 0.1688, 9: 0.0597},
    2022: {1: 0.0612, 8: 0.0668, 2: 0.0924, 9: 0.1282},
    2023: {1: 0.0262, 8: 0.1045, 2: 0.1415, 9: 0.0402},

}

# Validation combined scores from retrain validation: {(period, year): {cluster: score}}.
# Only 2021 & 2022 (no smart-meter data past Jul 2023). Source: summarize_retrain_validation.py
# (columns: cluster, year, period, combined_score).
df = pd.read_csv("summary_retrain_val.csv")

# The retrain-validation run renumbered clusters: its cluster 9 is training
# cluster 8 (urban intermediate) and its cluster 10 is training cluster 9
# (urban low). Clusters 1 & 2 are unchanged. Remap to the training numbering
# so validation lines up with TRAIN_* and the color/name maps.
VAL_CLUSTER_REMAP = {9: 8, 10: 9}
df["cluster"] = df["cluster"].replace(VAL_CLUSTER_REMAP)

# Build the nested dictionaries: {(period, year): {cluster: value}}
def _nested(col):
    return (
        df.groupby(["period", "year"])
          .apply(lambda g: dict(zip(g["cluster"], g[col])))
          .to_dict()
    )

VAL_SCORES = _nested("combined_score")
VAL_WASSERSTEIN = _nested("wasserstein_distance")

# Canonical cluster colors (matching the cluster-comparison figures).
CLUSTER_COLORS = {
    1: "#246843FF",   # forest green
    8: "#A48AD3FF",   # deep purple
    2: "#7B1537FF",   # burgundy
    9: "#40007FFF",
}

# Human-readable cluster names (used in the legend).
CLUSTER_NAMES = {
    2: "High-consumption",
    8: "Urban intermediate-consumption",
    1: "Rural low-consumption",
    9: "Urban low-consumption"
}

# Region shading colors.
C_TRAIN = '#2ca02c'   # green
C_VAL = '#6baed6'     # light blue

# ─────────────────────────────────────────────────────────────────────────────
# Layout constants
# ─────────────────────────────────────────────────────────────────────────────
GAP_DAYS = 18                        # collapsed inter-year gap (in "compressed days")
SEG_START = (4, 13)                  # each year's segment starts Apr 15
SEG_END = (8, 18)                    # ... and ends Aug 16
DODGE_DAYS = {1: +5, 8: -5, 9: 0, 2: +10}    # horizontal offset per cluster so dots don't overlap

MONTH_TICKS = [4, 5, 6, 7, 8]        # Apr..Aug ticks (placed on the 15th, all inside each segment)

# Place the numeric value annotation above (True) or below (False) each marker.
# ANNOTATE_ABOVE is the default for every marker; ANNOTATE_ABOVE_OVERRIDE lets you
# flip individual markers, keyed by (year, period, cluster). 'period' is one of
# 'train' / 'apr2w' / 'aug2w'. Any marker not listed uses ANNOTATE_ABOVE.
# Example: (2021, 'train', 9): False  -> put 2021 training cluster-9 label below.
ANNOTATE_ABOVE = True
ANNOTATE_ABOVE_OVERRIDE = {(2021, "apr2w", 8): False, (2021, "train", 1): False, (2021, "aug2w", 1): False,
                           (2022, "apr2w", 2): False, (2022, "train", 9): False, (2022, "train", 2): False,
                           (2022, "aug2w", 9): False, (2023, "train", 8): False, (2023, "train", 2): False
}


def _to_rgba_safe(c):
    """Convert to RGBA; if matplotlib<3.4 chokes on #RRGGBBAA, drop the alpha."""
    if isinstance(c, str) and c.startswith("#") and len(c) == 9:
        try:
            return mcolors.to_rgba(c)
        except (ValueError, TypeError):
            return mcolors.to_rgba(c[:7])
    return mcolors.to_rgba(c)


def _seg_start(y):
    return pd.Timestamp(year=y, month=SEG_START[0], day=SEG_START[1])


def _seg_width(y):
    """Segment width in days (Apr 15 -> Aug 16)."""
    end = pd.Timestamp(year=y, month=SEG_END[0], day=SEG_END[1])
    return (end - _seg_start(y)).days


def to_x(date):
    """Piecewise-linear date -> compressed-days plot coordinate."""
    date = pd.Timestamp(date)
    i = YEARS.index(date.year)
    w = _seg_width(date.year)
    return i * (w + GAP_DAYS) + (date - _seg_start(date.year)).total_seconds() / 86400.0


def windows_for_year(y):
    """Period windows per year."""
    return {
        'apr2w': (pd.Timestamp(f'{y}-04-17'), pd.Timestamp(f'{y}-05-01')),  # validation
        'train': (pd.Timestamp(f'{y}-05-01'), pd.Timestamp(f'{y}-08-01')),  # training
        'aug2w': (pd.Timestamp(f'{y}-08-01'), pd.Timestamp(f'{y}-08-15')),  # validation
    }


def _window_center(s, e):
    return s + (e - s) / 2


def make_figure(train_data, val_data, ylabel, title, out_path):
    """Build one period/cluster dot figure for the given metric and save it."""
    colors = {c: _to_rgba_safe(CLUSTER_COLORS[c]) for c in CLUSTER_ORDER}

    fig, ax = plt.subplots(figsize=(14, 3.6 * 1.4))

    # ── Faint region shading (train green / validation blue) ────────────────
    # Validation bands only for years that actually have validation (2021 & 2022;
    # smart-meter data ends Jul 2023, so 2023 is training-only).
    val_years = {y for (_, y) in val_data}
    for y in YEARS:
        wins = windows_for_year(y)
        for period, (s, e) in wins.items():
            if period != 'train' and y not in val_years:
                continue
            color = C_TRAIN if period == 'train' else C_VAL
            alpha = 0.18 if period == 'train' else 0.25
            ax.axvspan(to_x(s), to_x(e), color=color, alpha=alpha, linewidth=0, zorder=0)

    # ── Year dividers in the collapsed gaps ─────────────────────────────────
    for i in range(len(YEARS) - 1):
        w = _seg_width(YEARS[i])
        x_div = i * (w + GAP_DAYS) + w + GAP_DAYS / 2.0
        ax.axvline(x_div, color='0.6', linestyle='--', linewidth=1.0, zorder=1)

    # ── Dots: 3 clusters per (year, period) ─────────────────────────────────
    def plot_dots(y, period, scores, marker):
        s, e = windows_for_year(y)[period]
        cx = to_x(_window_center(s, e))
        clust_order = CLUSTER_ORDER
        if period == 'train':
            dodge_days = {1: +5, 8: -15, 9: -5, 2: +15}
        elif period == "aug2w":
            dodge_days = {1: +6, 8: -2, 9: -6, 2: -0.5}
        else:
            dodge_days = {1: +6, 8: -2, 9: -6, 2: 2}

        for c in clust_order:
            if c not in scores:
                continue
            score = scores[c]

            x = cx + dodge_days[c]

            ax.scatter(x, score, s=70, marker=marker, color=colors[c],
                       edgecolor='black', linewidth=0.5, zorder=4)
            above = ANNOTATE_ABOVE_OVERRIDE.get((y, period, c), ANNOTATE_ABOVE)
            if above:
                y_off, va = 6, 'bottom'
            else:
                y_off, va = -6, 'top'
            ax.annotate(f"{score:.3f}", (x, score),
                        textcoords='offset points', xytext=(0, y_off),
                        ha='center', va=va, fontsize=15,
                        color=colors[c], zorder=5)

    # Training (circles): real scores, one set per year.
    for y in YEARS:
        plot_dots(y, 'train', train_data[y], marker='o')
    # Validation (triangles): 2021 & 2022 only.
    for (period, y), scores in val_data.items():
        plot_dots(y, period, scores, marker='^')

    # ── X axis: month ticks within each segment + year labels ───────────────
    xticks, xticklabels = [], []
    for y in YEARS:
        for m in MONTH_TICKS:
            d = pd.Timestamp(year=y, month=m, day=15)
            xticks.append(to_x(d))
            xticklabels.append(d.strftime('%b'))
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize=15)
    ax.tick_params(axis='x', length=3)

    # Bold year label centered under each segment (axes-y / data-x blended coords).
    trans = ax.get_xaxis_transform()
    for i, y in enumerate(YEARS):
        w = _seg_width(y)
        x_center = i * (w + GAP_DAYS) + w / 2.0
        ax.text(x_center, -0.12, str(y), transform=trans,
                ha='center', va='top', fontsize=15)

    # Limit x to the union of segments (drop dead space at the ends).
    last = len(YEARS) - 1
    x_max = last * (_seg_width(YEARS[last]) + GAP_DAYS) + _seg_width(YEARS[last])
    ax.set_xlim(-GAP_DAYS / 2.0, x_max + GAP_DAYS / 2.0)

    # ── Y axis ───────────────────────────────────────────────────────────────
    all_scores = [v for d in train_data.values() for v in d.values()]
    all_scores += [v for d in val_data.values() for v in d.values()]
    lo, hi = min(all_scores), max(all_scores)
    pad = 0.10 * (hi - lo)
    ax.set_ylim(lo - pad, hi + 2.2 * pad)   # extra headroom for value annotations
    ax.set_ylabel(ylabel, fontsize=15)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)

    # ── Legends ──────────────────────────────────────────────────────────────
    # Main legend (upper left): each entry shows the marker (light grey) first,
    # then its region color box — circle + green = training, triangle + blue.
    train_marker = Line2D([0], [0], marker='o', linestyle='none', color='0.7', markersize=9)
    val_marker = Line2D([0], [0], marker='^', linestyle='none', color='0.7', markersize=9)
    train_key = (train_marker, Patch(facecolor=C_TRAIN, alpha=0.18))
    val_key = (val_marker, Patch(facecolor=C_VAL, alpha=0.25))
    _drop = _DropHandlerLine2D(drop=1.0)
    leg_main = ax.legend(
        handles=[train_key, val_key], labels=['Training', 'Validation'],
        handler_map={tuple: HandlerTuple(ndivide=2, pad=0.4),
                     train_marker: _drop, val_marker: _drop},
        loc='upper left', framealpha=0.9, fontsize=15,
        handlelength=4.0, handleheight=1.3, handletextpad=0.8)
    ax.add_artist(leg_main)  # keep this legend when the cluster legend is added

    # Cluster legend: below the year labels, outside the axes.
    cluster_handles = [
        Line2D([0], [0], marker='o', linestyle='none', color=colors[c],
               markeredgecolor='black', markeredgewidth=0.5, markersize=8,
               label=CLUSTER_NAMES[c])
        for c in CLUSTER_ORDER
    ]
    ax.legend(handles=cluster_handles, loc='upper center',
              bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False, fontsize=15)

    ax.set_title(title)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    pdf_out = os.path.splitext(out_path)[0] + '.pdf'
    fig.savefig(pdf_out, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {out_path}")
    print(f"Saved: {pdf_out}")


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument('--out', type=str,
                        default='plots/validation_scores_2021_2023.png',
                        help='Output PNG path for the combined-metric figure')
    parser.add_argument('--out-wasserstein', type=str,
                        default='plots/validation_wasserstein_2021_2023.png',
                        help='Output PNG path for the Wasserstein-distance figure')
    args = parser.parse_args()

    make_figure(TRAIN_SCORES, VAL_SCORES,
                ylabel='Combined Metric',
                title='AIRL Combined Metric in Testing and Validation',
                out_path=args.out)
    make_figure(TRAIN_WASSERSTEIN_DISTANCE, VAL_WASSERSTEIN,
                ylabel='Wasserstein Distance',
                title='AIRL Wasserstein Distance in Testing and Validation',
                out_path=args.out_wasserstein)


if __name__ == '__main__':
    main()
