"""
figure_style.py — shared plot styling for the AC-ownership figure set.

Single source of truth so every figure produced by analyze_ac_uptake.py and
plot_ac_ownership_map.py looks coherent: same serif/Cambria font face and text that
renders at the same visual size once each figure is scaled to single-column width in
LaTeX.

Why scale by figure WIDTH: LaTeX rescales every \\includegraphics to the column width,
so a 5"-wide bar chart is magnified while a 20"-wide map is shrunk. To make text land at
the same on-page size, the *native* point size must be proportional to the figure's total
width. The rates below are anchored to a 22"-wide reference figure (4 x 5.5") with
title 21 / axis-label 18 / tick ~14.4 pt.

Usage:
    from figure_style import apply_base_style, set_panel_scale, GRID_ALPHA, DPI
    apply_base_style()                      # once per script
    ...
    fs = set_panel_scale(fig_width_in)      # right before each plt.subplots(...)
    fig, ax = plt.subplots(figsize=(fig_width_in, h))
    # titles/labels/ticks/legends/suptitle now inherit the scaled size;
    # use fs["annot"] etc. for the few call sites that must pass fontsize explicitly.
"""

import matplotlib.pyplot as plt

# Rates are "points per inch of total figure width", anchored to the 22"-wide reference.
_RATES = dict(title=21 / 22, label=18 / 22, tick=14.4 / 22, legend=13 / 22, annot=10 / 22)

GRID_ALPHA = 0.3
DPI = 300


def apply_base_style():
    """Call once per script: serif/Cambria font family (DejaVu Serif fallback)."""
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Cambria", "Times New Roman", "DejaVu Serif"]


def fontsizes(fig_width_in):
    """Point sizes for a figure of the given total width (inches)."""
    return {k: r * fig_width_in for k, r in _RATES.items()}


def set_panel_scale(fig_width_in):
    """Push width-scaled sizes into rcParams so set_title / set_xlabel / set_ylabel /
    legend / suptitle inherit them automatically. Call right before plt.subplots for
    each figure. Returns the fontsizes dict for the few explicit-size call sites
    (inline annotations, colorbar labels)."""
    fs = fontsizes(fig_width_in)
    plt.rcParams.update({
        "axes.titlesize":   fs["title"],
        "axes.labelsize":   fs["label"],
        "xtick.labelsize":  fs["tick"],
        "ytick.labelsize":  fs["tick"],
        "legend.fontsize":  fs["legend"],
        "figure.titlesize": fs["title"],
    })
    return fs
