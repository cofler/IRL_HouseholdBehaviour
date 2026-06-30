# -*- coding: utf-8 -*-
"""
Plots for consumption (val) and UTCI signals from wip_* CSV data.

Plot 1 – Aggregate signals (separate figure):
  - Mean val across all PODs with ±1 std band over the full period
  - Mean UTCI across all PODs with ±1 std band (if available)

Plot 2 – Example consumption profiles at different temporal scales:
  - Daily:   raw sub-hourly/hourly consumption for N_EXAMPLE_DAYS sampled days
  - Weekly:  daily-aggregated bar chart for N_EXAMPLE_WEEKS sampled weeks
  - Monthly: daily-aggregated line for the whole period, mean±std + sampled pods
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
# Support running from repo root (IRL_SM/) or from scripts/ subdirectory
_data_sibling = os.path.join(SCRIPTS_DIR, "data")
_data_parent  = os.path.join(SCRIPTS_DIR, "..", "data")
DATA_DIR  = _data_sibling  if os.path.isdir(_data_sibling)  else _data_parent
PLOTS_DIR = os.path.join(os.path.dirname(DATA_DIR), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

N_SAMPLE_PODS = 5          # pods shown in example plots
N_EXAMPLE_DAYS = 3         # daily windows (evenly spaced across the period)
N_EXAMPLE_WEEKS = 2        # weekly windows
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------------
for path in [
    os.path.join(DATA_DIR, "wip_with_all_var.csv"),
    os.path.join(DATA_DIR, "wip_with_prices.csv"),
]:
    if os.path.exists(path):
        print(f"Loading: {path}")
        df = pd.read_csv(path, low_memory=False)
        df["time"] = pd.to_datetime(df["time"], format="mixed")
        df["pod"] = df["pod"].astype(str)
        print(f"  {len(df):,} rows, {df['pod'].nunique():,} PODs")
        break
else:
    raise FileNotFoundError(
        "No wip_*.csv found in data/. Run smartmeter_clustering.py first."
    )

has_utci = "UTCI" in df.columns
keep = ["time", "pod", "val"] + (["UTCI"] if has_utci else [])
df = df[keep].copy()
df["val"] = pd.to_numeric(df["val"], errors="coerce")
df = df.dropna(subset=["val"])
if has_utci:
    df["UTCI"] = pd.to_numeric(df["UTCI"], errors="coerce")
df = df.sort_values("time").reset_index(drop=True)

print(f"Time range : {df['time'].min()} → {df['time'].max()}")
print(f"Valid rows : {len(df):,}  |  PODs: {df['pod'].nunique():,}")

# Detect temporal resolution (median gap in hours)
ts = np.sort(df["time"].unique())
med_dt_h = (pd.Series(np.diff(ts)).median() / np.timedelta64(1, "h")) if len(ts) > 1 else 1.0
print(f"Resolution : ~{med_dt_h:.2f} h")

# ---------------------------------------------------------------------------
# HELPER
# ---------------------------------------------------------------------------

def daily_totals(df_in: pd.DataFrame) -> pd.DataFrame:
    """Return daily total consumption per pod. Works with time as column."""
    return (
        df_in.groupby(["pod", pd.Grouper(key="time", freq="D")])["val"]
        .sum()
        .reset_index()
        .rename(columns={"val": "daily_kwh"})
    )

# ---------------------------------------------------------------------------
# PLOT 1 – AGGREGATE SIGNALS (mean ± 1 std across PODs per timestep)
# ---------------------------------------------------------------------------
print("\nComputing per-timestep aggregate statistics …")
agg = df.groupby("time")["val"].agg(["mean", "std"]).reset_index()
agg.columns = ["time", "val_mean", "val_std"]
agg["val_std"] = agg["val_std"].fillna(0)

if has_utci:
    utci_agg = (
        df.dropna(subset=["UTCI"])
        .groupby("time")["UTCI"]
        .agg(["mean", "std"])
        .reset_index()
    )
    utci_agg.columns = ["time", "utci_mean", "utci_std"]
    utci_agg["utci_std"] = utci_agg["utci_std"].fillna(0)

n_panels = 2 if has_utci else 1
fig1, axes = plt.subplots(n_panels, 1, figsize=(16, 4 * n_panels), sharex=True)
if n_panels == 1:
    axes = [axes]

# val panel
ax = axes[0]
ax.plot(agg["time"], agg["val_mean"], color="#2166ac", lw=0.9, label="Mean val")
ax.fill_between(
    agg["time"],
    agg["val_mean"] - agg["val_std"],
    agg["val_mean"] + agg["val_std"],
    alpha=0.22, color="#2166ac", label="±1 std",
)
ax.set_ylabel("Consumption (kWh)", fontsize=11)
ax.set_title("Mean consumption signal across all PODs", fontsize=12)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
ax.tick_params(axis="x", rotation=30)
ax.grid(True, alpha=0.3)

# UTCI panel
if has_utci:
    ax = axes[1]
    ax.plot(utci_agg["time"], utci_agg["utci_mean"], color="#d6604d", lw=0.9)
    ax.fill_between(
        utci_agg["time"],
        utci_agg["utci_mean"] - utci_agg["utci_std"],
        utci_agg["utci_mean"] + utci_agg["utci_std"],
        alpha=0.22, color="#d6604d",
    )
    ax.set_ylabel("UTCI (°C)", fontsize=11)
    ax.set_title("Mean UTCI signal across all PODs", fontsize=12)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, alpha=0.3)

# Single combined legend in the first panel
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
legend_handles = [
    Line2D([0], [0], color="#2166ac", lw=1.5, label="Mean consumption"),
    Patch(facecolor="#2166ac", alpha=0.30, label="±1 std  (consumption)"),
]
if has_utci:
    legend_handles += [
        Line2D([0], [0], color="#d6604d", lw=1.5, label="Mean UTCI"),
        Patch(facecolor="#d6604d", alpha=0.30, label="±1 std  (UTCI)"),
    ]
axes[0].legend(handles=legend_handles, fontsize=9, loc="upper right",
               framealpha=0.85, edgecolor="grey")

fig1.tight_layout(h_pad=3.0)
out1 = os.path.join(PLOTS_DIR, "aggregate_signals.png")
fig1.savefig(out1, dpi=150, bbox_inches="tight")
plt.close(fig1)
print(f"Saved: {out1}")

# ---------------------------------------------------------------------------
# PLOT 2 – EXAMPLE PROFILES AT DAILY / WEEKLY / MONTHLY SCALES
# ---------------------------------------------------------------------------
rng = np.random.default_rng(RANDOM_SEED)

# Prefer pods with near-complete coverage
pod_counts = df.groupby("pod")["time"].count()
full_pods = pod_counts[pod_counts >= 0.95 * pod_counts.max()].index.tolist()
sample_pods = list(
    rng.choice(full_pods, size=min(N_SAMPLE_PODS, len(full_pods)), replace=False)
)
print(f"\nSampled {len(sample_pods)} PODs for example profiles")

# Anonymous labels so no actual identifiers appear in plots
pod_labels = {pod: f"POD {i + 1}" for i, pod in enumerate(sample_pods)}

pod_colors = plt.cm.tab10(np.linspace(0, 1, len(sample_pods)))
df_sample = df[df["pod"].isin(sample_pods)].copy().sort_values("time")

t_min = df["time"].min()
t_max = df["time"].max()
all_days = pd.date_range(t_min.normalize(), t_max.normalize(), freq="D")

# Choose evenly spaced example days and weeks
if len(all_days) >= N_EXAMPLE_DAYS:
    idx = np.linspace(0, len(all_days) - 1, N_EXAMPLE_DAYS, dtype=int)
    example_days = [all_days[i] for i in idx]
else:
    example_days = list(all_days)

mon_starts = pd.date_range(t_min.normalize(), t_max.normalize(), freq="W-MON")
if len(mon_starts) >= N_EXAMPLE_WEEKS:
    idx = np.linspace(0, len(mon_starts) - 1, N_EXAMPLE_WEEKS, dtype=int)
    example_weeks = [mon_starts[i] for i in idx]
else:
    example_weeks = list(mon_starts[:N_EXAMPLE_WEEKS])

ncols = max(N_EXAMPLE_DAYS, N_EXAMPLE_WEEKS)
fig2, axes2 = plt.subplots(3, ncols, figsize=(5 * ncols, 16))
# Hide all axes initially; enable them as needed
for ax_row in axes2:
    for ax in ax_row:
        ax.set_visible(False)

# -------------------------------------------------------------------------
# Row 0 – DAILY: raw time series for one full day per example day
# -------------------------------------------------------------------------
for col_i, day_start in enumerate(example_days):
    day_end = day_start + pd.Timedelta(hours=24) - pd.Timedelta(seconds=1)
    ax = axes2[0, col_i]
    ax.set_visible(True)

    mask = (df_sample["time"] >= day_start) & (df_sample["time"] <= day_end)
    day_df = df_sample[mask]

    for pod_i, pod in enumerate(sample_pods):
        pod_df = day_df[day_df["pod"] == pod].sort_values("time")
        if pod_df.empty:
            continue
        hours = (pod_df["time"] - day_start).dt.total_seconds() / 3600
        ax.plot(hours, pod_df["val"].values,
                color=pod_colors[pod_i], lw=1.2, alpha=0.85,
                label=pod_labels[pod])

    # Mean ± std across sampled pods for this day
    if not day_df.empty:
        piv = day_df.pivot_table(index="time", columns="pod", values="val", aggfunc="mean")
        h = (piv.index - day_start).total_seconds() / 3600
        m = piv.mean(axis=1)
        s = piv.std(axis=1).fillna(0)
        ax.plot(h, m, "k--", lw=1.6, alpha=0.8, label="Mean (sample)")
        ax.fill_between(h, m - s, m + s, color="grey", alpha=0.15)

    ax.set_title(day_start.strftime("%a %d %b %Y"), fontsize=10)
    ax.set_xlabel("Hour of day")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.grid(True, alpha=0.3)
    if col_i == 0:
        ax.set_ylabel("val (kWh)\nDaily scale", fontsize=10)
        ax.legend(fontsize=8, loc="upper right", framealpha=0.85, edgecolor="grey")

# -------------------------------------------------------------------------
# Row 1 – WEEKLY: daily-total bars grouped by day for each example week
# -------------------------------------------------------------------------
for col_i, wk_start in enumerate(example_weeks):
    wk_end = wk_start + pd.Timedelta(days=7) - pd.Timedelta(seconds=1)
    ax = axes2[1, col_i]
    ax.set_visible(True)

    mask = (df_sample["time"] >= wk_start) & (df_sample["time"] <= wk_end)
    wk_df = df_sample[mask].copy()

    if wk_df.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(wk_start.strftime("Week of %d %b"), fontsize=10)
        continue

    wk_daily = daily_totals(wk_df)
    bar_width = 0.8 / max(len(sample_pods), 1)

    for pod_i, pod in enumerate(sample_pods):
        pod_wk = wk_daily[wk_daily["pod"] == pod].sort_values("time")
        if pod_wk.empty:
            continue
        days_offset = (pod_wk["time"] - wk_start).dt.days.values
        x = days_offset + pod_i * bar_width - bar_width * len(sample_pods) / 2
        ax.bar(x, pod_wk["daily_kwh"].values, width=bar_width * 0.9,
               color=pod_colors[pod_i], alpha=0.75, label=pod_labels[pod])

    day_labels = [(wk_start + pd.Timedelta(days=d)).strftime("%a\n%d/%m") for d in range(7)]
    ax.set_xticks(range(7))
    ax.set_xticklabels(day_labels, fontsize=8)
    ax.set_title(
        f"{wk_start.strftime('%d %b')} – {wk_end.strftime('%d %b %Y')}",
        fontsize=10,
    )
    ax.grid(True, alpha=0.3, axis="y")
    if col_i == 0:
        ax.set_ylabel("Daily total (kWh)\nWeekly scale", fontsize=10)
        ax.legend(fontsize=8, loc="upper right", framealpha=0.85, edgecolor="grey")

# -------------------------------------------------------------------------
# Row 2 – MONTHLY: daily-total lines for the whole period
# -------------------------------------------------------------------------
# Span the monthly axes across all columns
ax_m = axes2[2, 0]
ax_m.set_visible(True)

# Mean ± std across ALL pods (daily totals)
all_daily = daily_totals(df)
agg_daily = all_daily.groupby("time")["daily_kwh"].agg(["mean", "std"]).reset_index()
agg_daily["std"] = agg_daily["std"].fillna(0)

ax_m.fill_between(
    agg_daily["time"],
    agg_daily["mean"] - agg_daily["std"],
    agg_daily["mean"] + agg_daily["std"],
    color="grey", alpha=0.18, label="±1 std (all PODs)",
)
ax_m.plot(agg_daily["time"], agg_daily["mean"], "k-", lw=1.8, label="Mean (all PODs)")

# Sampled pod daily totals
sample_daily = daily_totals(df_sample)
for pod_i, pod in enumerate(sample_pods):
    pod_mo = sample_daily[sample_daily["pod"] == pod].sort_values("time")
    if pod_mo.empty:
        continue
    ax_m.plot(pod_mo["time"], pod_mo["daily_kwh"],
              color=pod_colors[pod_i], lw=1.0, alpha=0.75,
              label=pod_labels[pod])

ax_m.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax_m.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
ax_m.tick_params(axis="x", rotation=30)
ax_m.set_ylabel("Daily total (kWh)\nMonthly scale", fontsize=10)
ax_m.set_title("Monthly view – daily consumption", fontsize=10)
ax_m.legend(fontsize=8, ncol=2, loc="upper right", framealpha=0.85, edgecolor="grey")
ax_m.grid(True, alpha=0.3)

fig2.suptitle("Consumption profiles — daily / weekly / monthly scale", fontsize=13)
fig2.subplots_adjust(hspace=0.50, wspace=0.30, top=0.94)

# Stretch monthly axis to span all columns (after subplots_adjust)
pos0 = axes2[2, 0].get_position()
pos_last = axes2[2, -1].get_position()
ax_m.set_position([pos0.x0, pos0.y0, pos_last.x1 - pos0.x0, pos0.height])

out2 = os.path.join(PLOTS_DIR, "consumption_profiles.png")
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close(fig2)
print(f"Saved: {out2}")
print("Done.")
