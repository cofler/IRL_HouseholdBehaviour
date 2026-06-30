"""
analyze_ac_uptake.py

Model AC ownership uptake across 2021-2023 using household context variables.
Estimates uptake rates by year, identifies which context variables drive faster
AC adoption, and produces summary CSVs and plots.

Usage (run from repo root):
    python scripts/analyze_ac_uptake.py
    python scripts/analyze_ac_uptake.py --data-dir data/ --out-dir data/ --years 2021 2022 2023
"""

import matplotlib
matplotlib.use("Agg")

import argparse
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(__file__))
from figure_style import apply_base_style, set_panel_scale, GRID_ALPHA, DPI

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

apply_base_style()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BRACKETS = ["less_10k", "10k_15k", "15k_26k", "26k_55k", "55k_75k", "75k_120k", "more_120k"]
FEATURES = ["mean_income", "urbanization", "GVI_mean", "vintage_mean", "lat"]
FEATURE_LABELS = {
    "mean_income":  "Mean income (€)",
    "urbanization": "Urbanization",
    "GVI_mean":     "Green View Index",
    "vintage_mean": "Building vintage",
    "lat":          "Latitude",
}
YEAR_COLORS = {2021: "#4e79a7", 2022: "#f28e2b", 2023: "#e15759"}

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Analyse AC ownership uptake across years")
parser.add_argument("--data-dir", default="data/")
parser.add_argument("--out-dir",  default="data/")
parser.add_argument("--years",    type=int, nargs="+", default=[2021, 2022, 2023])
parser.add_argument("--cluster-data-dir", default="data/",
                    help="Directory holding cluster_*_ac_ctx.csv and subcluster_*_ac_ctx.csv files")
parser.add_argument("--summer-periods", nargs="+",
                    default=["202105_202107", "202205_202207", "202305_202307"],
                    help="Summer period tokens (one per year in --years) used to glob cluster CSVs")
args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_ac_ownership(year: int, data_dir: str):
    path = os.path.join(data_dir, f"ac_ownership_{year}.csv")
    if not os.path.exists(path):
        print(f"  WARNING: {path} not found — skipping year {year}")
        return None
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df["has_ac"]     = df["has_ac"].astype(str).str.lower()
    df["has_ac_bin"] = (df["has_ac"] == "true").astype(int)
    df["year"]       = year
    df.index.name    = "pod"
    return df.reset_index()


def load_context(year: int, data_dir: str):
    path = os.path.join(data_dir, f"dem_contextvariables_{year}.csv")
    if not os.path.exists(path):
        print(f"  WARNING: {path} not found — skipping year {year}")
        return None
    df = pd.read_csv(path)
    df["pod"] = df["pod"].astype(str)
    # Raw dem_contextvariables CSVs contain duplicate rows per pod; the
    # clustering pipeline (scripts/smartmeter_clustering.py) dedupes the same way.
    # Without this, every per-year merge below explodes and downstream regressions
    # silently overweight duplicated pods.
    n_before = len(df)
    df = df.drop_duplicates("pod")
    if len(df) != n_before:
        print(f"  {year}: dropped {n_before - len(df):,} duplicate pod rows from context")
    return df


def compute_mean_income(ctx, year: int):
    freq_cols = [f"freq_{b}_{year}" for b in BRACKETS]
    mean_cols = [f"mean_{b}" for b in BRACKETS]
    missing = [c for c in freq_cols + mean_cols if c not in ctx.columns]
    if missing:
        print(f"  WARNING: missing income columns for {year}: {missing}")
        return pd.Series(np.nan, index=ctx.index)
    numerator   = sum(ctx[fc] * ctx[mc] for fc, mc in zip(freq_cols, mean_cols))
    denominator = (ctx["total"].replace(0, np.nan)
                   if "total" in ctx.columns
                   else sum(ctx[fc] for fc in freq_cols))
    return numerator / denominator

# ---------------------------------------------------------------------------
# Build panel
# ---------------------------------------------------------------------------

print("Loading data ...")
frames = []
years_loaded = []

for year in args.years:
    ac  = load_ac_ownership(year, args.data_dir)
    ctx = load_context(year, args.data_dir)
    if ac is None or ctx is None:
        continue
    ctx["mean_income"] = compute_mean_income(ctx, year)
    keep_cols = ["pod"] + [f for f in FEATURES if f in ctx.columns]
    merged = ac.merge(ctx[keep_cols], on="pod", how="inner")
    frames.append(merged)
    years_loaded.append(year)
    n_ac = merged["has_ac_bin"].sum()
    print(f"  {year}: {len(merged):,} pods  |  AC: {n_ac:,} ({n_ac/len(merged)*100:.1f}%)")

if not frames:
    sys.exit("ERROR: No data loaded. Check --data-dir and --years.")

panel = pd.concat(frames, ignore_index=True)

# Add quintile labels per feature (used later in several analyses)
for feat in FEATURES:
    if feat in panel.columns and not panel[feat].isna().all():
        panel[f"_q_{feat}"] = pd.qcut(
            panel[feat], q=5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], duplicates="drop"
        )

panel.to_csv(os.path.join(args.out_dir, "ac_panel.csv"), index=False)
print(f"\nPanel: {len(panel):,} rows  |  {panel['pod'].nunique():,} unique pods  |  years: {years_loaded}")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def wilson_ci(n_pos, n_total, alpha=0.05):
    if n_total == 0:
        return np.nan, np.nan
    z   = stats.norm.ppf(1 - alpha / 2)
    p   = n_pos / n_total
    den = 1 + z ** 2 / n_total
    ctr = (p + z ** 2 / (2 * n_total)) / den
    moe = z * np.sqrt(p * (1 - p) / n_total + z ** 2 / (4 * n_total ** 2)) / den
    return max(0.0, ctr - moe), min(1.0, ctr + moe)


def fit_logit(y, X_scaled, feature_names):
    """Logistic regression. Prefers statsmodels (proper CIs), falls back to sklearn."""
    try:
        import statsmodels.api as sm
        Xc  = sm.add_constant(X_scaled, has_constant="add")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sm.Logit(y, Xc).fit(disp=False, maxiter=300)
        conf = res.conf_int()
        rows = []
        for i, fname in enumerate(["const"] + feature_names):
            coef = res.params.iloc[i]
            lo, hi = conf.iloc[i, 0], conf.iloc[i, 1]
            rows.append({"feature": fname, "coef": coef, "se": res.bse.iloc[i],
                         "pvalue": res.pvalues.iloc[i],
                         "OR": np.exp(coef), "OR_ci_lo": np.exp(lo), "OR_ci_hi": np.exp(hi)})
        return pd.DataFrame(rows), "statsmodels"
    except ImportError:
        from sklearn.linear_model import LogisticRegression
        lr   = LogisticRegression(max_iter=500, solver="lbfgs", C=1e6).fit(X_scaled, y)
        rows = [{"feature": fname, "coef": c, "se": np.nan, "pvalue": np.nan,
                 "OR": np.exp(c), "OR_ci_lo": np.nan, "OR_ci_hi": np.nan}
                for fname, c in zip(feature_names, lr.coef_[0])]
        return pd.DataFrame(rows), "sklearn"

# ---------------------------------------------------------------------------
# Descriptive rates
# ---------------------------------------------------------------------------

print("\nComputing descriptive rates ...")

# Overall AC rate per year
rate_rows = []
for year in years_loaded:
    sub   = panel[panel["year"] == year]
    n_ac  = int(sub["has_ac_bin"].sum())
    n_tot = len(sub)
    lo, hi = wilson_ci(n_ac, n_tot)
    rate_rows.append({"year": year, "n_total": n_tot, "n_ac": n_ac,
                      "rate": n_ac / n_tot, "ci_lo": lo, "ci_hi": hi})

rates_df = pd.DataFrame(rate_rows)
rates_df.to_csv(os.path.join(args.out_dir, "ac_ownership_rates_by_year.csv"), index=False)

# AC rate per context variable quintile × year
ctx_rate_rows = []
for feat in FEATURES:
    q_col = f"_q_{feat}"
    if q_col not in panel.columns:
        continue
    for year in years_loaded:
        sub = panel[panel["year"] == year]
        for q_label, grp in sub.groupby(q_col, observed=True):
            n_ac  = int(grp["has_ac_bin"].sum())
            n_tot = len(grp)
            lo, hi = wilson_ci(n_ac, n_tot)
            ctx_rate_rows.append({"feature": feat, "quintile": q_label, "year": year,
                                  "n_total": n_tot, "n_ac": n_ac,
                                  "rate": n_ac / n_tot, "ci_lo": lo, "ci_hi": hi})

ctx_df = pd.DataFrame(ctx_rate_rows)

# Year-over-year delta per (feature, quintile, transition).
# Kept as a separate frame: merging it back into ctx_df on (feature, quintile)
# would multiply ctx_df by the number of transitions (2 with 3 years), which
# later breaks downstream plots that assume one row per (feature, year, quintile).
yoy_rows = []
for feat in FEATURES:
    sub_f = ctx_df[ctx_df["feature"] == feat]
    for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        sub_q = sub_f[sub_f["quintile"] == q].set_index("year")["rate"]
        for i in range(len(years_loaded) - 1):
            y0, y1 = years_loaded[i], years_loaded[i + 1]
            if y0 in sub_q.index and y1 in sub_q.index:
                yoy_rows.append({"feature": feat, "quintile": q,
                                 "transition": f"{y0}→{y1}",
                                 "delta_rate": sub_q[y1] - sub_q[y0]})

yoy_df = pd.DataFrame(yoy_rows)
ctx_df.to_csv(os.path.join(args.out_dir, "ac_uptake_by_context.csv"), index=False)
if not yoy_df.empty:
    yoy_df.to_csv(os.path.join(args.out_dir, "ac_uptake_by_context_yoy.csv"), index=False)

# ---------------------------------------------------------------------------
# Regression setup
# ---------------------------------------------------------------------------

# Fit scaler on the complete panel (all years), only on complete rows
avail_feats = [f for f in FEATURES if f in panel.columns]
feat_mask   = panel[avail_feats].notna().all(axis=1)
panel_clean = panel[feat_mask].copy().reset_index(drop=True)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(panel_clean[avail_feats].values)

# ---------------------------------------------------------------------------
# Cross-sectional logistic regression (one model per year)
# ---------------------------------------------------------------------------

print("\nFitting cross-sectional logistic regression per year ...")
cs_frames = []

for year in years_loaded:
    mask = panel_clean["year"] == year
    y    = panel_clean.loc[mask, "has_ac_bin"].values
    X    = X_scaled[mask.values]
    if y.sum() == 0 or y.mean() == 1.0:
        print(f"  {year}: degenerate outcome — skipping")
        continue
    res_df, backend = fit_logit(y, X, avail_feats)
    res_df["year"]  = year
    cs_frames.append(res_df)
    print(f"  {year}: fitted ({backend})  n={mask.sum():,}  AC={y.mean()*100:.1f}%")

cs_df = pd.DataFrame()
if cs_frames:
    cs_df = pd.concat(cs_frames, ignore_index=True)
    cs_df.to_csv(os.path.join(args.out_dir, "ac_model_crosssectional.csv"), index=False)

# ---------------------------------------------------------------------------
# Pooled panel model with year × context interactions
# ---------------------------------------------------------------------------

print("\nFitting pooled panel model with year interactions ...")

pool     = panel_clean.copy()
base_yr  = years_loaded[0]
year_dummies = []
for year in years_loaded[1:]:
    col = f"year_{year}"
    pool[col] = (pool["year"] == year).astype(float)
    year_dummies.append(col)

# Feature matrix: [context(scaled)] + for each year dummy: [dummy, dummy×feat...]
X_ctx_df        = pd.DataFrame(X_scaled, columns=avail_feats)
pool_feat_names = list(avail_feats)
X_pool_parts = [X_ctx_df]

for yd in year_dummies:
    pool_feat_names.append(yd)
    X_pool_parts.append(pool[[yd]].reset_index(drop=True))
    for feat in avail_feats:
        col = f"{yd}×{feat}"
        pool_feat_names.append(col)
        X_pool_parts.append(pd.Series(pool[yd].values * X_ctx_df[feat].values, name=col))

X_pool = pd.concat(X_pool_parts, axis=1).values
y_pool = pool["has_ac_bin"].values

pool_res, backend = fit_logit(y_pool, X_pool, pool_feat_names)
pool_res.to_csv(os.path.join(args.out_dir, "ac_model_pooled.csv"), index=False)
print(f"  Pooled model: n={len(y_pool):,}  AC={y_pool.mean()*100:.1f}%  ({backend})")

# ---------------------------------------------------------------------------
# Transition model: P(no_AC → AC | context)
# ---------------------------------------------------------------------------

print("\nFitting transition model ...")
trans_frames = []
trans_ctx_rows = []

for i in range(len(years_loaded) - 1):
    y0, y1 = years_loaded[i], years_loaded[i + 1]
    ac0 = panel_clean[panel_clean["year"] == y0][["pod", "has_ac_bin"] + avail_feats].copy()
    ac1 = panel_clean[panel_clean["year"] == y1][["pod", "has_ac_bin"]].copy()
    merged_t  = ac0.merge(ac1, on="pod", suffixes=("_t0", "_t1"))
    at_risk   = merged_t[merged_t["has_ac_bin_t0"] == 0].dropna(subset=avail_feats).copy()
    at_risk["uptake"] = (at_risk["has_ac_bin_t1"] == 1).astype(int)
    n_risk   = len(at_risk)
    n_uptake = int(at_risk["uptake"].sum())
    print(f"  {y0}→{y1}:  at risk={n_risk:,}  uptake={n_uptake:,} ({n_uptake/max(n_risk,1)*100:.1f}%)")

    if n_uptake >= 5 and n_uptake < n_risk:
        X_t  = scaler.transform(at_risk[avail_feats].values)
        y_t  = at_risk["uptake"].values
        r_t, bk = fit_logit(y_t, X_t, avail_feats)
        r_t["transition"] = f"{y0}→{y1}"
        r_t["n_at_risk"]  = n_risk
        r_t["n_uptake"]   = n_uptake
        trans_frames.append(r_t)

    # Quintile-level uptake rates for the transition plot
    for feat in avail_feats:
        q_col = f"_q_{feat}"
        if q_col not in panel.columns:
            continue
        pod_to_q = panel_clean[panel_clean["year"] == y0].set_index("pod")[q_col]
        at_risk["_q"] = at_risk["pod"].map(pod_to_q)
        for q_label, grp in at_risk.groupby("_q", observed=True):
            n_r = len(grp)
            n_u = int(grp["uptake"].sum())
            lo, hi = wilson_ci(n_u, n_r)
            trans_ctx_rows.append({"feature": feat, "quintile": q_label,
                                   "transition": f"{y0}→{y1}",
                                   "n_at_risk": n_r, "n_uptake": n_u,
                                   "uptake_rate": n_u / max(n_r, 1),
                                   "ci_lo": lo, "ci_hi": hi})

trans_df = pd.DataFrame()
if trans_frames:
    trans_df = pd.concat(trans_frames, ignore_index=True)
    trans_df.to_csv(os.path.join(args.out_dir, "ac_model_transitions.csv"), index=False)

trans_ctx_df = pd.DataFrame(trans_ctx_rows)

# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _bar_with_ci(ax, x_pos, rates, ci_lo, ci_hi, color, width, label=None, zorder=2):
    ax.bar(x_pos, rates, width=width, color=color, label=label, zorder=zorder)
    def _safe_err(a, b):
        return [max(x - y, 0) if not (np.isnan(x) or np.isnan(y)) else 0
                for x, y in zip(a, b)]
    err_lo = _safe_err(rates, ci_lo)
    err_hi = _safe_err(ci_hi, rates)
    ax.errorbar(x_pos, rates, yerr=[err_lo, err_hi],
                fmt="none", color="black", capsize=2, linewidth=1, zorder=zorder + 1)


def _or_row(ax, or_val, ci_lo, ci_hi, y_pos, color, label=None):
    lo_err = max(or_val - ci_lo, 0) if not np.isnan(ci_lo) else 0
    hi_err = max(ci_hi - or_val, 0) if not np.isnan(ci_hi) else 0
    ax.errorbar(or_val, y_pos, xerr=[[lo_err], [hi_err]],
                fmt="o", color=color, capsize=4, markersize=5)


# ---------------------------------------------------------------------------
# Plot 1: Overall AC rate by year
# ---------------------------------------------------------------------------

print("\nGenerating plots ...")

# Shown at ~0.7 column width (not full width), so bump text +50% to stay coherent
# with the full-width figures: 5" * 1.5 = 7.5" effective for the font scaling only.
fs = set_panel_scale(5 * 1.5)
fig, ax = plt.subplots(figsize=(5, 4))
yrs  = [r["year"] for r in rate_rows]
rts  = [r["rate"] * 100 for r in rate_rows]
los  = [r["ci_lo"] * 100 for r in rate_rows]
his  = [r["ci_hi"] * 100 for r in rate_rows]
cols = [YEAR_COLORS.get(y, "#888") for y in yrs]
bars = ax.bar(yrs, rts, color=cols, width=0.5, zorder=2)
ax.errorbar(yrs, rts, yerr=[np.array(rts) - np.array(los), np.array(his) - np.array(rts)],
            fmt="none", color="black", capsize=5, linewidth=1.5, zorder=3)
for bar, v in zip(bars, rts):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
            f"{v:.1f}%", ha="center", va="bottom", fontsize=fs["annot"])
ax.set_xticks(yrs)
ax.set_xlabel("Year")
ax.set_ylabel("AC ownership rate (%)")
ax.set_title("AC Ownership Rate by Year")
ax.set_ylim(0, max(rts) * 1.25)
ax.grid(axis="y", alpha=GRID_ALPHA)
fig.tight_layout()
fig.savefig(os.path.join(args.out_dir, "ac_rate_by_year.png"), dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------------------
# Plot 2: Rate by context feature × year (one plot per feature)
# ---------------------------------------------------------------------------

QUINTILES = ["Q1", "Q2", "Q3", "Q4", "Q5"]

for feat in avail_feats:
    sub = ctx_df[ctx_df["feature"] == feat]
    if sub.empty:
        continue
    n_yrs = len(years_loaded)
    width = 0.65 / n_yrs
    set_panel_scale(7)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(QUINTILES))
    for j, year in enumerate(years_loaded):
        ys = sub[sub["year"] == year].set_index("quintile")
        rts_q  = [ys.loc[q, "rate"]  * 100 if q in ys.index else np.nan for q in QUINTILES]
        los_q  = [ys.loc[q, "ci_lo"] * 100 if q in ys.index else np.nan for q in QUINTILES]
        his_q  = [ys.loc[q, "ci_hi"] * 100 if q in ys.index else np.nan for q in QUINTILES]
        offset = (j - n_yrs / 2 + 0.5) * width
        _bar_with_ci(ax, x + offset, rts_q, los_q, his_q,
                     YEAR_COLORS.get(year, "#888"), width, label=str(year))
    ax.set_xticks(x)
    ax.set_xticklabels(QUINTILES)
    ax.set_xlabel(f"{FEATURE_LABELS[feat]} quintile  (Q1 = lowest)")
    ax.set_ylabel("AC ownership rate (%)")
    ax.set_title(f"AC Ownership by {FEATURE_LABELS[feat]}")
    ax.legend(title="Year", bbox_to_anchor=(1, 1), loc="upper left")
    ax.grid(axis="y", alpha=GRID_ALPHA)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, f"ac_rate_by_context_{feat}.png"), dpi=DPI)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Plot 2b: Combined panel of all context features (one subplot per feature)
# ---------------------------------------------------------------------------

ctx_feats = [f for f in avail_feats if not ctx_df[ctx_df["feature"] == f].empty]
if ctx_feats:
    ncols = min(3, len(ctx_feats))
    nrows = int(np.ceil(len(ctx_feats) / ncols))
    n_yrs = len(years_loaded)
    width = 0.65 / n_yrs
    x = np.arange(len(QUINTILES))
    set_panel_scale(5 * ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.8 * nrows),
                             squeeze=False)
    axes_flat = axes.flatten()
    for ax, feat in zip(axes_flat, ctx_feats):
        sub = ctx_df[ctx_df["feature"] == feat]
        for j, year in enumerate(years_loaded):
            ys = sub[sub["year"] == year].set_index("quintile")
            rts_q = [ys.loc[q, "rate"]  * 100 if q in ys.index else np.nan for q in QUINTILES]
            los_q = [ys.loc[q, "ci_lo"] * 100 if q in ys.index else np.nan for q in QUINTILES]
            his_q = [ys.loc[q, "ci_hi"] * 100 if q in ys.index else np.nan for q in QUINTILES]
            offset = (j - n_yrs / 2 + 0.5) * width
            _bar_with_ci(ax, x + offset, rts_q, los_q, his_q,
                         YEAR_COLORS.get(year, "#888"), width, label=str(year))
        ax.set_xticks(x)
        ax.set_xticklabels(QUINTILES)
        ax.set_xlabel(f"{FEATURE_LABELS[feat]} quintile  (Q1 = lowest)")
        ax.set_ylabel("AC ownership rate (%)")
        ax.set_title(FEATURE_LABELS[feat])
        ax.grid(axis="y", alpha=GRID_ALPHA)
    for ax in axes_flat[len(ctx_feats):]:
        ax.set_visible(False)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Year", loc="upper right")
    fig.suptitle("AC Ownership Rate by Context Quintile")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(args.out_dir, "ac_rate_by_context_combined.png"), dpi=DPI)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Plot 6: Transition rates by context feature × quintile
# ---------------------------------------------------------------------------

if not trans_ctx_df.empty:
    valid_ft = [f for f in avail_feats if f in trans_ctx_df["feature"].values]
    if valid_ft:
        trans_list = sorted(trans_ctx_df["transition"].unique())
        nf = len(valid_ft)
        set_panel_scale(4 * nf)
        fig, axes = plt.subplots(1, nf, figsize=(4 * nf, 4), sharey=False)
        if nf == 1:
            axes = [axes]
        t_colors = ["#4e79a7", "#f28e2b"]
        for ax, feat in zip(axes, valid_ft):
            sub = trans_ctx_df[trans_ctx_df["feature"] == feat]
            x   = np.arange(len(QUINTILES))
            nt  = len(trans_list)
            w   = 0.65 / nt
            for j, trans in enumerate(trans_list):
                ts     = sub[sub["transition"] == trans].set_index("quintile")
                rts_q  = [ts.loc[q, "uptake_rate"] * 100 if q in ts.index else np.nan for q in QUINTILES]
                los_q  = [ts.loc[q, "ci_lo"] * 100 if q in ts.index else np.nan for q in QUINTILES]
                his_q  = [ts.loc[q, "ci_hi"] * 100 if q in ts.index else np.nan for q in QUINTILES]
                offset = (j - nt / 2 + 0.5) * w
                _bar_with_ci(ax, x + offset, rts_q, los_q, his_q,
                             t_colors[j % len(t_colors)], w, label=trans)
            ax.set_xticks(x)
            ax.set_xticklabels(QUINTILES)
            ax.set_xlabel(f"{FEATURE_LABELS[feat]} quintile")
            ax.set_ylabel("Uptake rate (%)")
            ax.set_title(FEATURE_LABELS[feat])
            ax.legend()
            ax.grid(axis="y", alpha=GRID_ALPHA)
        fig.suptitle("AC Uptake Rate (no AC → AC) by Context Quintile and Period")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "ac_transition_rates_by_context.png"), dpi=DPI)
        plt.close(fig)

# ---------------------------------------------------------------------------
# Plot 7: Spatial scatter (lon × lat, coloured by has_ac)
# ---------------------------------------------------------------------------

if "lat" in panel.columns and "lon" in panel.columns:
    n_sp  = len(years_loaded)
    set_panel_scale(4 * n_sp)
    fig, axes = plt.subplots(1, n_sp, figsize=(4 * n_sp, 4), sharey=True, sharex=True)
    if n_sp == 1:
        axes = [axes]
    for ax, year in zip(axes, years_loaded):
        sub    = panel[panel["year"] == year].dropna(subset=["lat", "lon"])
        no_ac  = sub[sub["has_ac_bin"] == 0]
        has_ac = sub[sub["has_ac_bin"] == 1]
        ax.scatter(no_ac["lon"], no_ac["lat"], s=0.5, alpha=0.08,
                   color="#aec6e8", rasterized=True, label="No AC")
        ax.scatter(has_ac["lon"], has_ac["lat"], s=0.5, alpha=0.25,
                   color="#e74c3c", rasterized=True, label="AC")
        rate = sub["has_ac_bin"].mean() * 100
        ax.set_title(f"{year}  ({rate:.1f}% AC)")
        ax.set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    axes[-1].legend(markerscale=8, loc="upper left",
                    handles=[
                        plt.Line2D([0], [0], marker="o", color="w",
                                   markerfacecolor="#e74c3c", markersize=6, label="AC"),
                        plt.Line2D([0], [0], marker="o", color="w",
                                   markerfacecolor="#aec6e8", markersize=6, label="No AC"),
                    ])
    fig.suptitle("Geographic Distribution of AC Ownership")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "ac_spatial_rate.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------------------
# Per-cluster AC uptake evolution (2021-2023)
# ---------------------------------------------------------------------------
# Cluster CSVs are used ONLY for pod membership: AC_ownership inside cluster
# CSVs is fixed at 2021 reference (see scripts/smartmeter_clustering.py).
# Year-specific AC ownership comes from the `panel` built above.
# Colors match the cluster-comparison figures.

import colorsys

# Parent cluster colors matching the cluster-comparison palette.
CLUSTER_GROUPS = [
    ("High-consumption",  "cluster_2_{P}_ac_ctx.csv",          "#7B1537"),
    ("Intermediate-consumption",  "cluster_9_{P}_ac_ctx.csv",          "#A48AD3FF"),
    ("Rural low-consumption",  "cluster_1_{P}_ac_ctx.csv",          "#246843"),
    ("Urban low-consumption", "cluster_10_{P}_ac_ctx.csv",         "#40007F"),
    ("High-consumption evening-high",    "subcluster_cl2_sc4_{P}_ac_ctx.csv", None),
    ("High-consumption afternoon-high",    "subcluster_cl2_sc6_{P}_ac_ctx.csv", None),
]


# Shade the parent palette into n=2 subcluster tints around cluster 2.
# Subclusters are ordered by sc number → sc4 (darker, i=0), sc6 (lighter, i=1).
_SC_HUE_SPREAD  = 0.078
_SC_LIGHT_RANGE = (0.45, 0.90)
_SC_SAT         = 0.72
_sc_base_h      = colorsys.rgb_to_hls(*[int("7B1537"[i:i+2], 16) / 255 for i in (0, 2, 4)])[0]
_sc_pairs       = [(g[0], g[1]) for g in CLUSTER_GROUPS if g[2] is None]
for _i, (_label, _) in enumerate(_sc_pairs):
    _t  = _i / max(len(_sc_pairs) - 1, 1)
    _hh = (_sc_base_h + (_t - 0.5) * _SC_HUE_SPREAD) % 1.0
    _ll = _SC_LIGHT_RANGE[0] + _t * (_SC_LIGHT_RANGE[1] - _SC_LIGHT_RANGE[0])
    _r, _g, _b = colorsys.hls_to_rgb(_hh, _ll, _SC_SAT)
    _hex = "#{:02X}{:02X}{:02X}".format(int(_r * 255), int(_g * 255), int(_b * 255))
    for _idx, _grp in enumerate(CLUSTER_GROUPS):
        if _grp[0] == _label:
            CLUSTER_GROUPS[_idx] = (_grp[0], _grp[1], _hex)


def _norm_pod(p):
    s = str(p).strip()
    return s[:-2] if s.endswith(".0") else s


def _load_cluster_pods(path):
    """Read only the pod-index column from a cluster_*_ac_ctx.csv (2-row MultiIndex header)."""
    s = pd.read_csv(path, skiprows=2, usecols=[0], header=None)[0].dropna().astype(str)
    s = s.map(_norm_pod)
    return set(s[~s.isin({"", "nan", "pod"})].tolist())


print("\nComputing per-cluster AC uptake evolution ...")

cluster_rate_rows = []
group_pods_map    = {}

for label, fname_template, color in CLUSTER_GROUPS:
    files_found = []
    pod_sets    = []
    for period in args.summer_periods:
        path = os.path.join(args.cluster_data_dir, fname_template.format(P=period))
        if os.path.exists(path):
            files_found.append(path)
            pod_sets.append(_load_cluster_pods(path))
        else:
            print(f"  WARNING: {path} not found")

    if len(files_found) < 2:
        print(f"  {label}: only {len(files_found)} period file(s) — skipping")
        continue

    group_pods = set.intersection(*pod_sets)
    group_pods_map[label] = group_pods
    print(f"  {label}: pods intersected across {len(files_found)} periods = {len(group_pods):,}")

    panel_pods_norm = panel["pod"].map(_norm_pod)
    pod_mask = panel_pods_norm.isin(group_pods)
    for year in years_loaded:
        sub   = panel[pod_mask & (panel["year"] == year)]
        n_tot = len(sub)
        n_ac  = int(sub["has_ac_bin"].sum()) if n_tot > 0 else 0
        lo, hi = wilson_ci(n_ac, n_tot)
        cluster_rate_rows.append({
            "cluster_label": label, "year": year,
            "n_total": n_tot, "n_ac": n_ac,
            "rate":  n_ac / n_tot if n_tot > 0 else np.nan,
            "ci_lo": lo, "ci_hi": hi,
        })

cluster_rate_df = pd.DataFrame(cluster_rate_rows)

if not cluster_rate_df.empty:
    cluster_rate_df.to_csv(os.path.join(args.out_dir, "ac_uptake_by_cluster.csv"), index=False)

    active_groups = [g for g in CLUSTER_GROUPS if g[0] in cluster_rate_df["cluster_label"].values]
    n_grp         = len(active_groups)
    width         = 0.85 / max(n_grp, 1)
    x             = np.arange(len(years_loaded))

    fig_w = max(7, 1.2 * len(years_loaded) + 2 + 0.4 * n_grp)
    set_panel_scale(fig_w)
    fig, ax = plt.subplots(figsize=(fig_w, 4.5))
    for j, (label, _, color) in enumerate(active_groups):
        sub    = cluster_rate_df[cluster_rate_df["cluster_label"] == label].set_index("year")
        rts_y  = [sub.loc[y, "rate"]  * 100 if y in sub.index else np.nan for y in years_loaded]
        los_y  = [sub.loc[y, "ci_lo"] * 100 if y in sub.index else np.nan for y in years_loaded]
        his_y  = [sub.loc[y, "ci_hi"] * 100 if y in sub.index else np.nan for y in years_loaded]
        offset = (j - n_grp / 2 + 0.5) * width
        _bar_with_ci(ax, x + offset, rts_y, los_y, his_y, color, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years_loaded])
    ax.set_xlabel("Year")
    ax.set_ylabel("AC ownership rate (%)")
    ax.set_title("AC Ownership Evolution by Cluster")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=GRID_ALPHA)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "ac_uptake_by_cluster.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------------------
# Stdout summary
# ---------------------------------------------------------------------------

print("\n" + "=" * 64)
print("  AC Uptake Analysis — Summary")
print("=" * 64)
print(f"  Years:        {years_loaded}")
print(f"  Unique pods:  {panel['pod'].nunique():,}")
print()
for r in rate_rows:
    print(f"  {r['year']}: AC rate = {r['rate']*100:.1f}%"
          f"  [{r['ci_lo']*100:.1f}%–{r['ci_hi']*100:.1f}%]"
          f"  (n={r['n_total']:,})")

if not trans_df.empty:
    print("\n  Transition (uptake) rates:")
    for trans, grp in trans_df.drop_duplicates("transition").groupby("transition"):
        n_r = grp["n_at_risk"].iloc[0]
        n_u = grp["n_uptake"].iloc[0]
        print(f"    {trans}: {n_u:,}/{n_r:,} = {n_u/max(n_r,1)*100:.2f}%")

if not cs_df.empty:
    last_yr  = years_loaded[-1]
    top      = (cs_df[(cs_df["year"] == last_yr) & cs_df["feature"].isin(avail_feats)]
                .sort_values("OR", ascending=False))
    print(f"\n  Top predictors of AC ownership in {last_yr} (by OR):")
    for _, row in top.iterrows():
        pstr = f"  p={row['pvalue']:.3f}" if not np.isnan(row.get("pvalue", np.nan)) else ""
        print(f"    {FEATURE_LABELS.get(row['feature'], row['feature']):<22}"
              f"  OR={row['OR']:.2f}{pstr}")

if not cluster_rate_df.empty:
    print("\n  AC ownership rate by cluster:")
    for label in [g[0] for g in CLUSTER_GROUPS if g[0] in cluster_rate_df["cluster_label"].values]:
        sub  = cluster_rate_df[cluster_rate_df["cluster_label"] == label].set_index("year")
        n    = int(sub["n_total"].max()) if not sub.empty else 0
        rate_strs = [
            f"{y}={sub.loc[y, 'rate']*100:.1f}%" if y in sub.index and not np.isnan(sub.loc[y, "rate"])
            else f"{y}=NA"
            for y in years_loaded
        ]
        print(f"    {label:<12} (n={n:,}): " + "  ".join(rate_strs))

print("=" * 64)
print(f"\nAll outputs saved to: {args.out_dir}")
