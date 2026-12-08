# -*- coding: utf-8 -*-
"""
Created on Tue Feb 18 09:14:52 2025

@author: utente

Simplified version of reward_plotting.py:
  - Reward side: softmax-weighted consumption / reward surface in (UTCI, price) space
  - Policy mean-action surface + 1000-episode consumption-statistics section
"""

import torch
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import cyclic_encoding

# Use Cambria across all figures (falls back to DejaVu Serif if not installed).
# mathtext (e.g. $\overline{UTCI}$) keeps its default math font set.
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Cambria", "Times New Roman", "DejaVu Serif"]

from pathlib import Path
from imitation_loc.src.imitation.data.types import Trajectory
import argparse
import cyclic_encoding
from demonstrations_to_airl import demonstrations_to_airl
from resolution import (describe as _describe_resolution,
                        hours_per_step as _hours_per_step,
                        infer_steps_per_day as _infer_steps_per_day,
                        spread_ratio as _spread_ratio)
import re
import json as _json
import pickle
import yaml
from reward_plotting_utils import (
    get_time_masks, compute_mean_price,
    compute_argmax_surface, plot_argmax_surface,
    compute_softmax_surface, plot_reward_utci_val,
    plot_empirical_utci_val,
    compute_mc_softmax_pipeline,
    compute_obs_mean_surface,
)
from stable_baselines3_loc.stable_baselines3.common.evaluation import evaluate_policy_with_energy_variables, plot_consumption_statistics



parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('-in', '--input', help='input', type=str, required=True)
parser.add_argument('-dem', '--demonstrations', help='input', type=str, required=True)
parser.add_argument('-pol', '--policy', help='policy zip path (auto-detected if omitted)', type=str, default=None)
parser.add_argument('-c', '--config', help='config YAML file (fallback for standardize when W&B is unavailable)', type=str, default=None)
parser.add_argument('-s', '--standardize', help='override standardize (true/false) — skips all W&B and config lookups', type=lambda x: x.lower() in ('true', '1', 'yes'), default=None)
parser.add_argument('--skip-policy', action='store_true', default=False,
                    help='Skip policy gradient analysis and consumption statistics')
parser.add_argument('--ref-softmax', type=str, default=None,
                    help='Path to softmax_reference.json from a reference run. '
                         'Auto-detected from cluster name if not specified.')
parser.add_argument('--price_mode', choices=['mean_bill', 'pun'], default='mean_bill',
                    help="Price axis for additional PUN plot: 'mean_bill' (default) or 'pun'")
args = parser.parse_args()

_pun_daily = None
if args.price_mode == 'pun':
    import glob as _glob
    _pun_files = _glob.glob("data/*_PUN.csv")
    if not _pun_files:
        print("[WARN] --price_mode pun: no *_PUN.csv files found in data/ — PUN plot will be skipped.")
    else:
        _pf_frames = []
        for _pf in _pun_files:
            _dfp = pd.read_csv(_pf)
            _dfp['Data'] = pd.to_datetime(_dfp['Data'], format='%d/%m/%Y')
            _dfp['€/MWh'] = _dfp['€/MWh'].astype(str).str.replace(',', '.').astype(float)
            _pf_frames.append(_dfp)
        _pun_concat = pd.concat(_pf_frames, ignore_index=True).drop_duplicates(subset=['Data', 'Ora'])
        _pun_concat['pun_datetime'] = _pun_concat['Data'] + pd.to_timedelta(_pun_concat['Ora'] - 1, unit='h')
        _pun_concat['pun_value'] = _pun_concat['€/MWh'] / 1000
        _pun_daily = (_pun_concat.set_index('pun_datetime')[['pun_value']]
                      .resample('D').mean()['pun_value'])
        print(f"[price_mode=pun] PUN loaded: {_pun_daily.index.min()} → {_pun_daily.index.max()}, "
              f"{_pun_daily.notna().sum()} daily values")

demo_file = args.demonstrations #  "cluster_9_202107.csv" #
reward_file = args.input #  "reward_net_2026-02-24 22_42_51.577048_py65yfte_quiet-sweep-4" #

# Cluster-name identity prefix — handles both
#   cluster_<N>_<YYYYMM>_<YYYYMM>[...]            (top-level clusters) and
#   subcluster_cl<N>_sc<M>_<YYYYMM>_<YYYYMM>[...] (sub-clusters).
# Used for the per-cluster ref-JSON stem, the run year, and the 2021-baseline
# lookup, so all of them work for sub-clusters too.
_CLUST_ID = r'(?:sub)?cluster_(?:cl)?\d+(?:_sc\d+)?'
_clust_m = re.match(r'(' + _CLUST_ID + r')_\d{4}(\d{2})_\d{4}(\d{2})', Path(demo_file).stem)
if _clust_m:
    _cluster_stem = f"{_clust_m.group(1)}_{_clust_m.group(2)}_{_clust_m.group(3)}"
else:
    _clust_m2 = re.match(r'(' + _CLUST_ID + r')', Path(demo_file).stem)
    _cluster_stem = _clust_m2.group(1) if _clust_m2 else Path(demo_file).stem
_cluster_ref_path = f"plots/softmax_ref_{_cluster_stem}.json"
_year_m    = re.search(_CLUST_ID + r'_(\d{4})\d{2}', Path(demo_file).stem)
_demo_year = int(_year_m.group(1)) if _year_m else None

_ref_vmax_calib = None
_ref_softmax_path = args.ref_softmax or (_cluster_ref_path if os.path.exists(_cluster_ref_path) else None)
if _ref_softmax_path:
    with open(_ref_softmax_path) as _rf:
        _ref = _json.load(_rf)
    _ref_vmax_calib = _ref.get('vmax_calib')
    _tau_by_run_ref = _ref.get('tau_by_run', {})
    _tau_info = f"  tau_by_run: {_tau_by_run_ref}" if _tau_by_run_ref else ""
    if _ref_vmax_calib is not None:
        print(f"[ref-softmax] Loaded from {_ref_softmax_path}: "
              f"vmax_calib={_ref_vmax_calib:.4f}{_tau_info}")
    else:
        print(f"[ref-softmax] Loaded from {_ref_softmax_path} (no vmax_calib yet){_tau_info}")

# Try to extract sweep_id and run name from the reward file name.
# Sweep runs:     ..._<sweepid>_<adjective-adjective-N>
# Non-sweep runs: ..._None_<adjective-adjective-N>  (wandb_run.sweep_id is Python None)
match = re.search(r'_([a-z0-9]+)_([a-z]+-[a-z]+-\d+)$', reward_file)
if match:
    sweep_id = match.group(1)
    run_name_wandb = match.group(2)
else:
    # No lowercase sweep id — check for literal "None" (a run logged without a sweep)
    match_nosweep = re.search(r'_None_([a-z]+-[a-z]+-\d+)$', reward_file)
    sweep_id = None
    run_name_wandb = match_nosweep.group(1) if match_nosweep else None

run_config_name = f"config_{run_name_wandb.replace('-', '_')}.yaml" if run_name_wandb else None
_demo_stem  = Path(demo_file).stem
_rsuf       = f"_{reward_file}"
_out_folder = (f"plots/{run_name_wandb}_{sweep_id}_{_demo_stem}{_rsuf}"
               if run_name_wandb else f"plots/{_demo_stem}{_rsuf}")
os.makedirs(_out_folder, exist_ok=True)

if args.policy:
    _policy_path = args.policy
elif run_name_wandb:
    # Reconstruct the run_name: "{sweep_id}_{run_name}" where sweep_id may be "None"
    _sweep_prefix = sweep_id if sweep_id else "None"
    _policy_path = f"policies/policy_{_sweep_prefix}_{run_name_wandb}.zip"
else:
    _policy_path = None
    print(f"[WARN] Could not infer policy path from reward file name '{reward_file}' "
          f"(no W&B run-name pattern matched). "
          f"Pass --policy <path> to enable policy gradient + consumption statistics.")

standardize = args.standardize  # None unless --standardize was passed
if standardize is not None:
    print(f"Using standardize={standardize} from --standardize flag.")
elif sweep_id and run_name_wandb:
    # Sweep run: look up via the sweep object
    try:
        import wandb
        api = wandb.Api()
        sweep = api.sweep(f"AIRL_1/{sweep_id}")
        for run in sweep.runs:
            if run.name == run_name_wandb:
                standardize = run.config['standardize']
                print(f"Loaded config from W&B API: sweep={sweep_id}, run={run_name_wandb}")
                break
        if standardize is None:
            print(f"Run '{run_name_wandb}' not found in sweep '{sweep_id}' on W&B, falling back to local file.")
    except Exception as e:
        print(f"W&B API unavailable ({e}), falling back to local file.")
elif standardize is None and run_name_wandb:
    # non-sweep run: look up by run name directly in the project
    try:
        import wandb
        api = wandb.Api()
        runs = api.runs("AIRL", filters={"displayName": run_name_wandb})
        matching = [r for r in runs if r.name == run_name_wandb]
        if matching:
            standardize = matching[0].config.get('standardize')
            if standardize is not None:
                print(f"Loaded config from W&B API: run={run_name_wandb} (no sweep)")
            else:
                print(f"'standardize' not in W&B run config (non-sweep runs omit it), falling back to local file.")
        else:
            print(f"Run '{run_name_wandb}' not found on W&B, falling back to local file.")
    except Exception as e:
        print(f"W&B API unavailable ({e}), falling back to local file.")

if standardize is None:
    if run_config_name and os.path.exists(run_config_name):
        with open(run_config_name, 'r') as file:
            data = yaml.safe_load(file)
        standardize = data['standardize']['value']
        print(f"Loaded standardize={standardize} from local config: {run_config_name}")
    elif args.config:
        with open(args.config, 'r') as file:
            data = yaml.safe_load(file)
        standardize = data['standardize']['value']
        print(f"Loaded standardize={standardize} from --config: {args.config}")
    else:
        raise ValueError(
            "Could not determine 'standardize'. "
            "Pass --config <config.yaml> or ensure W&B is accessible."
        )

result_list = demonstrations_to_airl("data/" + demo_file, standardize)
demonstrations = result_list[0]
time_rows = result_list[1]
time_rows_stats = result_list[2]
result_stats = result_list[3]
original_bounds = result_list[4]

# --- Sampling resolution -------------------------------------------------------
# Every energy figure below turns a sum of per-step `val` (a mean power in kWh/h)
# into kWh, which needs the physical step length, not the 4 h this script used to
# assume. Deriving it from the demonstrations' own time axis keeps 4-hour runs
# identical (HOURS_PER_STEP == 4.0) and makes hourly cluster files correct.
STEPS_PER_DAY = _infer_steps_per_day(demonstrations.columns)
HOURS_PER_STEP = _hours_per_step(STEPS_PER_DAY)
print(f"[resolution] {_describe_resolution(STEPS_PER_DAY)}")
# Override UTCI plot range to cover the full thermal-stress spectrum
original_bounds['UTCI']['min'] = 0
original_bounds['UTCI']['max'] = 50

# Extract UTCI and val data
utci_data = demonstrations[demonstrations.index.get_level_values('variable') == 'UTCI'].values.flatten()
val_data = demonstrations[demonstrations.index.get_level_values('variable') == 'val'].values.flatten()

# Destandardize if needed
if standardize:
    # For UTCI: multiply by std and add mean (use mean of means and stds across time)
    utci_mean = result_stats['UTCI']['mean']
    utci_std = result_stats['UTCI']['std']
    utci_data = utci_data * utci_std + utci_mean
    # For val
    val_mean = result_stats['val']['mean']
    val_std = result_stats['val']['std']
    val_data = val_data * val_std + val_mean

trajectories = []
col_indexes = range(0, len(demonstrations.iloc[0]))

demo_len = demonstrations.index.get_level_values('variable').nunique()

for i in range(1, int(len(demonstrations)/demo_len)):
    demo = demonstrations.iloc[i*demo_len:(i+1)*demo_len, :].reset_index(drop=True)
    demo.columns = col_indexes
    demo = pd.concat([demo.iloc[:4], time_rows.T, demo.iloc[4:]])
    actions = demo.iloc[0].diff().iloc[1:].to_numpy() # val is in the first row, we use its diff as actions
    actions = actions.reshape((len(actions), 1))
    demo = demo.to_numpy()
    demo = np.array(demo, dtype=float)
    actions = np.array(actions, dtype=float)
    trajectories.append(Trajectory(obs=demo.T, acts=actions,
                        infos=actions.flatten(), terminal=True))

############ RAW DATA SCATTER: CONSUMPTION vs UTCI ##########################
from scipy.stats import binned_statistic as _bstat1d_sc

_sc_utci_df = demonstrations[demonstrations.index.get_level_values('variable') == 'UTCI'].copy()
_sc_val_df  = demonstrations[demonstrations.index.get_level_values('variable') == 'val'].copy()
_sc_utci_df.index = _sc_utci_df.index.get_level_values('pod')
_sc_val_df.index  = _sc_val_df.index.get_level_values('pod')

if standardize:
    _sc_utci_df = _sc_utci_df * result_stats['UTCI']['std']  + result_stats['UTCI']['mean']
    _sc_val_df  = _sc_val_df  * result_stats['val']['std']   + result_stats['val']['mean']
else:
    _sc_utci_df = (_sc_utci_df * (result_stats['UTCI']['max'] - result_stats['UTCI']['min'])
                   + result_stats['UTCI']['min'])
    _sc_val_df  = (_sc_val_df  * (result_stats['val']['max']  - result_stats['val']['min'])
                   + result_stats['val']['min'])

# 4-hour scatter: one point per (4h slot, pod)
_u4h = _sc_utci_df.values.flatten()
_v4h = _sc_val_df.values.flatten()
_m4h = np.isfinite(_u4h) & np.isfinite(_v4h) & (_v4h >= 0)
_u4h, _v4h = _u4h[_m4h], _v4h[_m4h]
if len(_u4h) > 200_000:
    _rng_sc = np.random.default_rng(0)
    _idx_sc = _rng_sc.choice(len(_u4h), 200_000, replace=False)
    _u4h, _v4h = _u4h[_idx_sc], _v4h[_idx_sc]

# Daily scatter: sum val and mean UTCI per (day, pod)
_sc_ts_idx = pd.to_datetime(demonstrations.columns)
_sc_val_df.columns  = _sc_ts_idx
_sc_utci_df.columns = _sc_ts_idx
# ×4: val is the 4h mean of hourly kWh (kWh/h); ×4 per block → true daily kWh.
_sc_val_daily  = _sc_val_df.T.resample('D').sum() * 4
_sc_utci_daily = _sc_utci_df.T.resample('D').mean()
_ud = _sc_utci_daily.values.flatten()
_vd = _sc_val_daily.values.flatten()
_md = np.isfinite(_ud) & np.isfinite(_vd) & (_vd >= 0)
_ud, _vd = _ud[_md], _vd[_md]

fig_rsc, (ax_4h_rsc, ax_day_rsc) = plt.subplots(1, 2, figsize=(14, 5))

ax_4h_rsc.scatter(_u4h, _v4h, s=1, alpha=0.07, linewidths=0, color='steelblue', rasterized=True)
_bins_4h_tr = np.linspace(np.nanpercentile(_u4h, 1), np.nanpercentile(_u4h, 99), 30)
_m4h_tr, _e4h_tr, _ = _bstat1d_sc(_u4h, _v4h, statistic='mean', bins=_bins_4h_tr)
ax_4h_rsc.plot(0.5 * (_e4h_tr[:-1] + _e4h_tr[1:]), _m4h_tr,
               color='red', lw=1.5, label='Binned mean')
ax_4h_rsc.set_xlabel('UTCI (°C)')
ax_4h_rsc.set_ylabel('Consumption (kWh/h)')
ax_4h_rsc.set_title('4-hour consumption vs UTCI — all PODs')
ax_4h_rsc.legend(fontsize=8)

ax_day_rsc.scatter(_ud, _vd, s=2, alpha=0.12, linewidths=0, color='darkorange', rasterized=True)
_bins_d_tr = np.linspace(np.nanpercentile(_ud, 1), np.nanpercentile(_ud, 99), 30)
_md_tr, _ed_tr, _ = _bstat1d_sc(_ud, _vd, statistic='mean', bins=_bins_d_tr)
ax_day_rsc.plot(0.5 * (_ed_tr[:-1] + _ed_tr[1:]), _md_tr,
                color='darkred', lw=1.5, label='Binned mean')
ax_day_rsc.set_xlabel('Mean daily UTCI (°C)')
ax_day_rsc.set_ylabel('Daily consumption (kWh)')
ax_day_rsc.set_title('Daily consumption vs UTCI — all PODs')
ax_day_rsc.legend(fontsize=8)

plt.tight_layout()
plt.savefig(f"{_out_folder}/scatter_cons_vs_utci{_rsuf}.png", dpi=300)
plt.close()
print(f"  Saved: scatter_cons_vs_utci.png")

############ REWARD VISUALISATION ##########################

rew_path = Path(f"rewards/{reward_file}")
model = torch.load(rew_path, weights_only=False)._modules['_base']
has_context_encoder = hasattr(model, 'context_encoder')
for layer in model.modules():
    if isinstance(layer, torch.nn.BatchNorm1d):
        layer.track_running_stats = False
model.eval()

d_to_samp = [pd.DataFrame(traj.obs) for traj in trajectories]
d_to_samp = pd.concat(d_to_samp)
_var_names = list(demonstrations.reset_index().variable.unique())
_time_cols = ["h_enc1", "h_enc2", "d_type", "d_enc1", "d_enc2"]
d_to_samp.columns = _var_names[:4] + _time_cols + _var_names[4:]

# Pod labels for each row in d_to_samp (trajectory j → unique_pods[j+1] because
# the trajectory-building loop in train_airl.py starts at i=1, skipping the first pod).
_unique_pods = demonstrations.index.get_level_values('pod').unique()
_pod_labels = []
for _j, _traj in enumerate(trajectories):
    _pod_labels.extend([_unique_pods[_j + 1]] * len(_traj.obs))
_samp_pod = pd.Series(_pod_labels, index=d_to_samp.index)

# ── Load dem price_type for contract-type subgroup analysis ───────────────
_dem_path = os.environ.get("IRL_SM_DEM_FILE", "data/electricity_history.dta")
_period_match = re.search(_CLUST_ID + r'_(\w+)_ac_ctx', demo_file)
_pod_price_type = None
if _period_match:
    _period_str = _period_match.group(1)
    _wip_path = f"data/wip_with_prices_{_period_str}.csv"
    if not os.path.exists(_wip_path):
        _wip_path = f"data/wip_with_all_var_{_period_str}.csv"
    if os.path.exists(_wip_path) and os.path.exists(_dem_path):
        _wip_pod_cc = (pd.read_csv(_wip_path, usecols=['pod', 'ccontract'])
                       .drop_duplicates('pod'))
        _wip_pod_cc['pod'] = _wip_pod_cc['pod'].astype(str)
        _dem_pt = (pd.read_stata(_dem_path, columns=['ccontract', 'price_type', 'price_bins'])
                   .drop_duplicates('ccontract'))
        _pod_df = (
            _wip_pod_cc.merge(_dem_pt, on='ccontract', how='left')
            .set_index('pod')
        )
        _pod_price_type = _pod_df['price_type']
        _pod_price_bins = _pod_df['price_bins']
        
        def _print_price_bins_dist(label, pt_series, pb_series):
            n_fixed = (pt_series == 'Fixed').sum()
            n_var   = (pt_series != 'Fixed').sum()
            print(f"[contract_type] {label} — Fixed: {n_fixed}  Variable: {n_var}  "
                  f"NaN: {pt_series.isna().sum()}")
            for _pt_val, _pt_grp in [('Fixed', pt_series == 'Fixed'),
                                      ('Variable', pt_series != 'Fixed')]:
                _bins_dist = pb_series[_pt_grp & pt_series.notna()].value_counts()
                _bins_str  = '  '.join(f'{k}: {v}' for k, v in _bins_dist.items())
                print(f"  price_bins [{_pt_val}]: {_bins_str if _bins_str else '(none)'}")
        
        _print_price_bins_dist(f"All pods in WIP", _pod_price_type, _pod_price_bins)
        _cluster_pods = set(_samp_pod.astype(str).unique())
        _pod_price_type_cl = _pod_price_type[_pod_price_type.index.isin(_cluster_pods)]
        _pod_price_bins_cl = _pod_price_bins[_pod_price_bins.index.isin(_cluster_pods)]
        _print_price_bins_dist(f"This cluster ({len(_cluster_pods)} pods)",
                               _pod_price_type_cl, _pod_price_bins_cl)
    else:
        print("[contract_type] WIP or dem file not found — skipping contract-type split.")

# Consumption-weighted mean price (€/kWh) per billing period — cleaner price
# signal than total_bill_cost which conflates price and consumption scale.
_samp_mean_price = compute_mean_price(d_to_samp, _samp_pod, result_stats, standardize,
                                      hours_per_step=HOURS_PER_STEP)
if _samp_mean_price is not None:
    print(f"[mean_price] range: {_samp_mean_price.min():.4f} .. {_samp_mean_price.max():.4f} €/kWh")
else:
    print("[mean_price] 'total_bill_cost' not in d_to_samp — mean_price unavailable.")

_UTCI_MIN, _UTCI_MAX = 15, 37

############ REWARD / CONSUMPTION SURFACE ANALYSIS ##################
# Build the daytime, price-filtered observation set used by the softmax
# reward / consumption surface analysis below, in (UTCI, mean_price) space.

_bill_col = 'total_bill_cost'
_utci_col = 'UTCI'

if _bill_col not in d_to_samp.columns or _samp_mean_price is None:
    print(f"\n[surface] '{_bill_col}' or mean_price not available — skipping reward-surface analysis.")
else:
    print(f"\n{'='*60}")
    print("REWARD / CONSUMPTION SURFACE ANALYSIS")
    print(f"{'='*60}")

    _col_names  = list(d_to_samp.columns)
    _utci_idx   = _col_names.index(_utci_col)
    _val_idx    = _col_names.index('val')

    # --- Daytime filter: restrict analyses to 08:00–20:00 ---
    _day_mask_grad      = get_time_masks(d_to_samp, time_rows_stats, standardize)['day']
    _samp_mean_price_day = _samp_mean_price[_day_mask_grad].reset_index(drop=True)

    _obs_np  = d_to_samp[_day_mask_grad].values.astype(np.float32)
    _N       = len(_obs_np)

    # Destandardize UTCI for readable axis labels; use mean_price (€/kWh) for
    # the bill axis — cleaner price signal than denormalised total_bill_cost.
    if standardize:
        _utci_plot = (_obs_np[:, _utci_idx] * result_stats[_utci_col]['std']
                      + result_stats[_utci_col]['mean'])
    else:
        _utci_plot = (_obs_np[:, _utci_idx]
                      * (result_stats[_utci_col]['max'] - result_stats[_utci_col]['min'])
                      + result_stats[_utci_col]['min'])
    _bill_plot = _samp_mean_price_day.values   # daytime only, already in €/kWh

    # [DIAG] Price distribution
    _n_zero_price = np.sum(_bill_plot == 0)
    _n_total = len(_bill_plot)
    _pct_str = f"({100*_n_zero_price/_n_total:.1f}%)" if _n_total > 0 else "(n/a)"
    print(f"[DIAG price] n={_n_total}, zeros={_n_zero_price} {_pct_str}")
    print(f"[DIAG price] min={np.nanmin(_bill_plot):.4f}, "
          f"p25={np.nanpercentile(_bill_plot, 25):.4f}, "
          f"median={np.nanmedian(_bill_plot):.4f}, "
          f"p75={np.nanpercentile(_bill_plot, 75):.4f}, "
          f"max={np.nanmax(_bill_plot):.4f} €/kWh")
    # Daytime snapshots before price filtering — used by the PUN surface below
    _obs_np_day    = _obs_np.copy()
    _utci_plot_day = _utci_plot.copy()
    _ts_all_arr    = np.tile(pd.to_datetime(demonstrations.columns).values, len(trajectories))

    _nonzero_mask = _bill_plot > 0
    if _nonzero_mask.sum() > 0:
        print(f"[DIAG price] non-zero only: "
              f"min={_bill_plot[_nonzero_mask].min():.4f}, "
              f"p25={np.nanpercentile(_bill_plot[_nonzero_mask], 25):.4f}, "
              f"median={np.nanmedian(_bill_plot[_nonzero_mask]):.4f}, "
              f"p75={np.nanpercentile(_bill_plot[_nonzero_mask], 75):.4f} €/kWh")

    # Exclude zero-price observations
    _bill_plot     = _bill_plot[_nonzero_mask]
    _utci_plot     = _utci_plot[_nonzero_mask]
    _obs_np        = _obs_np[_nonzero_mask]
    print(f"  Retained {_nonzero_mask.sum()}/{len(_nonzero_mask)} obs with non-zero price.")

    # Confine price to [0.01, 0.25]
    _price_range_mask = (_bill_plot >= 0.01) & (_bill_plot <= 0.25)
    _bill_plot        = _bill_plot[_price_range_mask]
    _utci_plot        = _utci_plot[_price_range_mask]
    _obs_np           = _obs_np[_price_range_mask]
    print(f"  Retained {_price_range_mask.sum()}/{len(_price_range_mask)} obs with price in [0.01, 0.25].")

    # ------------------------------------------------------------------ #
    # Softmax-weighted expected consumption (multi-τ)                     #
    # Three tau scales (low, calib, high) + std[val] at τ_calib.         #
    # ------------------------------------------------------------------ #
    print("\n  Computing softmax-weighted consumption surfaces ...")

    _val_norm_min = 0.0 if not standardize else (
        (original_bounds['val']['min'] - result_stats['val']['mean']) / result_stats['val']['std'])
    _val_norm_max = 1.0 if not standardize else (
        (original_bounds['val']['max'] - result_stats['val']['mean']) / result_stats['val']['std'])

    if standardize:
        _val_plot_sm = (_obs_np[:, _val_idx] * result_stats['val']['std']
                        + result_stats['val']['mean'])
    else:
        _val_plot_sm = (_obs_np[:, _val_idx]
                        * (result_stats['val']['max'] - result_stats['val']['min'])
                        + result_stats['val']['min'])
    _utci_range_mask_em = (_utci_plot >= _UTCI_MIN) & (_utci_plot <= _UTCI_MAX)
    _empirical_mean_kWh = float(np.nanmean(_val_plot_sm[_utci_range_mask_em]))
    print(f"  [DIAG] empirical per-timestep mean consumption (UTCI {_UTCI_MIN}–{_UTCI_MAX}°C): {_empirical_mean_kWh:.4f} kWh")

    (
        _argmax_surface, _bins_u_am, _bins_b_am, _n_obs_surface,
        _all_mean_R, _val_sweep_norm, _cell_keys,
    ) = compute_argmax_surface(
        _obs_np, _utci_plot, _bill_plot, model, has_context_encoder,
        _val_idx, _val_norm_min, _val_norm_max, result_stats, standardize,
        return_raw=True,
        utci_range=(_UTCI_MIN, _UTCI_MAX),
    )

    # ── Per-obs softmax estimator over the empirical state distribution ── #
    # Calibrates τ so that the global mean of E_τ[e | s_i] matches the
    # empirical mean, then bins by UTCI. All covariates (urbanization,
    # vintage, GVI, AC ownership, income, hour, season, ...) enter at
    # their true per-obs values; the outer expectation is approximated by
    # Monte-Carlo averaging over the empirical observations.
    print("\n  Computing softmax pipeline (per-obs over empirical states)...")
    _E_e_sm, _tau_calib_val, _tau_iqr_val, _val_sweep_kwh_sm = compute_mc_softmax_pipeline(
        _obs_np, model, has_context_encoder,
        _val_idx, _val_norm_min, _val_norm_max,
        result_stats, standardize, _empirical_mean_kWh,
    )
    _utci_sm_mask = (_utci_plot >= _UTCI_MIN) & (_utci_plot <= _UTCI_MAX)
    _mean_opt_sm, _, _ = _bstat1d_sc(
        _utci_plot[_utci_sm_mask], _E_e_sm[_utci_sm_mask],
        statistic='mean', bins=_bins_u_am,
    )
    _opt_global_mean = float(np.nanmean(_E_e_sm[_utci_sm_mask]))

    # 2D (u,b)-cell softmax surface — kept for the heatmap visualization
    # and for the shared cross-year vmax scale. fixed_tau pins it to the
    # same τ_calib the per-obs softmax was calibrated against.
    _softmax_surfaces, _, _tau_values = compute_softmax_surface(
        _all_mean_R, _val_sweep_norm, _cell_keys,
        _bins_u_am.shape[0] - 1, _bins_b_am.shape[0] - 1,
        result_stats, standardize,
        n_obs_surface=_n_obs_surface,
        min_obs=10,
        empirical_mean_kWh=_empirical_mean_kWh,
        fixed_tau=_tau_calib_val,
    )

    _calib_key = next(k for k in _softmax_surfaces if 'calib' in k)
    _sc_v = _softmax_surfaces[_calib_key].copy()
    _sc_v[_n_obs_surface < 10] = np.nan
    _v_calib = _sc_v[np.isfinite(_sc_v)]
    _vmax_this = float(np.percentile(_v_calib, 99)) if len(_v_calib) else 2.0
    _vmax_this = max(_vmax_this, _empirical_mean_kWh * 1.5)
    _vmax_sm = max(_ref_vmax_calib, _vmax_this) if _ref_vmax_calib is not None else _vmax_this

    print(f"  [softmax level check] empirical {_empirical_mean_kWh:.4f}  "
          f"calibrated {_opt_global_mean:.4f} kWh")
    os.makedirs('plots', exist_ok=True)
    _ref_data = {}
    if os.path.exists(_cluster_ref_path):
        with open(_cluster_ref_path) as _rf:
            try:
                _ref_data = _json.load(_rf)
            except Exception:
                _ref_data = {}
    _ref_data['vmax_calib'] = _vmax_sm
    # Drop stale top-level scalar tau_calib left behind by an earlier code
    # version — current code persists per-run values via tau_by_run /
    # tau_iqr_by_run below, so any top-level scalar would be a frozen lie.
    _ref_data.pop('tau_calib', None)
    _tau_by_run = _ref_data.get('tau_by_run', {})
    _tau_by_run[_demo_stem] = _tau_calib_val
    _ref_data['tau_by_run'] = _tau_by_run
    _tau_iqr_by_run = _ref_data.get('tau_iqr_by_run', {})
    _tau_iqr_by_run[_demo_stem] = _tau_iqr_val
    _ref_data['tau_iqr_by_run'] = _tau_iqr_by_run
    _mean_opt_by_run = _ref_data.get('mean_opt_by_run', {})
    _mean_opt_by_run[_demo_stem] = _mean_opt_sm.tolist()
    _ref_data['mean_opt_by_run'] = _mean_opt_by_run

    # Histogram y-max: store running max across years for shared count-axis scale
    _utci_mean = float(np.nanmean(utci_data[np.isfinite(utci_data)]))
    _hist_counts_u, _ = np.histogram(
        utci_data[np.isfinite(utci_data)], bins=60,
        range=(_bins_u_am[0], _bins_u_am[-1]),
    )
    _hist_ymax_this = int(_hist_counts_u.max()) if len(_hist_counts_u) else 1
    _hist_ymax_ref = _ref_data.get('hist_ymax', 0)
    _hist_ymax_sm = max(_hist_ymax_ref, _hist_ymax_this)
    _ref_data['hist_ymax'] = _hist_ymax_sm

    # Persist per-run UTCI histogram + mean so 2022/2023 can overlay the
    # distribution-shape shift vs 2021 (mirrors mean_opt_by_run pattern).
    _hist_counts_by_run = _ref_data.get('hist_counts_by_run', {})
    _hist_counts_by_run[_demo_stem] = _hist_counts_u.tolist()
    _ref_data['hist_counts_by_run'] = _hist_counts_by_run
    _utci_mean_by_run = _ref_data.get('utci_mean_by_run', {})
    _utci_mean_by_run[_demo_stem] = _utci_mean
    _ref_data['utci_mean_by_run'] = _utci_mean_by_run
    # Shared frequency-axis scale (counts/total) across years for the overlay
    _hist_total = float(_hist_counts_u.sum())
    _hist_freq_u = (_hist_counts_u / _hist_total if _hist_total > 0
                    else _hist_counts_u.astype(float))
    _hist_freq_ymax = max(float(_ref_data.get('hist_freq_ymax', 0.0)),
                          float(_hist_freq_u.max()) if len(_hist_freq_u) else 0.0)
    _ref_data['hist_freq_ymax'] = _hist_freq_ymax

    with open(_cluster_ref_path, 'w') as _rf:
        _json.dump(_ref_data, _rf, indent=2)
    print(f"  Saved softmax reference: {_cluster_ref_path} "
          f"(tau_calib={_tau_calib_val:.4f}, tau_iqr={_tau_iqr_val:.4f}, "
          f"ratio={_tau_calib_val / _tau_iqr_val:.2f}×, "
          f"vmax={_vmax_sm:.4f}, hist_ymax={_hist_ymax_sm})")

    # Shared y-range for mean_opt plot across all years of this cluster
    _all_opt_flat = [v for _vlist in _mean_opt_by_run.values()
                     for v in _vlist if np.isfinite(v)]
    if _all_opt_flat:
        _opt_ymin = max(0.0, float(np.nanmin(_all_opt_flat)) * 0.90)
        _opt_ymax = float(np.nanmax(_all_opt_flat)) * 1.10
        _ylim_opt_sm = (_opt_ymin, _opt_ymax)
    else:
        _ylim_opt_sm = None

    # For 2022/2023 runs: compute shift vs 2021 baseline
    _mean_opt_diff_sm = None
    _mean_opt_baseline_sm = None
    if _demo_year in (2022, 2023):
        for _rk, _rv in _mean_opt_by_run.items():
            if re.search(_CLUST_ID + r'_2021\d{2}', _rk) and len(_rv) == len(_mean_opt_sm):
                _mean_opt_baseline_sm = np.array(_rv)
                _mean_opt_diff_sm = _mean_opt_sm - _mean_opt_baseline_sm
                print(f"  [opt-diff] diff vs 2021 baseline from '{_rk}'")
                break
        if _mean_opt_diff_sm is None:
            print(f"  [opt-diff] No 2021 baseline found in reference JSON — diff skipped.")

    # 2021 baseline UTCI histogram + mean for the 2022/2023 frequency overlay
    _hist_counts_baseline = None
    _utci_mean_baseline = None
    if _demo_year in (2022, 2023):
        for _rk, _rv in _hist_counts_by_run.items():
            if re.search(_CLUST_ID + r'_2021\d{2}', _rk) and len(_rv) == len(_hist_counts_u):
                _hist_counts_baseline = np.array(_rv, dtype=float)
                _utci_mean_baseline = _utci_mean_by_run.get(_rk)
                print(f"  [hist-diff] UTCI baseline vs 2021 from '{_rk}'")
                break
        if _hist_counts_baseline is None:
            print(f"  [hist-diff] No 2021 baseline found in reference JSON — overlay skipped.")

    # ── Purely empirical <e> vs UTCI (no model in path) ──────────────── #
    # Computed before the figure so it can be drawn as the bottom panel of the
    # combined reward_utci_val_surface_day*.png (the standalone empirical PNG is
    # no longer emitted).
    _utci_em_mask = (_utci_plot >= _UTCI_MIN) & (_utci_plot <= _UTCI_MAX)
    _utci_em = _utci_plot[_utci_em_mask]
    _val_em  = _val_plot_sm[_utci_em_mask]

    _emp_mean_u, _, _ = _bstat1d_sc(_utci_em, _val_em,
                                    statistic='mean',  bins=_bins_u_am)
    _emp_std_u,  _, _ = _bstat1d_sc(_utci_em, _val_em,
                                    statistic='std',   bins=_bins_u_am)
    _emp_cnt_u,  _, _ = _bstat1d_sc(_utci_em, _val_em,
                                    statistic='count', bins=_bins_u_am)
    _emp_se_u = _emp_std_u / np.sqrt(np.maximum(_emp_cnt_u, 1))

    _mean_emp_by_run = _ref_data.get('mean_emp_by_run', {})
    _mean_emp_by_run[_demo_stem] = _emp_mean_u.tolist()
    _ref_data['mean_emp_by_run'] = _mean_emp_by_run
    with open(_cluster_ref_path, 'w') as _rf:
        _json.dump(_ref_data, _rf, indent=2)

    _all_emp_flat = [v for _vlist in _mean_emp_by_run.values()
                     for v in _vlist if np.isfinite(v)]
    if _all_emp_flat:
        _emp_ymin = max(0.0, float(np.nanmin(_all_emp_flat)) * 0.90)
        _emp_ymax = float(np.nanmax(_all_emp_flat)) * 1.10
        _ylim_emp = (_emp_ymin, _emp_ymax)
    else:
        _ylim_emp = None

    _mean_emp_baseline = None
    if _demo_year in (2022, 2023):
        for _rk, _rv in _mean_emp_by_run.items():
            if re.search(_CLUST_ID + r'_2021\d{2}', _rk) and len(_rv) == len(_emp_mean_u):
                _mean_emp_baseline = np.array(_rv)
                print(f"  [emp-diff] <e> baseline vs 2021 from '{_rk}'")
                break
        if _mean_emp_baseline is None:
            print(f"  [emp-diff] No 2021 baseline found in reference JSON — overlay skipped.")

    _month_span = None
    if _clust_m:
        _ms = _clust_m.group(2)
        _me = _clust_m.group(3)
        _month_span = f"{_ms[:4]}-{_ms[4:]} → {_me[:4]}-{_me[4:]}"

    plot_reward_utci_val(
        _bins_u_am,
        out_path=f"{_out_folder}/reward_utci_val_surface_day{_rsuf}.png",
        utci_hist_data=utci_data,
        ylim_hist=(0, _hist_ymax_sm * 1.05),
        utci_mean=_utci_mean,
        utci_hist_baseline=_hist_counts_baseline,
        utci_mean_baseline=_utci_mean_baseline,
        hist_freq_ymax=_hist_freq_ymax,
        mean_opt_sm=_mean_opt_sm,
        empirical_mean_kWh=_empirical_mean_kWh,
        ylim_opt=_ylim_opt_sm,
        mean_opt_baseline=_mean_opt_baseline_sm,
        demo_year=_demo_year,
        emp_mean=_emp_mean_u,
        emp_se=_emp_se_u,
        ylim_emp=_ylim_emp,
        mean_emp_baseline=_mean_emp_baseline,
        emp_month_span=_month_span,
        also_pdf=True,
    )

    # ── Save minimal data to reproduce reward_utci_val_surface_day locally ── #
    # Mirrors the kwargs passed to plot_reward_utci_val above. The raw UTCI
    # series is not stored: _hist_counts_u is the exact 60-bin histogram the
    # plotting function recomputes internally over [bins_u[0], bins_u[-1]].
    _rew_bundle = {
        "bins_u": np.asarray(_bins_u_am),
        "hist_counts": np.asarray(_hist_counts_u),          # 60-bin UTCI histogram
        "ylim_hist": (0.0, _hist_ymax_sm * 1.05),
        "utci_mean": _utci_mean,
        "utci_hist_baseline": (np.asarray(_hist_counts_baseline)
                               if _hist_counts_baseline is not None else None),
        "utci_mean_baseline": _utci_mean_baseline,
        "hist_freq_ymax": _hist_freq_ymax,
        "mean_opt_sm": np.asarray(_mean_opt_sm),
        "empirical_mean_kWh": _empirical_mean_kWh,
        "ylim_opt": _ylim_opt_sm,
        "mean_opt_baseline": (np.asarray(_mean_opt_baseline_sm)
                              if _mean_opt_baseline_sm is not None else None),
        "demo_year": _demo_year,
        "emp_mean": np.asarray(_emp_mean_u),
        "emp_se": np.asarray(_emp_se_u),
        "ylim_emp": _ylim_emp,
        "mean_emp_baseline": (np.asarray(_mean_emp_baseline)
                              if _mean_emp_baseline is not None else None),
        "emp_month_span": _month_span,
    }
    _rew_path = f"{_out_folder}/reward_utci_val_surface_day{_rsuf}_plotdata.pkl"
    with open(_rew_path, "wb") as _f:
        pickle.dump(_rew_bundle, _f)
    print(f"  Saved: {os.path.basename(_rew_path)}")

    # ── PUN-based softmax surface + 2-panel plot ─────────────────────── #
    if args.price_mode == 'pun' and _pun_daily is not None:
        print("\n  Computing PUN-based softmax surface ...")
        _ts_day_norm = pd.DatetimeIndex(
            pd.to_datetime(_ts_all_arr[_day_mask_grad])
        ).normalize()
        _pun_vals_day = _pun_daily.reindex(_ts_day_norm).ffill().bfill().values

        _pun_valid = np.isfinite(_pun_vals_day) & (_pun_vals_day > 0)
        if _pun_valid.sum() < 100:
            print("  [SKIP PUN] Fewer than 100 valid PUN observations.")
        else:
            _obs_np_pun = _obs_np_day[_pun_valid]
            _utci_pun   = _utci_plot_day[_pun_valid]
            _pun_plot   = _pun_vals_day[_pun_valid]

            (
                _argmax_surface_pun, _bins_u_pun, _bins_pun, _n_obs_surface_pun,
                _all_mean_R_pun, _val_sweep_norm_pun, _cell_keys_pun,
            ) = compute_argmax_surface(
                _obs_np_pun, _utci_pun, _pun_plot, model, has_context_encoder,
                _val_idx, _val_norm_min, _val_norm_max, result_stats, standardize,
                return_raw=True,
                utci_range=(_UTCI_MIN, _UTCI_MAX),
            )

            _softmax_surfaces_pun, _, _ = compute_softmax_surface(
                _all_mean_R_pun, _val_sweep_norm_pun, _cell_keys_pun,
                _bins_u_pun.shape[0] - 1, _bins_pun.shape[0] - 1,
                result_stats, standardize,
                n_obs_surface=_n_obs_surface_pun,
                min_obs=10,
                empirical_mean_kWh=_empirical_mean_kWh,
                fixed_tau=_tau_calib_val,
            )

            _calib_key_pun = next(k for k in _softmax_surfaces_pun if 'calib' in k)
            _cs_pun = _softmax_surfaces_pun[_calib_key_pun].copy()
            _cs_pun[_n_obs_surface_pun < 10] = np.nan

            # Subplot 2: marginalize over UTCI (axis=0) → mean E[e] per PUN bin
            _ow_pun  = np.where(_n_obs_surface_pun >= 10, _n_obs_surface_pun.astype(float), 0.0)
            _ows_pun = _ow_pun.sum(axis=0)
            _mean_opt_pun = np.where(
                _ows_pun > 0, np.nansum(_cs_pun * _ow_pun, axis=0) / _ows_pun, np.nan,
            )
            _pun_centers = 0.5 * (_bins_pun[:-1] + _bins_pun[1:])
            _u_ctrs_pun  = 0.5 * (_bins_u_pun[:-1] + _bins_u_pun[1:])

            _v_pun    = _cs_pun[np.isfinite(_cs_pun)]
            _vmax_pun = float(np.percentile(_v_pun, 99)) if len(_v_pun) else 2.0
            _vmax_pun = max(_vmax_pun, _empirical_mean_kWh * 1.5)
            _gm_pun   = float(np.nanmean(_cs_pun))

            fig_pun, (ax_pun_heat, ax_pun_line) = plt.subplots(2, 1, figsize=(9, 10))

            # Subplot 1: E[val] heatmap (UTCI × PUN)
            ax_pun_heat.set_facecolor('#cccccc')
            _im_pun = ax_pun_heat.imshow(
                _cs_pun.T, origin='lower', aspect='auto',
                cmap='viridis', vmin=0.0, vmax=_vmax_pun,
                extent=[_bins_u_pun[0], _bins_u_pun[-1], _bins_pun[0], _bins_pun[-1]],
            )
            plt.colorbar(_im_pun, ax=ax_pun_heat, label='E[val] (kWh/h)', shrink=0.85)
            if np.isfinite(_cs_pun).any():
                try:
                    _cs_pun_ct = ax_pun_heat.contour(
                        _u_ctrs_pun, _pun_centers, _cs_pun.T,
                        levels=6, colors='white', linewidths=0.7, alpha=0.65,
                    )
                    ax_pun_heat.clabel(_cs_pun_ct, inline=True, fontsize=7, fmt='%.2f')
                except Exception:
                    pass
            ax_pun_heat.set_xlabel('UTCI (°C)')
            ax_pun_heat.set_ylabel('PUN (€/kWh)')
            ax_pun_heat.set_title(
                f'{_calib_key_pun}\nE[val]={_gm_pun:.3f} kWh/h  [emp={_empirical_mean_kWh:.3f}]',
                fontsize=9,
            )
            ax_pun_heat.set_xlim(_bins_u_pun[0], _bins_u_pun[-1])

            # Subplot 2: mean softmax-optimal E[e] vs PUN
            ax_pun_line.plot(_pun_centers, _mean_opt_pun, color='darkred', lw=1.5,
                             marker='o', ms=2.5, label='Optimal consumption')
            ax_pun_line.axhline(_empirical_mean_kWh, color='grey', lw=0.8, ls='--',
                                label=f'Empirical mean consumption = {_empirical_mean_kWh:.3f} kWh/h')
            ax_pun_line.set_xlabel('PUN (€/kWh)')
            ax_pun_line.set_ylabel('Mean consumption (kWh/h)')
            ax_pun_line.set_title(
                'Mean softmax-optimal consumption vs PUN (τ_calib, daytime)',
                fontsize=9,
            )
            ax_pun_line.legend(fontsize=8)

            fig_pun.suptitle(
                'Mean softmax-optimal consumption vs PUN (τ_calib, daytime)',
                fontsize=11,
            )
            plt.tight_layout()
            plt.savefig(f"{_out_folder}/softmax_pun{_rsuf}.png", dpi=300)
            plt.close()
            print(f"  Saved: softmax_pun.png")


############ POLICY MEAN ACTION SURFACE ##########################
# Forward pass only — no autograd. Computes the policy mean action μ per
# observation to build the (UTCI, price) mean-action surface.

if not args.skip_policy and _policy_path and os.path.exists(_policy_path) and _samp_mean_price is not None:
    print(f"\n{'='*60}")
    print("POLICY MEAN ACTION SURFACE")
    print(f"{'='*60}")

    from stable_baselines3_loc.stable_baselines3 import PPO as _PPO

    _ppo = _PPO.load(_policy_path, device='cpu')
    _ppo.policy.set_training_mode(False)
    for _lyr in _ppo.policy.modules():
        if isinstance(_lyr, torch.nn.BatchNorm1d):
            _lyr.track_running_stats = False

    # --- column indices ---
    _col_names_pol = list(d_to_samp.columns)
    _utci_idx_pol  = _col_names_pol.index('UTCI')

    # --- daytime + nonzero-price filter ---
    _day_mask_pol = get_time_masks(d_to_samp, time_rows_stats, standardize)['day']
    _obs_np_pol   = d_to_samp[_day_mask_pol].values.astype(np.float32)
    _price_pol    = _samp_mean_price[_day_mask_pol].reset_index(drop=True).values
    if standardize:
        _utci_pol = (_obs_np_pol[:, _utci_idx_pol] * result_stats['UTCI']['std']
                     + result_stats['UTCI']['mean'])
    else:
        _utci_pol = (_obs_np_pol[:, _utci_idx_pol]
                     * (result_stats['UTCI']['max'] - result_stats['UTCI']['min'])
                     + result_stats['UTCI']['min'])
    _nz_pol     = _price_pol > 0
    _obs_np_pol = _obs_np_pol[_nz_pol]
    _utci_pol   = _utci_pol[_nz_pol]
    _price_pol  = _price_pol[_nz_pol]
    _pr_pol     = (_price_pol >= 0.01) & (_price_pol <= 0.25)
    _obs_np_pol = _obs_np_pol[_pr_pol]
    _utci_pol   = _utci_pol[_pr_pol]
    _price_pol  = _price_pol[_pr_pol]
    print(f"  Retained {_pr_pol.sum()}/{len(_pr_pol)} policy obs with price in [0.01, 0.25].")

    _bins_u_pol = np.linspace(_UTCI_MIN, _UTCI_MAX, 26)
    _bins_b_pol = np.linspace(0.01, 0.25, 26)

    # --- Forward-only batch loop to collect mean actions ---
    _N_pol     = len(_obs_np_pol)
    _BATCH_pol = 2000
    _mu_all    = np.empty(_N_pol, dtype=np.float32)

    with torch.no_grad():
        for _b0p in range(0, _N_pol, _BATCH_pol):
            _b1p   = min(_b0p + _BATCH_pol, _N_pol)
            _t_obs = torch.tensor(_obs_np_pol[_b0p:_b1p], dtype=torch.float32)
            if _ppo.policy.share_features_extractor:
                _fv     = _ppo.policy.extract_features(_t_obs)
                _lv, _  = _ppo.policy.mlp_extractor(_fv)
            else:
                _fv = _ppo.policy.extract_features(_t_obs, _ppo.policy.pi_features_extractor)
                _lv = _ppo.policy.mlp_extractor.forward_actor(_fv)
            _mu_all[_b0p:_b1p] = _ppo.policy.action_net(_lv).squeeze(1).numpy()

    print(f"  Computed mean actions for {_N_pol} observations.")


    # --- Mean action surface ---
    print("\n  Computing mean policy action surface ...")
    if standardize:
        _mu_all_kw = _mu_all * result_stats['val']['std'] + result_stats['val']['mean']
    else:
        _mu_all_kw = _mu_all * (result_stats['val']['max'] - result_stats['val']['min']) + result_stats['val']['min']

    _mu_surface, _n_obs_mu = compute_obs_mean_surface(
        _mu_all_kw, _utci_pol, _price_pol, _bins_u_pol, _bins_b_pol
    )
    plot_argmax_surface(
        _mu_surface, _bins_u_pol, _bins_b_pol,
        title='Mean policy action μ (Δval kWh/h): PPO actor [daytime]',
        out_path=f"{_out_folder}/policy_mean_action_surface_day{_rsuf}.png",
        n_obs_surface=_n_obs_mu,
        min_obs_plot=5,
    )
    print(f"  Saved: policy_mean_action_surface_day.png")


    # ------------------------------------------------------------------ #
    # CONSUMPTION STATISTICS — 1000-episode environment evaluation        #
    # ------------------------------------------------------------------ #
    print(f"\n{'='*60}")
    print("CONSUMPTION STATISTICS (1000 episodes)")
    print(f"{'='*60}")

    from imitation_loc.src.imitation.util.util import make_vec_env as _make_vec_env
    from imitation_loc.src.imitation.data.wrappers import RolloutInfoWrapper as _RolloutInfoWrapper
    from environment import EnerConsHouse as _EnerConsHouse
    import gymnasium as _gym
    from scipy.stats import wasserstein_distance as _wasserstein, ks_2samp as _ks_2samp
    from hyperparameter_evaluation import (temporal_correlation as _temporal_correlation,
                                          REFERENCE_MAX_W_DIST as _REFERENCE_MAX_W_DIST)

    _EVAL_SEED = 42
    _env_id_ev = "gymnasium_env/EnerConsHouse-v0"
    if _env_id_ev not in _gym.envs.registry:
        _gym.register(
            id=_env_id_ev,
            entry_point=_EnerConsHouse,
            nondeterministic=True,
            max_episode_steps=time_rows.shape[0],
            kwargs={"demonstrationsPath": "data/" + demo_file, "standardize": standardize},
        )
    _eval_venv = _make_vec_env(
        _env_id_ev,
        rng=np.random.default_rng(_EVAL_SEED),
        n_envs=1,
        post_wrappers=[lambda env, _: _RolloutInfoWrapper(env)],
    )
    print(f"  Running 1000-episode evaluation ...")
    _episode_data = evaluate_policy_with_energy_variables(
        _ppo, _eval_venv, n_eval_episodes=1000, deterministic=True
    )
    _eval_venv.close()
    print(f"  Done — {len(_episode_data)} episodes collected.")
    plot_consumption_statistics(_episode_data, " ", standardize, result_list)

    # Aggregate per-timestep statistics
    _max_ep_len = max(len(ep['variables']['consumption_current']) for ep in _episode_data)
    _all_cons_ep, _all_acts_ep = [], []
    for ep in _episode_data:
        _c = ep['variables']['consumption_current']
        _a = ep['variables']['actions']
        _all_cons_ep.append(_c + [np.nan] * (_max_ep_len - len(_c)))
        _all_acts_ep.append(_a + [np.nan] * (_max_ep_len - len(_a)))
    _cons_arr_ev = np.array(_all_cons_ep)
    _acts_arr_ev = np.array(_all_acts_ep)
    _mean_cons_ev = np.nanmean(_cons_arr_ev, axis=0)
    _std_cons_ev  = np.nanstd(_cons_arr_ev,  axis=0)
    _mean_acts_ev = np.nanmean(_acts_arr_ev, axis=0)
    _std_acts_ev  = np.nanstd(_acts_arr_ev,  axis=0)

    # Denormalize to kWh
    if standardize:
        _val_rng_ev      = result_stats['val']['std']
        _val_min_ev      = result_stats['val']['mean']
        _mean_cons_kw_ev = _mean_cons_ev * _val_rng_ev + _val_min_ev
        _std_cons_kw_ev  = _std_cons_ev  * _val_rng_ev
        _mean_acts_kw_ev = _mean_acts_ev * _val_rng_ev
        _std_acts_kw_ev  = _std_acts_ev  * _val_rng_ev
    else:
        _val_rng_ev      = result_stats['val']['max'] - result_stats['val']['min']
        _val_min_ev      = result_stats['val']['min']
        _mean_cons_kw_ev = _mean_cons_ev * _val_rng_ev + _val_min_ev
        _std_cons_kw_ev  = _std_cons_ev  * _val_rng_ev
        _mean_acts_kw_ev = _mean_acts_ev * _val_rng_ev
        _std_acts_kw_ev  = _std_acts_ev  * _val_rng_ev

    # Plot
    _ts_ev = np.arange(_max_ep_len)
    _fig_cs, (_ax_cs1, _ax_cs2) = plt.subplots(2, 1, figsize=(12, 8))
    _fig_cs.suptitle(f'Consumption Statistics Across {len(_episode_data)} Episodes', fontsize=14)
    _ax_cs1.plot(_ts_ev, _mean_cons_kw_ev, 'b-', label='Mean Consumption', lw=2)
    _ax_cs1.fill_between(_ts_ev,
                         _mean_cons_kw_ev - _std_cons_kw_ev,
                         _mean_cons_kw_ev + _std_cons_kw_ev,
                         alpha=0.3, color='blue', label='± 1 Std Dev')
    _ax_cs1.set_title('Electricity Consumption Over Time')
    _ax_cs1.set_ylabel('Consumption (kWh/h)')
    _ax_cs1.legend()
    _ax_cs1.grid(True, alpha=0.3)
    _ax_cs2.plot(_ts_ev, _mean_acts_kw_ev, 'r-', label='Mean Actions', lw=2)
    _ax_cs2.fill_between(_ts_ev,
                         _mean_acts_kw_ev - _std_acts_kw_ev,
                         _mean_acts_kw_ev + _std_acts_kw_ev,
                         alpha=0.3, color='red', label='± 1 Std Dev')
    _ax_cs2.set_title('Agent Actions Over Time')
    _ax_cs2.set_xlabel('Timestep')
    _ax_cs2.set_ylabel('Action (Δval, kWh/h)')
    _ax_cs2.legend()
    _ax_cs2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{_out_folder}/consumption_statistics{_rsuf}.png", dpi=300)
    plt.close()
    print(f"  Saved: consumption_statistics.png")

    # Metrics vs expert demonstrations
    _gen_cons_flat_ev = np.array([x for ep in _episode_data for x in ep['variables']['consumption_current']])
    _gen_acts_flat_ev = np.array([x for ep in _episode_data for x in ep['variables']['actions']])
    _exp_cons_flat_ev = np.array([x for traj in trajectories for x in traj.obs[:, 0]])
    _exp_acts_flat_ev = np.array([x for traj in trajectories for x in traj.acts.flatten()])

    if standardize:
        _gen_cons_kw_flat_ev = _gen_cons_flat_ev * result_stats['val']['std'] + result_stats['val']['mean']
        _gen_acts_kw_flat_ev = _gen_acts_flat_ev * result_stats['val']['std']
        _exp_cons_kw_flat_ev = _exp_cons_flat_ev * result_stats['val']['std'] + result_stats['val']['mean']
        _exp_acts_kw_flat_ev = _exp_acts_flat_ev * result_stats['val']['std']
    else:
        _gen_cons_kw_flat_ev = _gen_cons_flat_ev * _val_rng_ev + result_stats['val']['min']
        _gen_acts_kw_flat_ev = _gen_acts_flat_ev * _val_rng_ev
        _exp_cons_kw_flat_ev = _exp_cons_flat_ev * _val_rng_ev + result_stats['val']['min']
        _exp_acts_kw_flat_ev = _exp_acts_flat_ev * _val_rng_ev

    _ep_len_ev   = trajectories[0].obs.shape[0]
    _w_dist_ev   = _wasserstein(_gen_cons_kw_flat_ev, _exp_cons_kw_flat_ev)
    _ks_result_ev = _ks_2samp(_exp_acts_kw_flat_ev, _gen_acts_kw_flat_ev)
    _ks_stat_ev   = _ks_result_ev.statistic  # D-statistic ∈ [0,1], matches training formula
    # Mirrors hyperparameter_evaluation.evaluate_hyperparams, including its
    # resolution scaling: per-step sums become kWh via HOURS_PER_STEP, the temporal
    # correlation is taken on 4-hour reference blocks, and the Wasserstein ceiling
    # follows the spread of `val` relative to those blocks. All three are no-ops on
    # 4-hour data, so this reproduces the score the sweep logged.
    _cons_err_ev = HOURS_PER_STEP * abs(
        np.sum(_gen_cons_kw_flat_ev) / (len(_gen_cons_kw_flat_ev) / _ep_len_ev) -
        np.sum(_exp_cons_kw_flat_ev) / (len(_exp_cons_kw_flat_ev) / _ep_len_ev)
    )
    _tcorr_4h_ev, _tcorr_daily_ev, _tcorr_native_ev = _temporal_correlation(
        _gen_cons_kw_flat_ev, _exp_cons_kw_flat_ev, _ep_len_ev,
        steps_per_day=STEPS_PER_DAY
    )
    _exp_by_ep_ev = _exp_cons_kw_flat_ev[
        :(len(_exp_cons_kw_flat_ev) // _ep_len_ev) * _ep_len_ev].reshape(-1, _ep_len_ev)
    _max_w_dist_ev = _REFERENCE_MAX_W_DIST * _spread_ratio(_exp_by_ep_ev, STEPS_PER_DAY)
    # Two scores, differing only in which profile correlation fills the 0.2 slot:
    # the 4-hour reference blocks (the sweep's objective) and the data's own per-step
    # profile. Identical on 4-hour data; on hourly data the _1h one is the stricter.
    _shared_ev = (
        0.30 * _w_dist_ev / _max_w_dist_ev +
        0.20 * _cons_err_ev / 1000 +
        0.15 * _ks_stat_ev +
        0.15 * (1 - max(_tcorr_daily_ev, 0))
    )
    _combined_ev    = _shared_ev + 0.20 * (1 - max(_tcorr_4h_ev, 0))
    _combined_1h_ev = _shared_ev + 0.20 * (1 - max(_tcorr_native_ev, 0))

    # ── Coverage analysis ────────────────────────────────────────────────── #
    import pandas as _pd_cov
    _demo_ts     = _pd_cov.DatetimeIndex(demonstrations.columns)
    _demo_start  = _demo_ts.min()
    _demo_end    = _demo_ts.max()
    _demo_months = _demo_ts.to_period('M').unique()
    _n_demo_months = len(_demo_months)

    # UTCI: check for missing timesteps (NaN across all pods at a given time)
    _utci_var_mask = demonstrations.index.get_level_values('variable') == 'UTCI'
    _utci_ts_ok    = int((~demonstrations.loc[_utci_var_mask].isnull().all(axis=0)).sum())
    _utci_ts_total = len(_demo_ts)
    _utci_months   = _demo_ts[~demonstrations.loc[_utci_var_mask].isnull().all(axis=0)].to_period('M').unique()
    _n_utci_months = len(_utci_months)

    _n_exp_pods    = len(trajectories)          # number of expert users
    _n_exp_flat    = len(_exp_cons_kw_flat_ev)  # total expert timesteps
    _n_gen_flat    = len(_gen_cons_kw_flat_ev)  # total generated timesteps
    _n_gen_eps     = len(_episode_data)

    # Episode-level length consistency
    _exp_ep_len_eff = _n_exp_flat / _n_exp_pods if _n_exp_pods > 0 else float('nan')
    _gen_ep_len_eff = _n_gen_flat / _n_gen_eps  if _n_gen_eps  > 0 else float('nan')
    _ep_len_mismatch = abs(_exp_ep_len_eff - _ep_len_ev) > 0.5 or abs(_gen_ep_len_eff - _ep_len_ev) > 0.5
    _utci_ts_mismatch = _utci_ts_ok < _utci_ts_total

    print(f"\nConsumption Statistics:")
    print(f"  Overall mean consumption: {np.nanmean(_mean_cons_kw_ev):.4f} kWh")
    print(f"  Overall std consumption:  {np.nanmean(_std_cons_kw_ev):.4f} kWh")
    print(f"  Max mean consumption:     {np.nanmax(_mean_cons_kw_ev):.4f} kWh")
    print(f"  Min mean consumption:     {np.nanmin(_mean_cons_kw_ev):.4f} kWh")
    print(f"  Overall mean action:      {np.nanmean(_mean_acts_kw_ev):.4f} kWh delta")
    print(f"\nData Coverage:")
    print(f"  Expert demos:   {_n_exp_pods} pods × {_ep_len_ev} timesteps"
          f"  ({_n_demo_months} months, {_demo_start:%Y-%m} → {_demo_end:%Y-%m})"
          f"  [total: {_n_exp_flat} obs]")
    print(f"  Generated data: {_n_gen_eps} episodes × {_ep_len_ev} timesteps"
          f"  [total: {_n_gen_flat} obs]")
    print(f"  UTCI coverage:  {_utci_ts_ok}/{_utci_ts_total} timesteps have data"
          f"  ({_n_utci_months} months)"
          + ("  [WARNING: missing UTCI timesteps]" if _utci_ts_mismatch else ""))
    if _ep_len_mismatch:
        print(f"  [WARNING] episode-length mismatch:"
              f" expert {_exp_ep_len_eff:.1f} ts/pod,"
              f" generated {_gen_ep_len_eff:.1f} ts/ep,"
              f" env {_ep_len_ev} ts")
    print(f"\nMetrics vs Expert Demonstrations:")
    print(f"  Wasserstein distance:     {_w_dist_ev:.4f}")
    print(f"  KS D-statistic (actions): {_ks_stat_ev:.4f}")
    print(f"  Consumption error:        {_cons_err_ev:.2f} kWh")
    print(f"  Temporal corr 4h:         {_tcorr_4h_ev:.4f}")
    print(f"  Temporal corr daily:      {_tcorr_daily_ev:.4f}")
    print(f"  Temporal corr native:     {_tcorr_native_ev:.4f} "
          f"(per-step, {STEPS_PER_DAY}/day; drives the 1h score)")
    print(f"  Combined score:           {_combined_ev:.4f}")
    print(f"  Combined score (1h):      {_combined_1h_ev:.4f}")

    # Write metrics summary file
    with open(f"{_out_folder}/metrics_summary{_rsuf}.txt", 'w') as _mf:
        _mf.write(f"METRICS SUMMARY\n{'='*60}\n")
        _mf.write(f"Reward file: {reward_file}\n")
        _mf.write(f"Demo file:   {demo_file}\n")
        _mf.write(f"Policy:      {_policy_path}\n")
        _mf.write(f"Standardize: {standardize}\n\n")

        _mf.write(f"DATA COVERAGE\n{'-'*40}\n")
        _mf.write(f"Expert demonstrations:\n")
        _mf.write(f"  Pods (users):         {_n_exp_pods}\n")
        _mf.write(f"  Timesteps per pod:    {_ep_len_ev}\n")
        _mf.write(f"  Total observations:   {_n_exp_flat}\n")
        _mf.write(f"  Period:               {_demo_start:%Y-%m-%d} → {_demo_end:%Y-%m-%d}"
                  f"  ({_n_demo_months} months)\n")
        _mf.write(f"  Months covered:       {', '.join(str(m) for m in sorted(_demo_months))}\n")
        _mf.write(f"Generated data:\n")
        _mf.write(f"  Episodes:             {_n_gen_eps}\n")
        _mf.write(f"  Timesteps per ep:     {_ep_len_ev}\n")
        _mf.write(f"  Total observations:   {_n_gen_flat}\n")
        _mf.write(f"UTCI coverage:\n")
        _mf.write(f"  Timesteps with data:  {_utci_ts_ok}/{_utci_ts_total}")
        if _utci_ts_mismatch:
            _mf.write(f"  [WARNING: {_utci_ts_total - _utci_ts_ok} missing]\n")
        else:
            _mf.write(f"  (complete)\n")
        _mf.write(f"  Months covered:       {_n_utci_months}"
                  + (f" [WARNING: fewer than demo ({_n_demo_months})]"
                     if _n_utci_months < _n_demo_months else "") + "\n")
        if _ep_len_mismatch:
            _mf.write(f"[WARNING] Episode-length mismatch:"
                      f" expert {_exp_ep_len_eff:.1f} ts/pod,"
                      f" generated {_gen_ep_len_eff:.1f} ts/ep,"
                      f" env {_ep_len_ev} ts\n")
        _mf.write("\n")

        _mf.write(f"CONSUMPTION STATISTICS ({len(_episode_data)} episodes)\n{'-'*40}\n")
        _mf.write(f"Overall mean consumption: {np.nanmean(_mean_cons_kw_ev):.4f} kWh\n")
        _mf.write(f"Overall std consumption:  {np.nanmean(_std_cons_kw_ev):.4f} kWh\n")
        _mf.write(f"Final mean consumption:   {_mean_cons_kw_ev[-1]:.4f} kWh\n")
        _mf.write(f"Max mean consumption:     {np.nanmax(_mean_cons_kw_ev):.4f} kWh\n")
        _mf.write(f"Min mean consumption:     {np.nanmin(_mean_cons_kw_ev):.4f} kWh\n")
        _mf.write(f"Overall mean action:      {np.nanmean(_mean_acts_kw_ev):.4f} kWh delta\n")
        _mf.write(f"Overall std action:       {np.nanmean(_std_acts_kw_ev):.4f} kWh delta\n\n")

        _mf.write(f"COMPARISON METRICS vs EXPERT DEMONSTRATIONS\n{'-'*40}\n")
        _mf.write(f"Wasserstein distance (consumption): {_w_dist_ev:.4f}\n")
        _mf.write(f"KS D-statistic (actions):           {_ks_stat_ev:.4f}\n")
        _mf.write(f"Consumption error:                  {_cons_err_ev:.2f} kWh\n")
        _mf.write(f"Temporal correlation 4h:            {_tcorr_4h_ev:.4f}\n")
        _mf.write(f"Temporal correlation daily:         {_tcorr_daily_ev:.4f}\n")
        _mf.write(f"Temporal correlation native:        {_tcorr_native_ev:.4f}\n")
        _mf.write(f"Steps per day:                      {STEPS_PER_DAY}\n")
        _mf.write(f"Wasserstein ceiling used:           {_max_w_dist_ev:.4f}\n")
        _mf.write(f"Combined score:                     {_combined_ev:.4f}\n")
        _mf.write(f"Combined score (1h):                {_combined_1h_ev:.4f}\n\n")

        if _bill_col in d_to_samp.columns and _samp_mean_price is not None:
            _mf.write(f"TAU CALIBRATION (softmax temperature)\n{'-'*40}\n")
            _mf.write(f"  tau_calib:                          {_tau_calib_val:.4f}\n")
            _mf.write(f"  tau_iqr:                            {_tau_iqr_val:.4f}\n")
            _mf.write(f"  ratio (calib / iqr):                "
                      f"{_tau_calib_val / _tau_iqr_val:.2f}×\n")
            _mf.write(f"  empirical mean target (kWh):        {_empirical_mean_kWh:.4f}\n")
            _mf.write(f"  calibrated softmax global mean:     "
                      f"{_opt_global_mean:.4f}\n")
            _mf.write(f"  vmax_calib (shared across years):   {_vmax_sm:.4f}\n")
            _mf.write("\n")

    print(f"  Saved: {_out_folder}/metrics_summary{_rsuf}.txt")

elif _policy_path:
    print(f"\n[WARN] Policy file not found, skipping policy analysis: {_policy_path}")
