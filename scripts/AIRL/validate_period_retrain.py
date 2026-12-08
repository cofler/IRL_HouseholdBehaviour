"""
Mode-2 out-of-sample validation: freeze the learned reward, re-learn a policy
on the validation period (e.g. April), then evaluate against April expert data.

This isolates reward generalisation from policy generalisation: if the re-trained
policy reproduces April behaviour under the frozen reward, the reward encodes real
underlying preferences rather than Q1-specific patterns.

In addition to that out-of-distribution (OOD) check on --input (e.g. the shoulder
periods at the end of April / start of August), the script also runs an
in-distribution check: the ORIGINAL --policy (no retraining) evaluated on the
held-out pods of --training-cluster itself (the main May-July sample). This gives
a same-period baseline to read the OOD retrain score against.

Usage:
    python validate_period_retrain.py
        -i <cluster_file_under_data/>
        --policy <policies/best_xxx.zip>       # warm-start
        --reward <rewards/best_reward_net_xxx>  # frozen
        [--standardize true]
        [--steps 500000]
        [--training-cluster <training_cluster_under_data/>]
"""

import sys
import os
import json
import numpy as np
import pandas as pd
import argparse
import torch

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from imitation_loc.src.imitation.util.util import make_vec_env
from imitation_loc.src.imitation.data.wrappers import RolloutInfoWrapper
from imitation_loc.src.imitation.data.types import Trajectory
from imitation_loc.src.imitation.rewards.reward_wrapper import RewardVecEnvWrapper
from stable_baselines3_loc.stable_baselines3 import PPO
from demonstrations_to_airl import (demonstrations_to_airl, build_trajectories_from_result,
                                    dynamic_prefix_length, pod_ids_from_file, split_pods,
                                    normalize_pod_id, pod_mean_val_from_file)
from hyperparameter_evaluation import evaluate_hyperparams
from environment import EnerConsHouse
import gymnasium as gym


def _select_obs_cols(obs, col_indices):
    """Select a subset of columns from a numpy or torch observation batch."""
    import torch as th
    idx = np.array(col_indices, dtype=np.int64)
    if isinstance(obs, th.Tensor):
        return obs[:, th.from_numpy(idx).to(obs.device)]
    return obs[:, idx]


def _load_raw_context_means(cluster_csv_path):
    """Read cluster CSV; return (sorted_numeric_ctx_names, {var: mean}) including excluded vars.
    Uses the same strict numeric filter as _load_and_pivot: skip if ANY non-null value is
    non-numeric (e.g. categorical columns like price_type, price_bins are excluded)."""
    raw = pd.read_csv(cluster_csv_path, index_col=[0], header=[0, 1], skipinitialspace=True)
    raw = raw.iloc[:, :len(raw.T) - 1]
    df  = raw.iloc[2:].copy()
    candidate_names = sorted(set(
        col[0] for col in df.columns
        if not col[0].startswith(('UTCI', 'val')) and col[0] != 'pod'
    ))
    good_ctx_names = []
    ctx_means = {}
    for var in candidate_names:
        cols = [col for col in df.columns if col[0] == var]
        if not cols:
            continue
        vals_ravel = df[cols].values.ravel()
        non_null = pd.Series(vals_ravel[~pd.isnull(vals_ravel)])
        if pd.to_numeric(non_null, errors='coerce').isna().any():
            continue  # non-numeric variable (same filter as _load_and_pivot)
        numeric_vals = pd.to_numeric(vals_ravel, errors='coerce')
        ctx_means[var] = float(np.nanmean(numeric_vals))
        good_ctx_names.append(var)
    return good_ctx_names, ctx_means


parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('-i', '--input',
    help='validation cluster file(s) under data/ (e.g. cluster_1_202204_ac_ctx.csv)',
    type=str, required=True, nargs='+')
parser.add_argument('--policy',
    help='path to saved policy zip used as warm-start (e.g. policies/best_xxx.zip)',
    type=str, required=True)
parser.add_argument('--reward',
    help='path to saved reward net to freeze (e.g. rewards/best_reward_net_xxx)',
    type=str, required=True)
parser.add_argument('--standardize',
    help='standardize flag used during training (true/false)',
    type=lambda x: x.lower() in ('true', '1', 'yes'),
    default=True)
parser.add_argument('--steps',
    help='PPO training steps on the validation period',
    type=int, default=500_000)
parser.add_argument('--training-cluster',
    help='training cluster file under data/ — used to identify missing variables '
         'when obs dimensions do not match',
    type=str, default=None)
parser.add_argument('--val-start-day', type=int, default=None,
    help='First day-of-month to include in the validation window '
         '(e.g. 17 for the last 2 weeks of April)')
parser.add_argument('--val-end-day', type=int, default=None,
    help='Last day-of-month to include in the validation window '
         '(e.g. 30 for the last 2 weeks of April)')
parser.add_argument('--n_lags', type=int, default=None,
    help='Number of val history lags (val_lag1..N). Default None infers from the data '
         'resolution to preserve a 16h history horizon (4 at 4h, 16 at hourly).')
parser.add_argument('--legacy_obs_order', action='store_true',
    help='Use the historical trajectory obs layout (time features before UTCI24). Required '
         'when validating reward nets trained before the obs-order fix.')
parser.add_argument('--env-bounds',
    help='path to the training run output/env_bounds_<run_id>.json. Default: derived '
         'from --policy. Pins the observation/action space the policy was trained in.',
    dest='env_bounds_file', type=str, default=None)
parser.add_argument('--legacy_bounds', action='store_true',
    help='Ignore any saved bounds and use the historical +/-3 sigma consumption clip '
         'and +/-3.6 action bound. Only for bit-compatible reruns of old experiments.')
parser.add_argument('--holdout-file',
    help='JSON file saved by train_airl.py listing the held-out pod ids. Defaults to '
         'output/holdout_pods_<run_id>.json, with run_id derived from --policy.',
    type=str, default=None)
parser.add_argument('--holdout_frac', type=float, default=0.10,
    help='Fraction used to derive the hold-out when no saved file is found. '
         'Set 0 to train/evaluate on the whole cluster.')
parser.add_argument('--holdout_seed', type=int, default=42,
    help='RNG seed used to derive the hold-out when no saved file is found.')
args = parser.parse_args()

standardize = args.standardize



def _run_id_from_policy(policy_path):
    """Extract the run id from a policies/best[_1h]_<run_id>.zip path.

    train_airl keeps two checkpoints per run - best_<id> for combined_score and
    best_1h_<id> for combined_score_1h - and both belong to the same run, so the
    "_1h" marker has to come off before the id is used to find that run's
    output/holdout_pods_<id>.json and output/env_bounds_<id>.json.
    """
    stem = os.path.splitext(os.path.basename(policy_path))[0]
    for prefix in ("best_1h_", "best_"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def _resolve_holdout_pods(args, standardize):
    """Return the held-out pod ids for this run, or None to use the whole cluster.

    The re-trained policy is trained on the remaining pods and evaluated only on
    these held-out pods. Priority: explicit/saved JSON -> --training-cluster split.
    """
    if args.holdout_frac is not None and args.holdout_frac <= 0:
        print("[holdout] Disabled (--holdout_frac 0): training/evaluating on the whole cluster.")
        return None

    candidates = []
    if args.holdout_file:
        candidates.append(args.holdout_file)
    else:
        run_id = _run_id_from_policy(args.policy)
        candidates.append(f"output/holdout_pods_{run_id}.json")
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "output", f"holdout_pods_{run_id}.json"))
    for path in candidates:
        if os.path.isfile(path):
            try:
                with open(path) as fh:
                    data = json.load(fh)
                pods = {str(p) for p in data.get("holdout_pods", [])}
            except (OSError, ValueError) as e:
                print(f"[holdout] Could not read {path}: {e}")
                continue
            if pods:
                print(f"[holdout] Loaded {len(pods)} held-out pods from {path}")
                return pods

    if args.training_cluster:
        print(f"[holdout] No saved hold-out file found; deriving the {args.holdout_frac:.0%} "
              f"split from --training-cluster {args.training_cluster}.")
        print("[holdout] NOTE: this reproduces train_airl.py's split only if that run was "
              "trained on exactly this one cluster file with the same --holdout_seed. "
              "Prefer the per-run output/holdout_pods_<run_id>.json.")
        _tc = "data/" + args.training_cluster
        try:
            # Only the pod id column and the val block are read, so this stays cheap on
            # hourly cluster files. The consumption statistic is required: the split is
            # stratified on it, so omitting it would silently yield a DIFFERENT hold-out.
            _strata = pod_mean_val_from_file(_tc)
            _, pods = split_pods(pod_ids_from_file(_tc), frac=args.holdout_frac,
                                 seed=args.holdout_seed, strata_values=_strata)
        except (OSError, ValueError) as e:
            print(f"[holdout] Could not derive the split from {args.training_cluster}: {e}")
            return None
        return pods or None

    print("[holdout] WARNING: no saved hold-out file and no --training-cluster; "
          "training/evaluating on the whole cluster.")
    return None



def _resolve_env_bounds(args):
    """Observation/action bounds of the run that produced --policy, or None.

    EnerConsHouse derives its bounds from the expert distribution of whatever file it
    loads, so a policy evaluated on a different period would otherwise be scored in a
    different action space than it was trained in. train_airl writes the training run's
    bounds to output/env_bounds_<run_id>.json; this finds them the same way the
    hold-out file is found. None means "let the env derive its own", which is correct
    when --input is the training period itself.
    """
    if getattr(args, "legacy_bounds", False):
        print("[bounds] --legacy_bounds: pinning the historical +/-3 / +/-3.6 constants.")
        return None
    candidates = []
    if getattr(args, "env_bounds_file", None):
        candidates.append(args.env_bounds_file)
    else:
        run_id = _run_id_from_policy(args.policy)
        candidates.append(f"output/env_bounds_{run_id}.json")
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "output", f"env_bounds_{run_id}.json"))
    for path in candidates:
        if os.path.isfile(path):
            try:
                with open(path) as fh:
                    b = json.load(fh)
                bounds = (b["consumption_low"], b["consumption_high"],
                          b["action_low"], b["action_high"])
                print(f"[bounds] Using the training run's env bounds from {path}: "
                      f"consumption [{bounds[0]:.3f}, {bounds[1]:.3f}], "
                      f"action [{bounds[2]:.3f}, {bounds[3]:.3f}]")
                return bounds
            except (OSError, KeyError, ValueError) as e:
                print(f"[bounds] WARNING: could not read {path}: {e}")
    print("[bounds] No saved env bounds for this run; the environment will derive its "
          "own from --input. That is correct only if --input is the period the policy "
          "was trained on.")
    return None

def _holdout_pods_in_inputs(holdout_pods, input_files):
    """Held-out pods that exist in the cluster file(s) being training/evaluating.

    The hold-out is drawn from the TRAINING period; another period may cover a
    different pod population. Returns None when nothing overlaps, so the caller can
    stop with a clear message instead of a bare ValueError from the loader.
    """
    if not holdout_pods:
        return None
    available = set()
    for f in input_files:
        try:
            available.update(pod_ids_from_file("data/" + f))
        except (OSError, ValueError) as e:
            print(f"[holdout] WARNING: could not read pod ids from data/{f}: {e}")
            return set(holdout_pods)   # let the loader decide
    usable = {normalize_pod_id(p) for p in holdout_pods} & available
    if usable and len(usable) < len(holdout_pods):
        print(f"[holdout] {len(usable)}/{len(holdout_pods)} held-out pods are present in "
              f"{', '.join(input_files)}.")
    return usable or None


holdout_pods = _resolve_holdout_pods(args, standardize)
# Un-intersected copy, kept for the in-distribution validation at the end of the
# script: `holdout_pods` below gets narrowed to whatever overlaps with --input
# (the OOD period), but the training period covers the full hold-out.
_full_holdout_pods = holdout_pods

# ---------------------------------------------------------------------------
# Check files exist
# ---------------------------------------------------------------------------
for _f in args.input:
    if not os.path.isfile("data/" + _f):
        print(f"Cluster file not found, skipping: data/{_f}")
        sys.exit(0)

# Restrict the hold-out to pods this period actually covers (it was drawn from the
# training period, which may cover a different population).
if holdout_pods:
    _resolved = _holdout_pods_in_inputs(holdout_pods, args.input)
    if _resolved is None:
        print(f"[holdout] None of the {len(holdout_pods)} held-out pods appear in "
              f"{', '.join(args.input)} — nothing to evaluate out-of-sample here. "
              f"Re-run with --holdout_frac 0 to score the whole cluster instead. Skipping.")
        sys.exit(0)
    holdout_pods = _resolved

# ---------------------------------------------------------------------------
# Load validation data
# ---------------------------------------------------------------------------
_VAL_EXCL = {'ac_slope_left', 'ac_slope_right', 'ac_spt'}
try:
    result_list = demonstrations_to_airl(["data/" + p for p in args.input], standardize,
                                         excluded_context_vars=_VAL_EXCL, n_lags=args.n_lags,
                                         keep_pods=holdout_pods)
except ValueError as e:
    print(f"[INFO] {e}")
    sys.exit(0)
result      = result_list[0]
time_rows   = result_list[1]

# Restrict to the requested day-of-month window (result.columns is a DatetimeIndex)
if args.val_start_day is not None and args.val_end_day is not None:
    col_mask  = (result.columns.day >= args.val_start_day) & (result.columns.day <= args.val_end_day)
    result    = result.loc[:, col_mask]
    time_rows = time_rows[col_mask].reset_index(drop=True)
    result_list = [result, time_rows] + result_list[2:]
    print(f"Validation window: days {args.val_start_day}–{args.val_end_day}  "
          f"({time_rows.shape[0]} timesteps)")

if result.empty:
    print(f"[INFO] Validation cluster {args.input} contains no PODs — skipping.")
    sys.exit(0)


def _obs_feature_names(result, time_rows):
    """Return the ordered list of feature names that make up one observation."""
    var_names  = list(result.index.get_level_values('variable').unique())
    time_names = list(time_rows.columns)
    split      = dynamic_prefix_length(var_names)
    return var_names[:split] + time_names + var_names[split:]


def _build_trajectories_from_result(result, time_rows):
    return build_trajectories_from_result(result, time_rows,
                                          legacy_obs_order=args.legacy_obs_order,
                                          skip_first_pod=False)


trajectories = _build_trajectories_from_result(result, time_rows)
for _extra_result, _extra_time_rows in result_list[5]:
    if args.val_start_day is not None and args.val_end_day is not None:
        _ecol_mask   = (_extra_result.columns.day >= args.val_start_day) & (_extra_result.columns.day <= args.val_end_day)
        _extra_result    = _extra_result.loc[:, _ecol_mask]
        _extra_time_rows = _extra_time_rows[_ecol_mask].reset_index(drop=True)
    trajectories.extend(_build_trajectories_from_result(_extra_result, _extra_time_rows))
print(f"Loaded {len(trajectories)} trajectories from {args.input}")

# ---------------------------------------------------------------------------
# Load and freeze reward net
# ---------------------------------------------------------------------------
reward_net = torch.load(args.reward, weights_only=False)
reward_net.eval()
for param in reward_net.parameters():
    param.requires_grad_(False)
print(f"Loaded frozen reward net from {args.reward}")

# ---------------------------------------------------------------------------
# Obs-space compatibility: compare validation features with training features
# ---------------------------------------------------------------------------
_use_padding = False
if not args.training_cluster:
    print("[ERROR] --training-cluster is required for obs-space compatibility check.")
    sys.exit(1)

_train_rl       = demonstrations_to_airl(["data/" + args.training_cluster], standardize,
                                         n_lags=args.n_lags)
_train_features = _obs_feature_names(_train_rl[0], _train_rl[1])
_val_features   = _obs_feature_names(result, time_rows)
_val_set        = set(_val_features)
_train_set      = set(_train_features)

_missing_in_val = [f for f in _train_features if f not in _val_set]
_extra_in_val   = [f for f in _val_features   if f not in _train_set]

# Try to get the reward net's expected obs dim from stored observation_space.
# Check the net itself and its .base wrapper (some nets wrap an inner BasicRewardNet).
_reward_expected_dim = None
for _rn_obj in (reward_net, getattr(reward_net, 'base', None)):
    if _rn_obj is not None and hasattr(_rn_obj, 'observation_space'):
        _reward_expected_dim = _rn_obj.observation_space.shape[0]
        break
if _reward_expected_dim is None:
    _reward_expected_dim = len(_train_features)  # best-effort fallback

_val_obs_dim = len(_val_features)

_obs_alignment = None
if _val_obs_dim != _reward_expected_dim:
    if _val_obs_dim < _reward_expected_dim:
        # Try to reconstruct the missing features from the training cluster CSV,
        # which may contain excluded context vars (ac_slope_left, ac_slope_right, ac_spt)
        # that were accidentally included when the 2021 reward nets were trained.
        _all_train_ctx, _train_ctx_means = _load_raw_context_means("data/" + args.training_cluster)
        _train_n_lags = sum(1 for _f in _train_features if str(_f).startswith('val_lag'))
        _val_n_lags   = sum(1 for _f in _val_features   if str(_f).startswith('val_lag'))
        if _train_n_lags != _val_n_lags:
            # Different val_lag counts mean different temporal resolutions (16 lags hourly,
            # 4 lags at 4h). The missing features are consumption history, which cannot be
            # filled with training-cluster means: only context vars can be padded.
            print(f"[SKIP] Resolution mismatch: reward net / training cluster "
                  f"{args.training_cluster} has {_train_n_lags} val lags, validation cluster "
                  f"{args.input} has {_val_n_lags}. The {_train_n_lags - _val_n_lags} missing "
                  f"feature(s) are consumption history (val_lag{_val_n_lags + 1}.."
                  f"val_lag{_train_n_lags}), not context, so they cannot be padded. "
                  f"Rebuild the validation cluster at the training resolution "
                  f"(or pass --n_lags to override). Skipping.")
            sys.exit(0)
        _full_train_features = (
            ['val'] + [f'val_lag{_i}' for _i in range(1, _train_n_lags + 1)] + ['UTCI']
            + list(_train_rl[1].columns)
            + ['UTCI24'] + _all_train_ctx
        )
        if len(_full_train_features) != _reward_expected_dim:
            _extra_in_full  = [f for f in _full_train_features if f not in set(_train_features)]
            _missing_in_val_full = [f for f in _full_train_features if f not in set(_val_features)]
            print(f"[SKIP] val_obs_dim={_val_obs_dim} < reward_net expected={_reward_expected_dim}. "
                  f"Training cluster full feature count ({len(_full_train_features)}) also does not "
                  f"match reward net. Cannot pad safely. Skipping.\n"
                  f"  Full train features  ({len(_full_train_features)}): {_full_train_features}\n"
                  f"  Extra vs filtered    ({len(_extra_in_full)}): {_extra_in_full}\n"
                  f"  Missing from val     ({len(_missing_in_val_full)}): {_missing_in_val_full}")
            sys.exit(0)
        _val_idx_map = {f: i for i, f in enumerate(_val_features)}
        _full_obs_builder = []
        _can_pad = True
        for _fi, _fn in enumerate(_full_train_features):
            if _fn in _val_idx_map:
                _full_obs_builder.append((_fi, _val_idx_map[_fn], None))
            elif _fn in _train_ctx_means:
                _full_obs_builder.append((_fi, None, float(_train_ctx_means[_fn])))
            else:
                print(f"[SKIP] Cannot source feature '{_fn}' for reward net obs padding. Skipping.")
                _can_pad = False
                break
        if not _can_pad:
            sys.exit(0)
        _padded_feature_names = [_fn for _fn in _full_train_features if _fn not in _val_idx_map]
        print(f"[OBS PAD] Padding {len(_padded_feature_names)} feature(s) with training-cluster "
              f"means: {_padded_feature_names}")

        def _pad_obs(obs, _builder=_full_obs_builder, _out=_reward_expected_dim):
            n = obs.shape[0]
            if isinstance(obs, torch.Tensor):
                full = torch.zeros(n, _out, dtype=obs.dtype, device=obs.device)
                for fc, vc, cv in _builder:
                    full[:, fc] = obs[:, vc] if vc is not None else cv
            else:
                full = np.zeros((n, _out), dtype=np.float32)
                for fc, vc, cv in _builder:
                    full[:, fc] = obs[:, vc] if vc is not None else cv
            return full

        _use_padding = True
    else:
        # val has more features than the reward net expects
        if len(_train_features) == _reward_expected_dim:
            # Training cluster matches reward net dims — use it for feature-name alignment
            if _missing_in_val:
                print(f"[SKIP] Validation cluster is missing {len(_missing_in_val)} feature(s) "
                      f"required by the reward net: {_missing_in_val}. Skipping this run.")
                sys.exit(0)
            _val_idx       = {f: i for i, f in enumerate(_val_features)}
            _obs_alignment = [_val_idx[f] for f in _train_features]
            print(f"[OBS ALIGN] Dropping {len(_extra_in_val)} extra val feature(s): {_extra_in_val}.")
        else:
            print(f"[SKIP] val_obs_dim={_val_obs_dim} > reward_net expected={_reward_expected_dim} "
                  f"but training cluster has {len(_train_features)} features "
                  f"(does not match reward net). Cannot align safely. Skipping this run.")
            sys.exit(0)

# Final safety check: test forward pass to catch internal shape mismatches that the
# obs-dim logic above cannot anticipate (e.g. reward nets without observation_space
# whose training cluster proxy does not match the actual training data).
if _use_padding:
    _test_obs_dim = _reward_expected_dim
elif _obs_alignment is not None:
    _test_obs_dim = len(_train_features)
else:
    _test_obs_dim = _val_obs_dim
with torch.no_grad():
    try:
        _d_obs  = torch.zeros((1, _test_obs_dim))
        _d_act  = torch.zeros((1, 1))
        _d_done = torch.zeros(1, dtype=torch.bool)
        reward_net(_d_obs, _d_act, _d_obs, _d_done)
    except RuntimeError as _e:
        print(f"[SKIP] Reward net incompatible with obs_dim={_test_obs_dim} "
              f"(test forward pass failed: {_e}). Skipping this run.")
        sys.exit(0)

# ---------------------------------------------------------------------------
# Register gymnasium environment with validation data
# ---------------------------------------------------------------------------
env_id      = "gymnasium_env/EnerConsHouse-retrain-v0"
eval_env_id = "gymnasium_env/EnerConsHouse-retrain-eval-v0"
env_bounds = _resolve_env_bounds(args)
_common_env_kwargs = {"demonstrationsPath": ["data/" + p for p in args.input], "standardize": standardize,
                      "val_start_day": args.val_start_day, "val_end_day": args.val_end_day,
                      "n_lags": args.n_lags,
                      "excluded_context_vars": {'ac_slope_left', 'ac_slope_right', 'ac_spt'},
                      "legacy_bounds": args.legacy_bounds, "bounds_override": env_bounds}
# Retrain on the NON-held-out pods ...
gym.register(
    id=env_id,
    entry_point=EnerConsHouse,
    nondeterministic=True,
    max_episode_steps=time_rows.shape[0],
    kwargs={**_common_env_kwargs, "exclude_pods": holdout_pods},
)
# ... and evaluate only on the held-out pods.
gym.register(
    id=eval_env_id,
    entry_point=EnerConsHouse,
    nondeterministic=True,
    max_episode_steps=time_rows.shape[0],
    kwargs={**_common_env_kwargs, "keep_pods": holdout_pods},
)

# Training env (n_envs=4) wrapped with the frozen reward
train_venv = make_vec_env(
    env_id,
    rng=np.random.default_rng(42),
    n_envs=4,
    post_wrappers=[lambda env, _: RolloutInfoWrapper(env)],
)
if _use_padding:
    def _padded_reward_fn(state, action, next_state, done, **kw):
        return reward_net.predict_processed(
            _pad_obs(state), action, _pad_obs(next_state), done, **kw)
    reward_wrapped_venv = RewardVecEnvWrapper(train_venv, reward_fn=_padded_reward_fn)
elif _obs_alignment is not None:
    _align_idx     = _obs_alignment
    _rnet_obs_dim  = _reward_expected_dim
    def _aligned_reward_fn(state, action, next_state, done, **kw):
        return reward_net.predict_processed(
            _select_obs_cols(state,      _align_idx),
            action,
            _select_obs_cols(next_state, _align_idx),
            done, **kw)
    reward_wrapped_venv = RewardVecEnvWrapper(train_venv, reward_fn=_aligned_reward_fn)
else:
    reward_wrapped_venv = RewardVecEnvWrapper(train_venv, reward_fn=reward_net.predict_processed)

# ---------------------------------------------------------------------------
# Variable comparison summary (training features already loaded above)
# ---------------------------------------------------------------------------
print(f"\nValidation cluster features ({len(_val_features)}): {_val_features}")
print(f"Training cluster features  ({len(_train_features)}): {_train_features}")
if _use_padding:
    print(f"Full reward-net feature list ({_reward_expected_dim}): {_full_train_features}")
    print(f"Padded features (training-cluster means): {_padded_feature_names}")
if _missing_in_val: print(f"Missing in validation : {_missing_in_val}")
if _extra_in_val:   print(f"Extra in validation   : {_extra_in_val}")

# ---------------------------------------------------------------------------
# Initialize policy on the validation env.
# Load saved policy without env first to safely inspect its obs dim.
# PPO.load(env=...) raises ValueError on mismatch before diagnostics print.
# ---------------------------------------------------------------------------
_learner_tmp   = PPO.load(args.policy, device='cpu')
policy_obs_dim = _learner_tmp.observation_space.shape[0]
env_obs_dim    = train_venv.observation_space.shape[0]
if env_obs_dim == policy_obs_dim:
    learner = PPO.load(args.policy, env=reward_wrapped_venv, device='cpu')
    _warm_started = True
    print(f"Warm-started policy from {args.policy}")
else:
    learner = PPO("MlpPolicy", reward_wrapped_venv, device='cpu',
                  policy_kwargs=dict(_learner_tmp.policy_kwargs))
    _warm_started = False
    print(f"[WARN] Obs dim mismatch (env={env_obs_dim}, policy={policy_obs_dim}): "
          f"training from scratch with same net_arch.")
del _learner_tmp

# ---------------------------------------------------------------------------
# Re-train policy on validation period under frozen reward
# ---------------------------------------------------------------------------
print(f"Re-training policy for {args.steps} steps on {args.input[0]} ...")
learner.learn(total_timesteps=args.steps)
reward_wrapped_venv.close()

# ---------------------------------------------------------------------------
# Evaluate re-trained policy against April expert trajectories
# (plain env, no reward wrapper — only policy behaviour matters here)
# ---------------------------------------------------------------------------
eval_venv = make_vec_env(
    eval_env_id,
    rng=np.random.default_rng(42),
    n_envs=1,
    post_wrappers=[lambda env, _: RolloutInfoWrapper(env)],
)
# Scale the consumption-error ceiling proportionally to the episode length.
# Reference: 1000 kWh was calibrated for a ~30-day episode at 4-hour resolution.
_n_val_days = (args.val_end_day - args.val_start_day + 1) if args.val_start_day is not None else 30
_expected_max_cons = 1000 * _n_val_days / 30

combined_score, metrics = evaluate_hyperparams(
    learner, trajectories, result_list, standardize, eval_env=eval_venv,
    expected_max_consumption_error=_expected_max_cons,
)
eval_venv.close()

# ---------------------------------------------------------------------------
# Print metrics summary
# ---------------------------------------------------------------------------
_window_str = (f"days {args.val_start_day}–{args.val_end_day} "
               f"({time_rows.shape[0]} timesteps / {_n_val_days} days)"
               if args.val_start_day is not None else "full period")
print("\n" + "=" * 60)
print("RETRAIN VALIDATION METRICS SUMMARY")
print(f"  Input files : {', '.join(args.input)}")
print(f"  Val window  : {_window_str}")
print(f"  Policy      : {args.policy}  ({'warm-start' if _warm_started else 'scratch, same arch'})")
print(f"  Reward      : {args.reward}  (frozen)")
print(f"  Retrain steps: {args.steps}")
print(f"  Standardize : {standardize}")
print(f"  Held-out pods: {len(holdout_pods) if holdout_pods else 'all (hold-out disabled)'}")
print("=" * 60)
print(f"  Combined score           : {combined_score:.4f}")
print(f"  Wasserstein distance     : {metrics['wasserstein_distance']:.4f}")
print(f"  Consumption error (kWh)  : {metrics['consumption_error']:.2f}")
print(f"  KS D-statistic (actions) : {metrics['kg_actions_norm']:.4f}")
print(f"  Temporal corr 4h         : {metrics['temporal_correlation_4h']:.4f}")
print(f"  Temporal corr daily      : {metrics['temporal_correlation_daily']:.4f}")
print("=" * 60)

# ---------------------------------------------------------------------------
# In-distribution validation: evaluate the ORIGINAL (non-retrained) policy on
# the held-out pods of the training period itself (e.g. May-July). No reward
# net or retraining involved here — this is a same-period baseline to read the
# OOD retrain score above against.
# ---------------------------------------------------------------------------
print(f"\nRunning in-distribution validation on the training period "
      f"({args.training_cluster}) held-out pods ...")

_indist_holdout = (_holdout_pods_in_inputs(_full_holdout_pods, [args.training_cluster])
                    if _full_holdout_pods else None)

if not _full_holdout_pods:
    print("[holdout] Hold-out disabled (--holdout_frac 0); skipping in-distribution "
          "validation (it would just re-score the training data).")
elif not _indist_holdout:
    print(f"[holdout] None of the {len(_full_holdout_pods)} held-out pods appear in "
          f"{args.training_cluster} — skipping in-distribution validation.")
else:
    try:
        _indist_result_list = demonstrations_to_airl(
            ["data/" + args.training_cluster], standardize,
            excluded_context_vars=_VAL_EXCL, n_lags=args.n_lags,
            keep_pods=_indist_holdout)
    except ValueError as e:
        print(f"[INFO] {e}")
        _indist_result_list = None

    if _indist_result_list is None or _indist_result_list[0].empty:
        print(f"[INFO] Training cluster {args.training_cluster} contains no held-out "
              f"PODs — skipping in-distribution validation.")
    else:
        _indist_result    = _indist_result_list[0]
        _indist_time_rows = _indist_result_list[1]

        _indist_trajectories = _build_trajectories_from_result(_indist_result, _indist_time_rows)
        for _extra_result, _extra_time_rows in _indist_result_list[5]:
            _indist_trajectories.extend(_build_trajectories_from_result(_extra_result, _extra_time_rows))
        print(f"Loaded {len(_indist_trajectories)} in-distribution trajectories from "
              f"{args.training_cluster}")

        _indist_env_id = "gymnasium_env/EnerConsHouse-retrain-indist-v0"
        gym.register(
            id=_indist_env_id,
            entry_point=EnerConsHouse,
            nondeterministic=True,
            max_episode_steps=_indist_time_rows.shape[0],
            kwargs={"demonstrationsPath": ["data/" + args.training_cluster], "standardize": standardize,
                    "n_lags": args.n_lags, "keep_pods": _indist_holdout,
                    "excluded_context_vars": {'ac_slope_left', 'ac_slope_right', 'ac_spt'},
                    "legacy_bounds": args.legacy_bounds, "bounds_override": env_bounds},
        )
        _indist_venv = make_vec_env(
            _indist_env_id,
            rng=np.random.default_rng(42),
            n_envs=1,
            post_wrappers=[lambda env, _: RolloutInfoWrapper(env)],
        )

        _orig_learner = PPO.load(args.policy, device='cpu')
        _orig_learner.policy.set_training_mode(False)

        _indist_policy_obs_dim = _orig_learner.observation_space.shape[0]
        _indist_env_obs_dim    = _indist_venv.observation_space.shape[0]
        if _indist_env_obs_dim != _indist_policy_obs_dim:
            print(f"[SKIP] In-distribution obs dim mismatch (env={_indist_env_obs_dim}, "
                  f"policy={_indist_policy_obs_dim}). Skipping in-distribution validation.")
            _indist_venv.close()
        else:
            _indist_combined_score, _indist_metrics = evaluate_hyperparams(
                _orig_learner, _indist_trajectories, _indist_result_list, standardize,
                eval_env=_indist_venv,
            )
            _indist_venv.close()

            print("\n" + "=" * 60)
            print("IN-DISTRIBUTION VALIDATION METRICS SUMMARY (same-period holdout)")
            print(f"  Input file  : {args.training_cluster}")
            print(f"  Policy      : {args.policy}  (original, not retrained)")
            print(f"  Standardize : {standardize}")
            print(f"  Held-out pods: {len(_indist_holdout)}")
            print("=" * 60)
            print(f"  Combined score           : {_indist_combined_score:.4f}")
            print(f"  Wasserstein distance     : {_indist_metrics['wasserstein_distance']:.4f}")
            print(f"  Consumption error (kWh)  : {_indist_metrics['consumption_error']:.2f}")
            print(f"  KS D-statistic (actions) : {_indist_metrics['kg_actions_norm']:.4f}")
            print(f"  Temporal corr 4h         : {_indist_metrics['temporal_correlation_4h']:.4f}")
            print(f"  Temporal corr daily      : {_indist_metrics['temporal_correlation_daily']:.4f}")
            print("=" * 60)
