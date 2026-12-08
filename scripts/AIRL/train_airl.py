import torch
import os
import pickle
import shutil
import datetime
import json
import numpy as np
import pandas as pd
import math
from imitation_loc.src.imitation.util.util import make_vec_env
from imitation_loc.src.imitation.util.networks import RunningNorm, EMANorm
from imitation_loc.src.imitation.algorithms.adversarial.airl import AIRL
from imitation_loc.src.imitation.rewards.reward_nets import BasicShapedRewardNet, NormalizedRewardNet, ContextEncoderRewardNet
from imitation_loc.src.imitation.data.wrappers import RolloutInfoWrapper
from imitation_loc.src.imitation.data.types import Trajectory
from stable_baselines3_loc.stable_baselines3 import PPO
from stable_baselines3_loc.stable_baselines3 import ppo
from stable_baselines3_loc.stable_baselines3.common.evaluation import evaluate_policy_with_energy_variables, plot_consumption_statistics
from read_logger import parse_training_logs
from hyperparameter_evaluation import evaluate_hyperparams
from ppo_sample_extractor import extract_ppo_samples, plot_ppo_samples
from demonstrations_to_airl import (demonstrations_to_airl, build_trajectories_from_result,
                                    pod_ids_from_file, normalize_pod_id)
# matplotlib.use('Qt5Agg')
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from environment import EnerConsHouse, LEGACY_ACTION_BOUND
from resolution import describe as describe_resolution, scale_gamma

# Historical ceiling of the action_scale curriculum in the vendored PPO policy,
# paired with environment.LEGACY_ACTION_BOUND: the ratio between them is what is
# preserved when the environment widens its action space.
LEGACY_ACTION_SCALE_MAX = 3.0
import gymnasium as gym
import cyclic_encoding 
import wandb
import argparse
import time
import holidays
import gc
import sys
import atexit
import signal
import glob
import tempfile
from imitation_loc.src.imitation.util import logger as imit_logger
# ---------------------------------------------------------------------------
# /tmp cleanup infrastructure
# ---------------------------------------------------------------------------
# Create a single controlled temp dir for this job BEFORE setting tempfile.tempdir,
# so it lands in the real /tmp. All subsequent Python tempfile.mkdtemp() /
# gettempdir() calls (imitation logger, WandB media/artifact staging, matplotlib,
# etc.) will use this dir instead of scattering files across /tmp.
_JOB_TMPDIR = tempfile.mkdtemp(prefix="airl_job_")
tempfile.tempdir = _JOB_TMPDIR
os.environ["TMPDIR"] = _JOB_TMPDIR
# Snapshot /tmp/wandb* BEFORE any wandb.init() so we can remove only the
# entries this job created (WandB background processes bypass tempfile.tempdir).
_WANDB_TMP_BEFORE: set[str] = set(glob.glob("/tmp/wandb*"))
# Track active WandB run dirs so they are removed on crash or SIGTERM.
_active_run_dirs: set[str] = set()


def _cleanup_run_dirs(*_):
    # 1. Per-run WandB dirs (registered in train())
    for d in list(_active_run_dirs):
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)
    # 2. Job-level TMPDIR (imitation-*, tmp*wandb-*, generic tmp*)
    # Delete contents but always recreate the dir itself so that tempfile.tempdir
    # remains valid for subsequent runs in the same sweep job.
    if os.path.exists(_JOB_TMPDIR):
        shutil.rmtree(_JOB_TMPDIR, ignore_errors=True)
    os.makedirs(_JOB_TMPDIR, exist_ok=True)
    # 3. WandB-internal /tmp files (wandb-* dirs, wandb_gpu_stats-*.sock)
    for _p in glob.glob("/tmp/wandb*"):
        if _p not in _WANDB_TMP_BEFORE:
            try:
                if os.path.isdir(_p):
                    shutil.rmtree(_p, ignore_errors=True)
                else:
                    os.unlink(_p)
            except OSError:
                pass


atexit.register(_cleanup_run_dirs)
signal.signal(signal.SIGTERM, _cleanup_run_dirs)
parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('-i', '--input', help='input cluster file(s) under data/; pass multiple -i flags or space-separated paths to combine periods', type=str, required=True, nargs='+')
parser.add_argument('-sid', '--sweep_id', help='sweep_id', type=str, required=True)
parser.add_argument('-val', '--validation',
    help='validation cluster file(s) under data/ (e.g. April); not used in training',
    type=str, required=False, nargs='+', default=None)
parser.add_argument('--price_mode', choices=['mean_bill', 'pun'], default='mean_bill',
    help='Price context variable: mean_bill (default, per-pod billing cost) or pun (daily PUN market price)')
parser.add_argument('--excluded_vars', nargs='*', default=[],
    help='Variable names to exclude from the state (dynamic: UTCI/UTCI24; or any context var name)')
parser.add_argument('--sweep_count', type=int, default=None,
    help='Max sweep trials to run (None = unlimited). Set to e.g. 5 for ablation runs.')
parser.add_argument('--wandb_group', type=str, default=None,
    help='WandB group name for tagging ablation runs (e.g. ablation_utci)')
parser.add_argument('--n_lags', type=int, default=None,
    help='Number of val history lags (val_lag1..N). Default None infers from the data '
         'resolution to preserve a 16h history horizon (4 at 4h, 16 at hourly).')
parser.add_argument('--legacy_obs_order', action='store_true',
    help='Reproduce the historical trajectory obs layout (time features before UTCI24, '
         'mismatching EnerConsHouse). Intended only for bit-compatible reruns of 4h experiments.')
parser.add_argument('--legacy_bounds', action='store_true',
    help='Pin the environment to the historical +/-3 sigma consumption clip and +/-3.6 '
         'action bound instead of widening them to cover the expert distribution. '
         'Intended only for bit-compatible reruns of 4h experiments.')
parser.add_argument('--legacy_gamma', action='store_true',
    help='Use the swept gamma per step instead of rescaling it to the 4-hour physical '
         'discount horizon. No effect on 4-hour data; on hourly data it shortens the '
         'horizon 4x. Intended only for bit-compatible reruns.')
parser.add_argument('--holdout_frac', type=float, default=0.10,
    help='Fraction of pods held out of training for out-of-sample validation. '
         'The same deterministic split is saved per run for validate_period*.py. Set 0 to disable.')
parser.add_argument('--holdout_seed', type=int, default=42,
    help='RNG seed for the deterministic pod hold-out split.')
args = parser.parse_args()
sweep_id = args.sweep_id
print(f'sweep_id {sweep_id}')


def _load_pun_daily(data_dir: str):
    """Load PUN CSVs and return a daily-mean Series in €/kWh (same loading logic as SM_preproc)."""
    pun_files = glob.glob(os.path.join(data_dir, "*_PUN.csv"))
    if not pun_files:
        raise FileNotFoundError(f"No *_PUN.csv files found in {data_dir}/")
    frames = []
    for pf in pun_files:
        df = pd.read_csv(pf)
        df['Data'] = pd.to_datetime(df['Data'], format='%d/%m/%Y')
        df['€/MWh'] = df['€/MWh'].astype(str).str.replace(',', '.').astype(float)
        frames.append(df)
    pun = pd.concat(frames, ignore_index=True).drop_duplicates(subset=['Data', 'Ora'])
    pun['pun_datetime'] = pun['Data'] + pd.to_timedelta(pun['Ora'] - 1, unit='h')
    pun['pun_value'] = pun['€/MWh'] / 1000  # €/MWh → €/kWh
    pun_daily = pun.set_index('pun_datetime')[['pun_value']].resample('D').mean()['pun_value']
    print(f"[price_mode=pun] Loaded PUN: {pun_daily.index.min()} → {pun_daily.index.max()}, "
          f"{pun_daily.notna().sum()} valid daily values")
    return pun_daily


print(f"[price_mode] {args.price_mode}")
pun_daily = _load_pun_daily("data") if args.price_mode == 'pun' else None
# ---------------------------------------------------------------------------
# Time guard: stop the agent before it polls for a new run that won't fit
# within the HPC job's walltime limit.  The check runs AFTER each completed
# run, so wandb never sees an "unstarted" or crashed entry.
# ---------------------------------------------------------------------------
JOB_START_TIME              = time.time()
JOB_DURATION_LIMIT_SECONDS  = 24 * 3600   # match the SLURM/PBS walltime
TIME_GUARD_BUFFER_SECONDS   = 1800        # 30 min safety margin
NORMALIZE_MAP = {
    "batchnorm":    torch.nn.BatchNorm1d,
    "running_norm": RunningNorm,
    "ema_norm":     EMANorm,
    "layer_norm":   torch.nn.LayerNorm,
    "none":         None,
}
ACTIVATION_MAP = {
    "leaky_relu": torch.nn.LeakyReLU,
    "relu":       torch.nn.ReLU,
    "elu":        torch.nn.ELU,
    "gelu":       torch.nn.GELU,
    "silu":       torch.nn.SiLU,
    "tanh":       torch.nn.Tanh,
}


# _build_trajectories_from_result has moved to demonstrations_to_airl.build_trajectories_from_result
def _usable_holdout_pods(holdout_pods, val_paths):
    """Held-out pods that actually exist in the validation period's cluster files.

    The hold-out is drawn from the training period; a different period may cover a
    different pod population. Returns None (= use every pod) when the intersection is
    empty, so a period mismatch degrades to an in-sample check instead of killing the
    sweep trial with a ValueError from demonstrations_to_airl.
    """
    if not holdout_pods:
        return None
    val_pods = set()
    for p in val_paths:
        try:
            val_pods.update(pod_ids_from_file("data/" + p))
        except (OSError, ValueError) as e:
            print(f"[holdout] WARNING: could not read pod ids from data/{p}: {e}")
            return None
    usable = {normalize_pod_id(p) for p in holdout_pods} & val_pods
    if not usable:
        print(f"[holdout] WARNING: none of the {len(holdout_pods)} held-out pods appear in "
              f"{', '.join(val_paths)}; validating on the whole validation cluster instead "
              f"(this is NOT a household-level out-of-sample test).")
        return None
    if len(usable) < len(holdout_pods):
        print(f"[holdout] {len(usable)}/{len(holdout_pods)} held-out pods are present in the "
              f"validation period; validating on those.")
    return usable


def validate_on_period(learner, val_paths, standardize, pun_data=None, holdout_pods=None,
                       env_bounds=None):
    """Evaluate the trained policy on an out-of-sample validation period.

    env_bounds pins the validation env to the training run's observation/action
    space. Without it the env would derive its own from the validation period's
    expert distribution, and the policy would be scored in a space it was never
    trained in.
    """
    holdout_pods = _usable_holdout_pods(holdout_pods, val_paths)
    val_result_list = demonstrations_to_airl(["data/" + p for p in val_paths], standardize,
                                             pun_data=pun_data, n_lags=args.n_lags,
                                             keep_pods=holdout_pods)
    val_result      = val_result_list[0]
    val_time_rows   = val_result_list[1]

    val_trajectories = build_trajectories_from_result(val_result, val_time_rows, args.excluded_vars,
                                                      legacy_obs_order=args.legacy_obs_order,
                                                      skip_first_pod=False)
    for _extra_result, _extra_time_rows in val_result_list[5]:
        val_trajectories.extend(build_trajectories_from_result(_extra_result, _extra_time_rows, args.excluded_vars,
                                                               legacy_obs_order=args.legacy_obs_order,
                                                               skip_first_pod=False))
    print(f"Validation trajectories: {len(val_trajectories)}")
    val_env_id = "gymnasium_env/EnerConsHouse-val-v0"
    # Drop any registration left by an earlier sweep trial: its kwargs carry that
    # trial's `standardize` / excluded_vars / pod filter, which need not match this one.
    gym.registry.pop(val_env_id, None)
    try:
        gym.register(
            id=val_env_id,
            entry_point=EnerConsHouse,
            nondeterministic=True,
            max_episode_steps=val_time_rows.shape[0],
            kwargs={"demonstrationsPath": ["data/" + p for p in val_paths], "standardize": standardize,
                    "pun_data": pun_data, "n_lags": args.n_lags,
                    "keep_pods": holdout_pods,
                    "legacy_bounds": args.legacy_bounds,
                    "bounds_override": env_bounds,
                    "excluded_context_vars": [v for v in args.excluded_vars if v not in ('UTCI', 'UTCI24')],
                    "excluded_dynamic_vars": [v for v in args.excluded_vars if v in ('UTCI', 'UTCI24')]},
        )
    except Exception as _e:
        print(f"[WARN] could not (re-)register {val_env_id}: {_e}")

    val_venv = make_vec_env(
        val_env_id,
        rng=np.random.default_rng(42),
        n_envs=1,
        post_wrappers=[lambda env, _: RolloutInfoWrapper(env)],
    )
    policy_obs_dim = learner.observation_space.shape[0]
    env_obs_dim    = val_venv.observation_space.shape[0]
    if env_obs_dim != policy_obs_dim:
        print(f"[WARN] Skipping validation: obs dim mismatch "
              f"(env={env_obs_dim}, policy={policy_obs_dim}). "
              f"Re-run smartmeter_clustering for the validation period to include "
              f"all {policy_obs_dim} features, or use validate_period.py with "
              f"--training-cluster to identify the missing variables.")
        val_venv.close()
        return None, {}
    val_score, val_metrics = evaluate_hyperparams(
        learner, val_trajectories, val_result_list, standardize, eval_env=val_venv
    )
    val_venv.close()
    return val_score, val_metrics


def train(config = None):
    _run_start = time.time()
    sweep_run = wandb.init(
        project="AIRL_1",
        config=wandb.config,
        group=args.wandb_group,
    )
    wandb.config.update({"input_path": args.input}, allow_val_change=True)
    # Register the local WandB run dir so the atexit/SIGTERM handler can clean it
    # up if the job crashes or is killed before reaching the normal rmtree call.
    _run_local_dir = os.path.dirname(sweep_run.dir)  # .../run-xxx/ (parent of files/)
    _active_run_dirs.add(_run_local_dir)
    # Create the imitation logger inside the WandB run dir instead of /tmp so it
    # gets removed together with the run dir on both normal exit and crash/SIGTERM.
    _airl_log_dir = os.path.join(_run_local_dir, "imitation_logs")
    _custom_logger = imit_logger.configure(_airl_log_dir)
    config = wandb.config
    
    N_RL_TRAIN_STEPS = config.training_steps
    n_steps = config.n_steps
    batch_size = int(n_steps * config.batch_size_ratio)
    demo_batch_size = config.demo_batch_size
    demo_minibatch_size = int(demo_batch_size * config.demo_minibatch_ratio)
    gen_size = config.gen_size
    gen_activation = torch.nn.modules.activation.LeakyReLU
    n_epochs = config.n_epochs
    ent_coef= config.ent_coef
    vf_coef = config.vf_coef
    clip_range_vf = config.clip_range_vf
    gen_learning_rate = config.gen_learning_rate
    gen_weight_decay = config.gen_weight_decay
    gamma_per_step = config.gamma
    clip_range = config.clip_range
    obs_log_scale = config.obs_log_scale
    actions_log_scale = config.actions_log_scale
    max_grad_norm = config.max_grad_norm
    reward_size = config.reward_size
    normalize_input_layer = NORMALIZE_MAP[config.normalize_input_layer]
    disc_activation = ACTIVATION_MAP[config.disc_activation]
    dropout_prob= config.dropout_prob
    disc_learning_rate_f = config.disc_learning_rate_f if config.disc_learning_rate_f > config.disc_learning_rate_i else config.disc_learning_rate_i
    disc_learning_rate_i = config.disc_learning_rate_i
    disc_lr_warmup = config.disc_lr_warmup
    disc_weight_decay = config.disc_weight_decay
    n_disc_updates_per_round = config.n_disc_updates_per_round
    noise_log_scale = config.noise_log_scale
    action_scale_step = config.action_scale_step
    max_grad_norm_disc = config.max_grad_norm_disc
    # Stop immediately if there isn't enough time left to complete a full-budget run.
    computational_budget = config.computational_budget
    standardize = config.standardize
    n_hid_layers = config.n_hid_layers
    use_context_encoder = getattr(config, 'use_context_encoder', False) 
    context_embedding_dim = config.context_embedding_dim
    context_hid_size = config.context_hid_size

    # Load all periods together so normalization stats are computed from combined data.
    # A deterministic fraction of pods is held out of training (holdout_role='train'),
    # so validate_period*.py can later evaluate on truly unseen pods.
    result_list = demonstrations_to_airl(["data/" + p for p in args.input], standardize,
                                         pun_data=pun_daily, n_lags=args.n_lags,
                                         holdout_frac=args.holdout_frac if args.holdout_frac > 0 else None,
                                         holdout_seed=args.holdout_seed, holdout_role='train')
    _train_meta = result_list[6] if len(result_list) > 6 else {}
    holdout_pods = _train_meta.get('holdout_pods') or set()
    result = result_list[0]
    time_rows = result_list[1]
    demo_len = result.index.get_level_values('variable').nunique()  # Dynamic: number of unique variables

    trajectories = build_trajectories_from_result(result, time_rows, args.excluded_vars,
                                                  legacy_obs_order=args.legacy_obs_order)

    # Extra periods (already normalized with combined stats, returned by demonstrations_to_airl)
    for _extra_result, _extra_time_rows in result_list[5]:
        trajectories.extend(build_trajectories_from_result(_extra_result, _extra_time_rows, args.excluded_vars,
                                                           legacy_obs_order=args.legacy_obs_order))
    print(f"Total trajectories across all periods: {len(trajectories)}")
    n_pods = result.index.get_level_values('pod').nunique()
    wandb.log({"n_pods": n_pods})

    if holdout_pods:
        os.makedirs("output", exist_ok=True)
        _holdout_path = f"output/holdout_pods_{sweep_run.id}.json"
        _train_pods_only = _train_meta.get('train_pods') or set()
        with open(_holdout_path, "w") as _hf:
            json.dump({
                "run_id": sweep_run.id,
                "input": list(args.input),
                "holdout_frac": args.holdout_frac,
                "holdout_seed": args.holdout_seed,
                "n_pods": int(len(_train_pods_only) + len(holdout_pods)),
                "stratified_by": "mean_val",
                "split_balance": _train_meta.get('split_balance') or {},
                "holdout_pods": sorted(holdout_pods),
            }, _hf, indent=2)
        print(f"Held out {len(holdout_pods)} pods from training -> {_holdout_path}")
        wandb.log({"n_holdout_pods": len(holdout_pods)})
        # Balance of the consumption-stratified split, so a bad draw is visible in W&B
        # instead of silently shifting val/combined_score.
        for _k, _v in (_train_meta.get('split_balance') or {}).items():
            wandb.log({f"holdout/{_k}": _v})

    SEED = int(getattr(config, 'seed', 42))
    env_id = "gymnasium_env/EnerConsHouse-v0"
    gym.register(
        id=env_id,
        entry_point=EnerConsHouse,
        nondeterministic=True,
        max_episode_steps=time_rows.shape[0],
        kwargs = {"demonstrationsPath": ["data/" + p for p in args.input],
                  "standardize": standardize,
                  "pun_data": pun_daily, "n_lags": args.n_lags,
                  "exclude_pods": holdout_pods,
                  "legacy_bounds": args.legacy_bounds,
                  "excluded_context_vars": [v for v in args.excluded_vars if v not in ('UTCI', 'UTCI24')],
                  "excluded_dynamic_vars": [v for v in args.excluded_vars if v in ('UTCI', 'UTCI24')]}
    )
    venv = make_vec_env(
        "gymnasium_env/EnerConsHouse-v0",
        rng=np.random.default_rng(SEED),
        n_envs=4,
        post_wrappers=[
            lambda env, _: RolloutInfoWrapper(env)
        ]
    )
    # Wipe any pods touched by construction-time resets so the n_pods_used
    # counter starts at 0 the moment airl_trainer.train() begins.
    # Access envs directly because env_method() routes through
    # get_wrapper_attr, which is missing on this gymnasium version.
    for _e in venv.envs:
        _e.unwrapped.reset_pods_seen()

    # Single source of truth for the dynamic/context split and lag count, matching
    # EnerConsHouse (val + N lags + present UTCI/UTCI24 + 5 time features).
    n_dynamic_features = venv.envs[0].unwrapped._n_dynamic

    def _n_pods_used_so_far():
        seen_sets = [e.unwrapped.get_pods_seen() for e in venv.envs]
        return len(set().union(*seen_sets))
    # Lightweight eval env (n_envs=1) used by evaluate_hyperparams for correct
    # temporal-correlation computation. Created once and reused for all periodic
    # and final evaluate_hyperparams calls to avoid repeated construction overhead.
    _periodic_eval_venv = make_vec_env(
        "gymnasium_env/EnerConsHouse-v0",
        rng=np.random.default_rng(SEED),
        n_envs=1,
        post_wrappers=[lambda env, _: RolloutInfoWrapper(env)],
    )
        
    _meta = result_list[6] if len(result_list) > 6 else {}
    # gamma discounts per step, so a fixed sweep value means a 4x shorter horizon in
    # hours on hourly data. Rescale it to hold the physical horizon of the 4-hour
    # reference constant; scale_gamma is the identity at 6 steps/day, so 4-hour runs
    # keep the swept value exactly.
    _steps_per_day = _meta.get('steps_per_day') or 6
    gamma = gamma_per_step if args.legacy_gamma else scale_gamma(gamma_per_step, _steps_per_day)
    print(f"[resolution] {describe_resolution(_steps_per_day)}; gamma "
          f"{gamma_per_step} -> {gamma:.6f}"
          f"{' (legacy, unscaled)' if args.legacy_gamma else ''}")
    wandb.log({"demonstrations" : ", ".join(args.input)})
    wandb.config.update({"excluded_vars": ",".join(args.excluded_vars) if args.excluded_vars else "none",
                         "ablation_group": args.wandb_group or "none",
                         "steps_per_day": _steps_per_day,
                         "n_lags": _meta.get('n_lags'),
                         "gamma_per_step": gamma_per_step,
                         "gamma_effective": gamma,
                         "legacy_bounds": args.legacy_bounds,
                         "legacy_gamma": args.legacy_gamma,
                         "legacy_obs_order": args.legacy_obs_order}, allow_val_change=True)
    
    _env0 = venv.envs[0].unwrapped
    _env_bounds = (float(_env0.consumption_low), float(_env0.consumption_high),
                   float(_env0.action_low), float(_env0.action_high))
    os.makedirs("output", exist_ok=True)
    with open(f"output/env_bounds_{sweep_run.id}.json", "w") as _bf:
        json.dump({"run_id": sweep_run.id, "input": list(args.input),
                   "steps_per_day": _steps_per_day,
                   "legacy_bounds": args.legacy_bounds,
                   "consumption_low": _env_bounds[0], "consumption_high": _env_bounds[1],
                   "action_low": _env_bounds[2], "action_high": _env_bounds[3]}, _bf, indent=2)

    _env_action_high = float(np.max(venv.action_space.high))
    _action_scale_max = LEGACY_ACTION_SCALE_MAX * (_env_action_high / LEGACY_ACTION_BOUND)
    print(f"[resolution] action space +/-{_env_action_high:.3f}, "
          f"action_scale ceiling {_action_scale_max:.3f}")

    learner = PPO(
        n_steps=n_steps,
        env=venv,
        policy=ppo.MlpPolicy,
        net_arch = dict(pi=[gen_size, gen_size], vf=[gen_size, gen_size]),
        batch_size=batch_size,
        n_epochs = n_epochs,
        ent_coef=ent_coef,
        clip_range_vf = clip_range_vf,
        learning_rate=gen_learning_rate,
        optim_class = torch.optim.AdamW, 
        weight_decay = gen_weight_decay,
        gamma=gamma,
        clip_range=clip_range,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        seed=SEED,
        obs_log_scale = obs_log_scale,
        actions_log_scale = actions_log_scale,
        distribution = "Laplace",
        policy_kwargs = dict(
                activation_fn = gen_activation,
                action_scale_step = action_scale_step,
                # The mean-action clamp used to stop at a hardcoded 3.0 against a fixed
                # +/-3.6 action space. Keep that same share of whatever action space the
                # environment derived, so the policy's reach scales with the expert's.
                action_scale_max = _action_scale_max,
                )
    )
    if use_context_encoder:
        full_obs_dim = venv.observation_space.shape[0]
        context_input_dim = full_obs_dim - n_dynamic_features
        reduced_obs_dim = n_dynamic_features + context_embedding_dim
        # Take the bounds from the environment rather than re-hardcoding +/-3: the env
        # widens them to cover the expert distribution, and a narrower box here would
        # clip the context encoder's view of exactly the high-consumption states the
        # widening was meant to make reachable.
        _obs_lo = float(np.min(venv.observation_space.low))
        _obs_hi = float(np.max(venv.observation_space.high))
        reduced_obs_space = gym.spaces.Box(
            low=np.full(reduced_obs_dim, _obs_lo, dtype=np.float32),
            high=np.full(reduced_obs_dim, _obs_hi, dtype=np.float32),
        )
        base_shaped_net = BasicShapedRewardNet(
            observation_space=reduced_obs_space,
            action_space=venv.action_space,
            # State-only reward g(s): Fu et al. 2018 (Sec. 4.1) require this for
            # dynamics-disentangled, transferable rewards.
            use_action=False,
            reward_hid_sizes=(reward_size,) * n_hid_layers,
            potential_hid_sizes=(reward_size, reward_size),
            normalize_input_layer=normalize_input_layer,
            activation=disc_activation,
            dropout_prob=dropout_prob,
        )
        reward_net = ContextEncoderRewardNet(
            base=base_shaped_net,
            full_observation_space=venv.observation_space,
            n_dynamic_features=n_dynamic_features,
            context_input_dim=context_input_dim,
            context_embedding_dim=context_embedding_dim,
            context_hid_sizes=(context_hid_size,),
            activation=disc_activation,
            dropout_prob=dropout_prob,
        )
        reward_net = NormalizedRewardNet(reward_net, RunningNorm)
    else:
        reward_net = BasicShapedRewardNet(
            observation_space=venv.observation_space,
            action_space=venv.action_space,
            # State-only reward g(s): Fu et al. 2018 (Sec. 4.1) require this for
            # dynamics-disentangled, transferable rewards.
            use_action=False,
            reward_hid_sizes=(reward_size,) * n_hid_layers,
            potential_hid_sizes=(reward_size, reward_size),
            normalize_input_layer=normalize_input_layer,
            activation=disc_activation,
            dropout_prob=dropout_prob,
        )
        reward_net = NormalizedRewardNet(reward_net, RunningNorm)
    
    disc_opt_kwargs = {
        "i_lr": disc_learning_rate_i,
        "f_lr": disc_learning_rate_f,
        "warmup": disc_lr_warmup,
        "weight_decay": disc_weight_decay,
        "betas": (0.5, 0.999),
    }
    airl_trainer = AIRL(
        demonstrations=trajectories,
        demo_batch_size=demo_batch_size,
        demo_minibatch_size = demo_minibatch_size,
        n_disc_updates_per_round = n_disc_updates_per_round,
        noise_log_scale = noise_log_scale,
        venv=venv,
        gen_algo=learner,
        reward_net=reward_net,
        init_tensorboard=False,
        init_tensorboard_graph=False,
        disc_opt_kwargs=disc_opt_kwargs,
        disc_opt_cls=torch.optim.AdamW,
        max_grad_norm_disc = max_grad_norm_disc,
        computational_budget = computational_budget,
        n_dynamic_features = n_dynamic_features,
        custom_logger=_custom_logger,
    )
    
    _EVAL_INTERVAL = 10 * 60      # seconds (~12-18 evals for a 2-3 h run)
    _last_periodic_eval = [time.time()]
    # Two running minima, over the same evaluations. They differ only in which profile
    # correlation the score used: combined_score scores the 4-hour reference blocks (the
    # sweep's objective, comparable across resolutions), combined_score_1h the data's own
    # per-step profile. On 4-hour data the two are identical and so are their minima; on
    # hourly data the 1h one is the stricter reading, so each keeps its own checkpoint.
    _best_score = [float('inf')]   # minimum combined_score seen across all evals
    _best_step  = [0]              # training step where that minimum was reached
    _best_score_1h = [float('inf')]
    _best_step_1h  = [0]

    def _save_best(tag, run_id):
        os.makedirs("policies", exist_ok=True)
        os.makedirs("rewards", exist_ok=True)
        learner.save(f"policies/best{tag}_{run_id}")
        torch.save(reward_net, f"rewards/best{tag}_reward_net_{run_id}")

    def _track_best(score, metrics, step):
        """Update both running minima and checkpoint whichever improved."""
        if score < _best_score[0]:
            _best_score[0], _best_step[0] = score, step
            _save_best("", sweep_run.id)
        score_1h = metrics.get('combined_score_1h')
        if score_1h is not None and score_1h < _best_score_1h[0]:
            _best_score_1h[0], _best_step_1h[0] = score_1h, step
            _save_best("_1h", sweep_run.id)

    def periodic_eval_callback(round_num):
        now = time.time()
        if now - _last_periodic_eval[0] >= _EVAL_INTERVAL:
            print(f"[Round {round_num}] Periodic hyperparam evaluation...")
            try:
                score, metrics = evaluate_hyperparams(
                    learner, trajectories, result_list, standardize,
                    eval_env=_periodic_eval_venv,
                )
                step = airl_trainer._global_step
                wandb.log({f"periodic/{k}": v for k, v in metrics.items()}, step=step)
                wandb.log({"n_pods_used": _n_pods_used_so_far()}, step=step)
                _track_best(score, metrics, step)
            except Exception as e:
                print(f"[Round {round_num}] Periodic eval failed: {e}")
            _last_periodic_eval[0] = now
    venv.seed(SEED)
    airl_trainer.train(N_RL_TRAIN_STEPS, callback=periodic_eval_callback)
    wandb.log({"n_pods_used": _n_pods_used_so_far()})
    with open(airl_trainer.logger.get_dir() + "/log.txt", 'r') as f:
        logs = f.read()
        train_stats = parse_training_logs(logs)
        for step, row in train_stats.iterrows():
            log_dict = {col: val for col, val in row.items() if pd.notna(val) and col != 'report_index'}
            wandb.log(log_dict, step=int(step))
    run_name = f"{sweep_run.sweep_id}_{sweep_run.name}"
    # Logging locally and to WandB
    
    # with open(airl_trainer.logger.get_dir() + "/params.csv", 'w', newline='') as csvfile:
    
    combined_score, metrics_dict = evaluate_hyperparams(
        learner, trajectories, result_list, standardize,
        eval_env=_periodic_eval_venv,
    )
    final_step = airl_trainer._global_step
    _track_best(combined_score, metrics_dict, final_step)
    wandb.log({"combined_score": combined_score})
    wandb.log(metrics_dict)
    wandb.log({"best_combined_score": _best_score[0], "best_combined_score_step": _best_step[0],
               "best_policy_path": f"policies/best_{sweep_run.id}.zip",
               "best_combined_score_1h": _best_score_1h[0],
               "best_combined_score_1h_step": _best_step_1h[0],
               "best_policy_1h_path": f"policies/best_1h_{sweep_run.id}.zip"})
    print(f"best combined_score    {_best_score[0]:.4f} @ step {_best_step[0]} "
          f"-> policies/best_{sweep_run.id}.zip")
    print(f"best combined_score_1h {_best_score_1h[0]:.4f} @ step {_best_step_1h[0]} "
          f"-> policies/best_1h_{sweep_run.id}.zip")

    _periodic_eval_venv.close()
    del airl_trainer
    gc.collect()
    eval_venv = make_vec_env(
        "gymnasium_env/EnerConsHouse-v0",
        rng=np.random.default_rng(SEED),
        n_envs=1,
        post_wrappers=[lambda env, _: RolloutInfoWrapper(env)]
    )
    episode_data = evaluate_policy_with_energy_variables(learner, eval_venv, n_eval_episodes=1000, deterministic=True)
    eval_venv.close()
    plot_consumption_statistics(episode_data, run_name, standardize, result_list)
    if args.validation:
        val_score, val_metrics = validate_on_period(learner, args.validation, standardize, pun_daily,
                                                    holdout_pods=holdout_pods,
                                                    env_bounds=_env_bounds)
        if val_score is not None:
            wandb.log({"val/combined_score": val_score})
            wandb.log({"val/" + k: v for k, v in val_metrics.items()})
            print(f"Validation combined score: {val_score:.4f}")
    pickle_filename = f"output/{run_name}_{str(datetime.datetime.now()).replace(':', '_')}.pkl"
    with open(pickle_filename, 'wb') as f:
        pickle.dump(episode_data, f)
    print(f"Saved pickle file: {pickle_filename}")
    # saving the reward net (best policy already saved during training)
    torch.save(reward_net, "rewards/reward_net_" +
               str(datetime.datetime.now()).replace(":", "_") + "_" + run_name)
    local_run_dir = os.path.dirname(sweep_run.dir)  # sweep_run.dir is .../run-xxx/files/
    wandb.finish()
    # Delete local WandB run directory now that everything is synced to the cloud.
    # Also deregister from the crash-cleanup set so atexit does not try again.
    _active_run_dirs.discard(local_run_dir)
    if os.path.exists(local_run_dir):
        shutil.rmtree(local_run_dir)
        print(f"Deleted local WandB run directory: {local_run_dir}")
    # Clean up WandB-internal /tmp files (sockets, wandb-* dirs) and _JOB_TMPDIR contents
    # for this run. _JOB_TMPDIR itself stays alive across multiple runs in the same job;
    # its final deletion happens in the atexit handler after the last run.
    _cleanup_run_dirs()


wandb.agent(sweep_id, train, project="AIRL_1", count=args.sweep_count)
