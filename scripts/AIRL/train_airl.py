import torch
import os
import pickle
import shutil
import datetime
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
from demonstrations_to_airl import demonstrations_to_airl
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from environment import EnerConsHouse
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


def _build_trajectories_from_result(result, time_rows, excluded_vars=None):
    """Build AIRL Trajectory objects from a single demonstrations_to_airl result."""
    if excluded_vars:
        mask = ~result.index.get_level_values('variable').isin(excluded_vars)
        result = result[mask]
    trajectories = []
    col_indexes = range(0, len(result.iloc[0]))
    demo_len = result.index.get_level_values('variable').nunique()
    for i in range(1, int(len(result) / demo_len)):
        demo = result.iloc[i*demo_len:(i+1)*demo_len, :].reset_index(drop=True)
        demo.columns = col_indexes
        demo = pd.concat([demo.iloc[:6], time_rows.T, demo.iloc[6:]])
        actions = demo.iloc[0].diff().iloc[1:].to_numpy()
        actions = actions.reshape((len(actions), 1))
        demo = np.array(demo.to_numpy(), dtype=float)
        actions = np.array(actions, dtype=float)
        trajectories.append(Trajectory(obs=demo.T, acts=actions,
                            infos=actions.flatten(), terminal=True))
    return trajectories


def validate_on_period(learner, val_paths, standardize, pun_data=None):
    """Evaluate the trained policy on an out-of-sample validation period."""
    val_result_list = demonstrations_to_airl(["data/" + p for p in val_paths], standardize,
                                             pun_data=pun_data)
    val_result      = val_result_list[0]
    val_time_rows   = val_result_list[1]
    val_trajectories = _build_trajectories_from_result(val_result, val_time_rows, args.excluded_vars)
    for _extra_result, _extra_time_rows in val_result_list[5]:
        val_trajectories.extend(_build_trajectories_from_result(_extra_result, _extra_time_rows, args.excluded_vars))
    print(f"Validation trajectories: {len(val_trajectories)}")
    val_env_id = "gymnasium_env/EnerConsHouse-val-v0"
    try:
        gym.register(
            id=val_env_id,
            entry_point=EnerConsHouse,
            nondeterministic=True,
            max_episode_steps=val_time_rows.shape[0],
            kwargs={"demonstrationsPath": "data/" + val_paths[0], "standardize": standardize,
                    "pun_data": pun_data,
                    "excluded_context_vars": [v for v in args.excluded_vars if v not in ('UTCI', 'UTCI24')],
                    "excluded_dynamic_vars": [v for v in args.excluded_vars if v in ('UTCI', 'UTCI24')]},
        )
    except Exception:
        pass  # already registered in a prior run of the same process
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
    gamma = config.gamma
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
    n_dynamic_features = 12
    # Load all periods together so normalization stats are computed from combined data
    result_list = demonstrations_to_airl(["data/" + p for p in args.input], standardize,
                                         pun_data=pun_daily)
    result = result_list[0]
    time_rows = result_list[1]
    demo_len = result.index.get_level_values('variable').nunique()  # Dynamic: number of unique variables
    trajectories = _build_trajectories_from_result(result, time_rows, args.excluded_vars)
    # Extra periods (already normalized with combined stats, returned by demonstrations_to_airl)
    for _extra_result, _extra_time_rows in result_list[5]:
        trajectories.extend(_build_trajectories_from_result(_extra_result, _extra_time_rows, args.excluded_vars))
    print(f"Total trajectories across all periods: {len(trajectories)}")
    n_pods = result.index.get_level_values('pod').nunique()
    wandb.log({"n_pods": n_pods})
    SEED = int(getattr(config, 'seed', 42))
    env_id = "gymnasium_env/EnerConsHouse-v0"
    gym.register(
        id=env_id,
        entry_point=EnerConsHouse,
        nondeterministic=True,
        max_episode_steps=time_rows.shape[0],
        kwargs = {"demonstrationsPath": "data/" + args.input[0],
                  "standardize": standardize,
                  "pun_data": pun_daily,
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
        
    wandb.log({"demonstrations" : ", ".join(args.input)})
    wandb.config.update({"excluded_vars": ",".join(args.excluded_vars) if args.excluded_vars else "none",
                         "ablation_group": args.wandb_group or "none"}, allow_val_change=True)
    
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
                )
    )
    if use_context_encoder:
        full_obs_dim = venv.observation_space.shape[0]
        context_input_dim = full_obs_dim - n_dynamic_features
        reduced_obs_dim = n_dynamic_features + context_embedding_dim
        reduced_obs_space = gym.spaces.Box(
            low=np.full(reduced_obs_dim, -3.0 if standardize else 0.0, dtype=np.float32),
            high=np.full(reduced_obs_dim, 3.0 if standardize else 1.0, dtype=np.float32),
        )
        base_shaped_net = BasicShapedRewardNet(
            observation_space=reduced_obs_space,
            action_space=venv.action_space,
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
    _best_score = [float('inf')]  # minimum combined_score seen across all evals
    _best_step  = [0]             # training step where that minimum was reached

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
                if score < _best_score[0]:
                    _best_score[0] = score
                    _best_step[0]  = step
                    os.makedirs("policies", exist_ok=True)
                    learner.save(f"policies/best_{sweep_run.id}")
                    os.makedirs("rewards", exist_ok=True)
                    torch.save(reward_net, f"rewards/best_reward_net_{sweep_run.id}")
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
    if combined_score < _best_score[0]:
        _best_score[0] = combined_score
        _best_step[0]  = final_step
        os.makedirs("policies", exist_ok=True)
        learner.save(f"policies/best_{sweep_run.id}")
        os.makedirs("rewards", exist_ok=True)
        torch.save(reward_net, f"rewards/best_reward_net_{sweep_run.id}")
    wandb.log({"combined_score": combined_score})
    wandb.log(metrics_dict)
    wandb.log({"best_combined_score": _best_score[0], "best_combined_score_step": _best_step[0],
               "best_policy_path": f"policies/best_{sweep_run.id}.zip"})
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
        val_score, val_metrics = validate_on_period(learner, args.validation, standardize, pun_daily)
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
