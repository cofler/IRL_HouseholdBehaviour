import torch
import pickle
import torch.nn as nn
import os
import math
import time
import datetime
import numpy as np
import pandas as pd
import torch as th
import shutil
import atexit
import signal
import glob
import tempfile
from imitation_loc.src.imitation.util.util import make_vec_env
from imitation_loc.src.imitation.util.networks import RunningNorm
from imitation_loc.src.imitation.algorithms.adversarial.airl import AIRL
from imitation_loc.src.imitation.rewards.reward_nets import BasicShapedRewardNet, NormalizedRewardNet, ContextEncoderRewardNet
from imitation_loc.src.imitation.data.wrappers import RolloutInfoWrapper
from imitation_loc.src.imitation.data.types import Trajectory
from imitation_loc.src.imitation.util import logger as imit_logger
from stable_baselines3_loc.stable_baselines3 import PPO
from stable_baselines3_loc.stable_baselines3 import ppo
# matplotlib.use('Qt5Agg')
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from environment import EnerConsHouse
import gymnasium as gym
import wandb
import argparse
import yaml
from demonstrations_to_airl import demonstrations_to_airl


# ---------------------------------------------------------------------------
# /tmp cleanup infrastructure
# ---------------------------------------------------------------------------
_JOB_TMPDIR = tempfile.mkdtemp(prefix="airl_job_")
tempfile.tempdir = _JOB_TMPDIR
os.environ["TMPDIR"] = _JOB_TMPDIR

_WANDB_TMP_BEFORE: set[str] = set(glob.glob("/tmp/wandb*"))

def _cleanup(*_):
    if os.path.exists(_JOB_TMPDIR):
        shutil.rmtree(_JOB_TMPDIR, ignore_errors=True)
    for _p in glob.glob("/tmp/wandb*"):
        if _p not in _WANDB_TMP_BEFORE:
            try:
                if os.path.isdir(_p):
                    shutil.rmtree(_p, ignore_errors=True)
                else:
                    os.unlink(_p)
            except OSError:
                pass

atexit.register(_cleanup)
signal.signal(signal.SIGTERM, _cleanup)



parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('-i', '--input', help='input CSV file', type=str, default=None)
parser.add_argument('-c', '--config', help='config YAML file', type=str, default=None)
parser.add_argument('-w', '--wandb-run',
                    help='"{sweep_id}_{run_name}" – fetches config from wandb, overrides --input and --config',
                    type=str, default=None)
parser.add_argument('-t', '--training-steps', help='override training_steps as number of AIRL rounds (auto-multiplied by n_steps * n_envs)', type=int, default=None)
parser.add_argument('--price_mode', choices=['mean_bill', 'pun'], default='mean_bill',
                    help='Price context variable: mean_bill (default, per-pod billing cost) or pun (daily PUN market price). '
                         'Not stored in the wandb config, so pass it explicitly when reproducing a pun-trained run.')
args = parser.parse_args()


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

if args.wandb_run:
    api = wandb.Api()
    sweep_id_part, run_name_part = args.wandb_run.split('_', 1)
    sweep = api.sweep(f"AIRL_1/{sweep_id_part}")
    matching = [r for r in sweep.runs if r.name == run_name_part or r.id == run_name_part]
    if not matching:
        raise ValueError(f"No wandb run found with name or id='{run_name_part}' in sweep '{sweep_id_part}'")
    wandb_run_ref = matching[0]
    data = {k: {"value": v} for k, v in wandb_run_ref.config.items()}
    input_path = wandb_run_ref.config.get("input_path")
    if input_path is None:
        if args.input is None:
            raise ValueError(
                "Could not find 'input_path' in the wandb run config. "
                "Pass --input explicitly alongside --wandb-run."
            )
        input_path = args.input
    config_path = None
else:
    if args.input is None or args.config is None:
        parser.error("--input and --config are required when --wandb-run is not provided")
    config_path = args.config
    input_path = args.input
    with open(config_path, 'r') as file:
        data = yaml.safe_load(file)

gen_activation = torch.nn.modules.activation.LeakyReLU
normalize_input_layer= torch.nn.modules.batchnorm.BatchNorm1d
disc_activation = torch.nn.modules.activation.LeakyReLU
action_scale_step = data['action_scale_step']['value']
actions_log_scale = data['actions_log_scale']['value']
clip_range = data['clip_range']['value']
clip_range_vf = data['clip_range_vf']['value']
disc_learning_rate_f = data['disc_learning_rate_f']['value']
disc_learning_rate_i = data['disc_learning_rate_i']['value']
disc_lr_warmup = data['disc_lr_warmup']['value']
disc_weight_decay = data['disc_weight_decay']['value']
dropout_prob = data['dropout_prob']['value']
ent_coef = data['ent_coef']['value']
gamma = data['gamma']['value']
gen_learning_rate = data['gen_learning_rate']['value']
gen_size = data['gen_size']['value']
gen_weight_decay = data['gen_weight_decay']['value']
max_grad_norm = data['max_grad_norm']['value']
max_grad_norm_disc = data['max_grad_norm_disc']['value']
n_disc_updates_per_round = data['n_disc_updates_per_round']['value']
n_epochs = data['n_epochs']['value']
n_steps = data['n_steps']['value']
batch_size = int(n_steps * data['batch_size_ratio']['value'])
demo_batch_size = data['demo_batch_size']['value']
demo_minibatch_size = int(demo_batch_size * data['demo_minibatch_ratio']['value'])
noise_log_scale = data['noise_log_scale']['value']
obs_log_scale = data['obs_log_scale']['value']
reward_size = data['reward_size']['value']
N_ENVS = 4
training_steps = data['training_steps']['value']
if args.training_steps is not None:
    training_steps = args.training_steps * n_steps * N_ENVS
vf_coef = data['vf_coef']['value']
computational_budget = data['computational_budget']['value']
n_hid_layers = data['n_hid_layers']['value']
standardize = data['standardize']['value']
use_context_encoder = data.get('use_context_encoder', {}).get('value', False)
context_embedding_dim = data.get('context_embedding_dim', {}).get('value', 8)
context_hid_size = data.get('context_hid_size', {}).get('value', 32)
n_dynamic_features = 12

# input_path may be a single str (yaml/--input) or a list (wandb sweep config
# stores --input with nargs='+'); demonstrations_to_airl accepts either form.
if isinstance(input_path, str):
    demo_arg = "data/" + input_path
else:
    demo_arg = ["data/" + p for p in input_path]
result_list = demonstrations_to_airl(demo_arg, standardize, pun_data=pun_daily)
result = result_list[0]
time_rows = result_list[1]


def _build_trajectories_from_result(result, time_rows):
    """Build AIRL Trajectory objects from a single demonstrations_to_airl result."""
    trajectories = []
    col_indexes = range(0, len(result.iloc[0]))
    demo_len = result.index.get_level_values('variable').nunique()  # Dynamic: number of unique variables
    for i in range(1, int(len(result) / demo_len)):
        demo = result.iloc[i*demo_len:(i+1)*demo_len, :].reset_index(drop=True)
        demo.columns = col_indexes
        demo = pd.concat([demo.iloc[:6], time_rows.T, demo.iloc[6:]])
        actions = demo.iloc[0].diff().iloc[1:].to_numpy()  # val is in the first row, we use its diff as actions
        actions = actions.reshape((len(actions), 1))
        demo = np.array(demo.to_numpy(), dtype=float)
        actions = np.array(actions, dtype=float)
        trajectories.append(Trajectory(obs=demo.T, acts=actions,
                            infos=actions.flatten(), terminal=True))
    return trajectories


trajectories = _build_trajectories_from_result(result, time_rows)
# Extra periods (already normalized with combined stats, returned by demonstrations_to_airl)
for _extra_result, _extra_time_rows in result_list[5]:
    trajectories.extend(_build_trajectories_from_result(_extra_result, _extra_time_rows))
print(f"Total trajectories across all periods: {len(trajectories)}")


SEED = 42

env_id = "gymnasium_env/EnerConsHouse-v0"
gym.register(
    id=env_id,
    entry_point=EnerConsHouse,
    nondeterministic=True,
    max_episode_steps=time_rows.shape[0],
    kwargs = {"demonstrationsPath" : demo_arg if isinstance(demo_arg, str) else demo_arg[0],
              "standardize" : standardize,
              "pun_data" : pun_daily}
)

venv = make_vec_env(
    "gymnasium_env/EnerConsHouse-v0",
    rng=np.random.default_rng(SEED),
    n_envs=N_ENVS,
    post_wrappers=[
        lambda env, _: RolloutInfoWrapper(env)
    ]
)

disc_learning_rate_f = disc_learning_rate_f if disc_learning_rate_f > disc_learning_rate_i else disc_learning_rate_i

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
    optim_class = th.optim.AdamW,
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
            action_scale_step = action_scale_step,)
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
    init_tensorboard=True,
    init_tensorboard_graph=True,
    disc_opt_kwargs=disc_opt_kwargs,
    disc_opt_cls=th.optim.AdamW,
    max_grad_norm_disc = max_grad_norm_disc,
    computational_budget = computational_budget,
    n_dynamic_features = n_dynamic_features,
    custom_logger=imit_logger.configure(os.path.join(_JOB_TMPDIR, "imitation_logs")),
)

print(airl_trainer.logger.get_dir())

params = {"n_steps": n_steps, "batch_size": batch_size, "demo_batch_size": demo_batch_size, "demo_minibatch_size": demo_minibatch_size,
          "gen_size": gen_size, "n_epochs": n_epochs, "ent_coef" : ent_coef, "gen_learning_rate": gen_learning_rate,
          "gen_activation" : gen_activation, "vf_coef" : vf_coef, "clip_range_vf" : clip_range_vf,
          "gamma": gamma, "clip_range" : clip_range, "obs_log_scale" : obs_log_scale, "actions_log_scale" : actions_log_scale,
          "max_grad_norm" : max_grad_norm, "reward_size" : reward_size, "normalize_input_layer" : normalize_input_layer,
          "activation" : disc_activation, "dropout_prob" : dropout_prob, "disc_learning_rate_f" : disc_learning_rate_f,
          "disc_learning_rate_i" : disc_learning_rate_i, "disc_lr_warmup" : disc_lr_warmup,
          "max_grad_norm_disc" : max_grad_norm_disc, "n_disc_updates_per_round" : n_disc_updates_per_round,
          "noise_log_scale" : noise_log_scale, "training_steps" : training_steps,
          "use_context_encoder" : use_context_encoder, "context_embedding_dim" : context_embedding_dim,
          "context_hid_size" : context_hid_size}

wandb_run = wandb.init(
    project="AIRL_1",
    config=params
)

run_name = f"{wandb_run.sweep_id}_{wandb_run.name}"

from hyperparameter_evaluation import evaluate_hyperparams

eval_venv_periodic = make_vec_env(
    "gymnasium_env/EnerConsHouse-v0",
    rng=np.random.default_rng(SEED),
    n_envs=1,
    post_wrappers=[lambda env, _: RolloutInfoWrapper(env)]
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
                eval_env=eval_venv_periodic
            )
            step = airl_trainer._global_step
            wandb.log({f"periodic/{k}": v for k, v in metrics.items()}, step=step)
            if score < _best_score[0]:
                _best_score[0] = score
                _best_step[0]  = step
                os.makedirs("policies", exist_ok=True)
                learner.save(f"policies/best_{wandb_run.id}")
        except Exception as e:
            print(f"[Round {round_num}] Periodic eval failed: {e}")
        _last_periodic_eval[0] = now

venv.seed(SEED)
airl_trainer.train(training_steps, callback=periodic_eval_callback)

# Logging locally and to WandB

import csv
with open(airl_trainer.logger.get_dir() + "/params.csv", 'w', newline='') as csvfile:
    w = csv.DictWriter(csvfile, params.keys())
    w.writeheader()
    w.writerow(params)

with open(airl_trainer.logger.get_dir() + "/log.txt", 'r') as f:
    logs = f.read()
    from read_logger import parse_training_logs
    train_stats = parse_training_logs(logs)
    print("Available metrics:", train_stats.columns.tolist())
    print("Sample of gen/rollout/ep_rew_wrapped_mean:", train_stats['gen/rollout/ep_rew_mean'].head())
    for step, row in train_stats.iterrows():
        log_dict = {col: val for col, val in row.items() if pd.notna(val) and col != 'report_index'}
        wandb.log(log_dict, step=int(step))


from stable_baselines3_loc.stable_baselines3.common.evaluation import evaluate_policy_with_energy_variables, plot_consumption_statistics
eval_venv = make_vec_env(
    "gymnasium_env/EnerConsHouse-v0",
    rng=np.random.default_rng(SEED),
    n_envs=1,
    post_wrappers=[lambda env, _: RolloutInfoWrapper(env)]
)
episode_data = evaluate_policy_with_energy_variables(learner, eval_venv, n_eval_episodes=1000, deterministic=True)
eval_venv.close()
plot_consumption_statistics(episode_data, run_name, standardize, result_list)

pickle_filename = f"output/{run_name}_{str(datetime.datetime.now()).replace(':', '_')}.pkl"
with open(pickle_filename, 'wb') as f:
    pickle.dump(episode_data, f)
print(f"Saved pickle file: {pickle_filename}")

# pickle_filename = "output/None_summer-serenity-330_2025-12-19 13_19_00.276773.pkl"
# with open(pickle_filename, 'rb') as f:
#     loaded_data = pickle.load(f)

combined_score, metrics_dict = evaluate_hyperparams(learner, trajectories, result_list, standardize,
                                                    eval_env=eval_venv_periodic)
final_step = airl_trainer._global_step
if combined_score < _best_score[0]:
    _best_score[0] = combined_score
    _best_step[0]  = final_step
    os.makedirs("policies", exist_ok=True)
    learner.save(f"policies/best_{wandb_run.id}")
wandb.log({"combined_score": combined_score})
wandb.log(metrics_dict)
wandb.log({"best_combined_score": _best_score[0], "best_combined_score_step": _best_step[0],
           "best_policy_path": f"policies/best_{wandb_run.id}.zip"})
eval_venv_periodic.close()

# saving the model
os.makedirs("policies", exist_ok=True)
learner.save(f"policies/policy_{run_name}")
torch.save(reward_net, "rewards/reward_net_" +
           str(datetime.datetime.now()).replace(":", "_") + "_" + run_name)

local_run_dir = os.path.dirname(wandb_run.dir)  # wandb_run.dir is .../run-xxx/files/
wandb.finish()


# Delete local WandB run directory now that everything is synced to the cloud,
# then clean up _JOB_TMPDIR and any WandB-internal /tmp entries.
if os.path.exists(local_run_dir):
    shutil.rmtree(local_run_dir)
    print(f"Deleted local WandB run directory: {local_run_dir}")
_cleanup()
