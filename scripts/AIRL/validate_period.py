"""
Standalone out-of-sample validation script.

Loads a saved policy and evaluates it against a validation cluster file
(e.g. April data that was not used during training), computing the same
metrics as evaluate_hyperparams: Wasserstein distance, consumption error,
KS D-statistic, 4-hour and daily temporal correlation, and combined score.

Usage:
    python validate_period.py -i <cluster_file_under_data/> --policy <path/to/best_xxx.zip>
                              [--standardize true]
                              [--training-cluster <training_cluster_under_data/>]

Multiple validation files can be combined with space-separated paths or
multiple -i flags (treated identically to train_airl.py's -i argument).
"""

import sys
import os
import numpy as np
import pandas as pd
import argparse

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from imitation_loc.src.imitation.util.util import make_vec_env
from imitation_loc.src.imitation.data.wrappers import RolloutInfoWrapper
from imitation_loc.src.imitation.data.types import Trajectory
from stable_baselines3_loc.stable_baselines3 import PPO
from demonstrations_to_airl import demonstrations_to_airl
from hyperparameter_evaluation import evaluate_hyperparams
from environment import EnerConsHouse
import gymnasium as gym


parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('-i', '--input',
    help='validation cluster file(s) under data/ (e.g. april_cluster.csv)',
    type=str, required=True, nargs='+')
parser.add_argument('--policy',
    help='path to saved policy zip (e.g. policies/best_xxx.zip)',
    type=str, required=True)
parser.add_argument('--standardize',
    help='standardize flag used during training (true/false)',
    type=lambda x: x.lower() in ('true', '1', 'yes'),
    default=True)
parser.add_argument('--training-cluster',
    help='training cluster file under data/ — used to identify which variables are missing '
         'in the validation cluster when obs dimensions do not match',
    type=str, default=None)
args = parser.parse_args()

standardize = args.standardize

# ---------------------------------------------------------------------------
# Load validation data
# ---------------------------------------------------------------------------
for _f in args.input:
    if not os.path.isfile("data/" + _f):
        print(f"Cluster file not found, skipping: data/{_f}")
        sys.exit(0)

result_list = demonstrations_to_airl(["data/" + p for p in args.input], standardize)
result      = result_list[0]
time_rows   = result_list[1]

if result.empty:
    print(f"[INFO] Validation cluster {args.input} contains no PODs — skipping.")
    sys.exit(0)


def _obs_feature_names(result, time_rows):
    """Return the ordered list of feature names that make up one observation."""
    var_names  = list(result.index.get_level_values('variable').unique())
    time_names = list(time_rows.columns)
    return var_names[:6] + time_names + var_names[6:]


def _build_trajectories_from_result(result, time_rows):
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


trajectories = _build_trajectories_from_result(result, time_rows)
for _extra_result, _extra_time_rows in result_list[5]:
    trajectories.extend(_build_trajectories_from_result(_extra_result, _extra_time_rows))
print(f"Loaded {len(trajectories)} trajectories from {args.input}")

# ---------------------------------------------------------------------------
# Load policy
# ---------------------------------------------------------------------------
learner = PPO.load(args.policy, device='cpu')
learner.policy.set_training_mode(False)
print(f"Loaded policy from {args.policy}")

# ---------------------------------------------------------------------------
# Register gymnasium environment with validation data
# ---------------------------------------------------------------------------
env_id = "gymnasium_env/EnerConsHouse-standalone-v0"
gym.register(
    id=env_id,
    entry_point=EnerConsHouse,
    nondeterministic=True,
    max_episode_steps=time_rows.shape[0],
    kwargs={"demonstrationsPath": "data/" + args.input[0], "standardize": standardize},
)

val_venv = make_vec_env(
    env_id,
    rng=np.random.default_rng(42),
    n_envs=1,
    post_wrappers=[lambda env, _: RolloutInfoWrapper(env)],
)

# ---------------------------------------------------------------------------
# Obs dimension check — abort with a diagnostic if validation cluster has
# fewer features than the policy was trained on
# ---------------------------------------------------------------------------
policy_obs_dim = learner.observation_space.shape[0]
env_obs_dim    = val_venv.observation_space.shape[0]

if env_obs_dim != policy_obs_dim:
    val_features = _obs_feature_names(result, time_rows)
    print(f"\n[ERROR] Observation dimension mismatch: "
          f"validation env={env_obs_dim}, policy expects={policy_obs_dim}")
    print(f"Validation cluster features ({len(val_features)}): {val_features}")

    if args.training_cluster:
        train_rl = demonstrations_to_airl(["data/" + args.training_cluster], standardize)
        train_features = _obs_feature_names(train_rl[0], train_rl[1])
        missing = [f for f in train_features if f not in val_features]
        extra   = [f for f in val_features   if f not in train_features]
        print(f"Training cluster features ({len(train_features)}): {train_features}")
        print(f"Missing in validation : {missing}")
        if extra:
            print(f"Extra in validation   : {extra}")
    else:
        print("Pass --training-cluster <file> to identify which features are missing.")

    val_venv.close()
    sys.exit(1)

# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------
combined_score, metrics = evaluate_hyperparams(
    learner, trajectories, result_list, standardize, eval_env=val_venv
)
val_venv.close()

# ---------------------------------------------------------------------------
# Print metrics summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("VALIDATION METRICS SUMMARY")
print(f"  Input files : {', '.join(args.input)}")
print(f"  Policy      : {args.policy}")
print(f"  Standardize : {standardize}")
print("=" * 60)
print(f"  Combined score           : {combined_score:.4f}")
print(f"  Wasserstein distance     : {metrics['wasserstein_distance']:.4f}")
print(f"  Consumption error (kWh)  : {metrics['consumption_error']:.2f}")
print(f"  KS D-statistic (actions) : {metrics['kg_actions_norm']:.4f}")
print(f"  Temporal corr 4h         : {metrics['temporal_correlation_4h']:.4f}")
print(f"  Temporal corr daily      : {metrics['temporal_correlation_daily']:.4f}")
print("=" * 60)
