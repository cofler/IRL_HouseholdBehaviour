import numpy as np
from scipy.stats import wasserstein_distance as scipy_wasserstein
from scipy.stats import ks_2samp
import math

def temporal_correlation(generated_trajectories, expert_trajectories, ep_length):
    """
    Calculate correlation between the average temporal patterns of generated and expert trajectories
    at both 4-hour and daily resolutions.
    
    Args:
        generated_trajectories: List of numpy arrays, each representing a trajectory
        expert_trajectories: List of numpy arrays, each representing an expert trajectory
        ep_length: Length of each episode
    
    Returns:
        tuple: (correlation_4h, correlation_daily)
            - correlation_4h: Correlation coefficient at 4-hour resolution
            - correlation_daily: Correlation coefficient at daily resolution
    """
    # Ensure all trajectories have the same length for averaging
    remainder = len(generated_trajectories) % ep_length
    
    if remainder > 0:
        generated_trajectories = generated_trajectories[:-remainder].reshape(-1, ep_length)
    else:
        generated_trajectories = generated_trajectories.reshape(-1, ep_length)
        
    expert_trajectories = expert_trajectories.reshape(-1, ep_length)
    
    # 4-hour resolution correlation
    gen_avg_pattern_4h = np.mean(generated_trajectories, axis=0)
    exp_avg_pattern_4h = np.mean(expert_trajectories, axis=0)
    correlation_4h = np.corrcoef(gen_avg_pattern_4h, exp_avg_pattern_4h)[0, 1]
    
    # Daily resolution correlation
    # Assuming 4-hour resolution means 6 timesteps per day (24/4 = 6)
    timesteps_per_day = 6
    
    # Reshape to group by days and sum/average within each day
    num_days = ep_length // timesteps_per_day
    
    gen_daily = generated_trajectories.reshape(-1, num_days, timesteps_per_day).sum(axis=2)
    exp_daily = expert_trajectories.reshape(-1, num_days, timesteps_per_day).sum(axis=2)
    
    gen_avg_pattern_daily = np.mean(gen_daily, axis=0)
    exp_avg_pattern_daily = np.mean(exp_daily, axis=0)
    correlation_daily = np.corrcoef(gen_avg_pattern_daily, exp_avg_pattern_daily)[0, 1]
    
    return correlation_4h, correlation_daily



def _collect_eval_episodes(generator, eval_env, n_episodes):
    """Run n_episodes deterministically; return (consumption_list, actions_list).

    Each inner list corresponds to one episode and has length ep_length.
    This produces clean, properly-reset episodes with no cross-environment
    boundary corruption, unlike reading from the rollout buffer directly.
    """
    all_consumption, all_actions = [], []
    for _ in range(n_episodes):
        obs = eval_env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        obs = np.array(obs).flatten()
        ep_cons, ep_acts = [], []
        done = False
        while not done:
            ep_cons.append(float(obs[0]))
            action, _ = generator.predict(obs, deterministic=False)
            obs, _, done, *_ = eval_env.step(action)
            if isinstance(obs, tuple):
                obs = obs[0]
            obs = np.array(obs).flatten()
            ep_acts.append(float(action.flat[0]))
        all_consumption.append(ep_cons)
        all_actions.append(ep_acts)
    return all_consumption, all_actions


def evaluate_hyperparams(generator, expert_trajectories, result_list, standardize,
                        eval_env=None, n_eval_episodes=50,
                        expected_max_w_dist=2.5,
                        expected_max_consumption_error=1000,
                        expected_max_kg=300):
    """
    Evaluate a set of hyperparameters for an AIRL model using multiple metrics.
    generator = learner
    expert_trajectories =  trajectories
    Args:
        generator: The trained generator model
        expert_trajectories: List of expert trajectories to compare against
        result_list: [result, time_rows, time_rows_stats, result_stats]
        standardize: Boolean indicating if data was standardized (True) or normalized (False)
        eval_env: Optional VecEnv (n_envs=1) for a dedicated eval rollout. When provided,
                  n_eval_episodes clean episodes are collected and used for all metrics,
                  replacing the unreliable rollout-buffer read. When None, falls back to
                  the old rollout-buffer logic (backward compatible but temporal correlation
                  is unreliable with n_envs > 1).
        n_eval_episodes: Number of episodes to collect when eval_env is provided (default 20).
        expected_max_w_dist: Expected maximum Wasserstein distance for normalization
        expected_max_consumption_error: Expected maximum per-episode energy consumption error
            (kWh). Default 1000 is calibrated for a ~30-day episode at 4-hour resolution.
            Scale proportionally for shorter windows: use ``1000 * n_days / 30``
            (e.g. ~467 for a 14-day window). Passed automatically by validate_period_retrain.py.
        expected_max_kg: Expected maximum KG test statistic

    Returns:
        tuple: (combined_score, individual_metrics_dict)
    """
    episode_length = expert_trajectories[0].obs.shape[0]

    # Collect expert consumption and actions
    expert_consumption = np.array([x for traj in expert_trajectories for x in traj.obs[:, 0]])
    expert_actions = np.array([x for traj in expert_trajectories for x in traj.acts.flatten()])

    if eval_env is not None:
        # --- Correct path: dedicated rollout with clean episode boundaries ---
        # Episodes are ep_length steps each, concatenated in order, so the flat array
        # reshapes correctly to (-1, ep_length) inside temporal_correlation.
        raw_cons, raw_acts = _collect_eval_episodes(generator, eval_env, n_eval_episodes)
        generated_consumption = np.array([x for ep in raw_cons for x in ep])
        gen_actions = np.array([x for ep in raw_acts for x in ep])
    else:
        # --- Legacy fallback: rollout buffer (temporal correlation unreliable with n_envs>1) ---
        # observations shape: (buffer_size, n_envs, obs_dim) → extract obs[:,0] across all envs
        generated_consumption = generator.rollout_buffer.observations[:, :, 0].flatten()
        gen_actions = generator.rollout_buffer.actions.flatten()

    # Denormalize/Destandardize consumption data
    if standardize is not None:
        if standardize:
            # Destandardize using 'val' variable stats from result_stats
            val_mean = result_list[3]['val']['mean']
            val_std = result_list[3]['val']['std']
            generated_consumption = generated_consumption * val_std + val_mean
            expert_consumption = expert_consumption * val_std + val_mean
            gen_actions = gen_actions * val_std  # actions are deltas: no mean offset
            expert_actions = expert_actions * val_std
        else:
            # Denormalize using 'val' variable bounds from original_bounds
            val_min = result_list[3]['val']['min']
            val_max = result_list[3]['val']['max']
            val_range = val_max - val_min
            generated_consumption = generated_consumption * val_range + val_min
            expert_consumption = expert_consumption * val_range + val_min
            gen_actions = gen_actions * val_range  # actions are deltas: no min offset
            expert_actions = expert_actions * val_range
    
    # --- Action diagnostics (pre- and post-denorm) ---
    _action_scale = float(getattr(getattr(generator, 'policy', None), 'action_scale', float('nan')))
    print(f"[action diag] action_scale={_action_scale:.4f}")
    print(f"[action diag] gen_actions  (scaled): n={len(gen_actions)}  "
          f"min={gen_actions.min():.4f}  max={gen_actions.max():.4f}  "
          f"mean={gen_actions.mean():.4f}  std={gen_actions.std():.4f}  "
          f"nan={np.isnan(gen_actions).sum()}")
    print(f"[action diag] expert_actions (scaled): n={len(expert_actions)}  "
          f"min={expert_actions.min():.4f}  max={expert_actions.max():.4f}  "
          f"mean={expert_actions.mean():.4f}  std={expert_actions.std():.4f}  "
          f"nan={np.isnan(expert_actions).sum()}")

    # Calculate KG test for actions
    ks_result = ks_2samp(expert_actions, gen_actions)
    kg = ks_result.pvalue
    kg_ks_statistic = ks_result.statistic  # D in [0,1], used for combined_score
    print(f"KG p-value: {kg}, KS statistic: {kg_ks_statistic:.4f}")
    
    # Calculate metrics on original scale
    w_dist = scipy_wasserstein(generated_consumption, expert_consumption)
    consumption_error = 4 * abs(
        np.sum(generated_consumption) / (len(generated_consumption) / episode_length) - 
        np.sum(expert_consumption) / (len(expert_consumption) / episode_length)
    )
    correlation_4h, correlation_daily = temporal_correlation(generated_consumption, expert_consumption, episode_length)

    # Normalize metrics for combined score
    w_dist_norm = w_dist / expected_max_w_dist
    kg_actions_norm = kg_ks_statistic  # KS D-statistic in [0,1]; replaces saturated log10(pvalue) approach
    consumption_norm = consumption_error / expected_max_consumption_error
    temporal_corr_4h_norm = 1 - max(correlation_4h, 0)  # Convert correlation to error
    temporal_corr_daily_norm = 1 - max(correlation_daily, 0)  # Convert correlation to error

    # Weighted combination
    combined_score = (0.3 * w_dist_norm + 
                    0.2 * consumption_norm + 
                    0.15 * kg_actions_norm + 
                    0.2 * temporal_corr_4h_norm +
                    0.15 * temporal_corr_daily_norm)

    # Return metrics (all on original scale)
    metrics_dict = {
        'wasserstein_distance': w_dist,
        'kg_pvalue': kg,
        'OoM_KG': math.log10(max(kg, 1e-300)),
        'kg_actions_norm': kg_actions_norm,
        'consumption_error': consumption_error,
        'temporal_correlation_4h': correlation_4h,
        'temporal_correlation_daily': correlation_daily,
        'combined_score': combined_score,
        # Action diagnostics
        'diag/kg_ks_statistic': kg_ks_statistic,
        'diag/action_scale': _action_scale,
        'diag/gen_actions_mean': float(gen_actions.mean()),
        'diag/gen_actions_std': float(gen_actions.std()),
        'diag/gen_actions_min': float(gen_actions.min()),
        'diag/gen_actions_max': float(gen_actions.max()),
        'diag/expert_actions_mean': float(expert_actions.mean()),
        'diag/expert_actions_std': float(expert_actions.std()),
        'diag/expert_actions_min': float(expert_actions.min()),
        'diag/expert_actions_max': float(expert_actions.max()),
    }
        
    return combined_score, metrics_dict


# # Evaluate hyperparameters
# score, _ = evaluate_hyperparams(model, params, expert_trajectories)

