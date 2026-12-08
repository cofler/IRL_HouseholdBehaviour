import numpy as np
from scipy.stats import wasserstein_distance as scipy_wasserstein
from scipy.stats import ks_2samp
import math

from resolution import (REFERENCE_STEPS_PER_DAY, block_means, infer_steps_per_day,
                        spread_ratio, steps_per_reference_block)

# Wasserstein ceiling at the 4-hour reference resolution. The effective ceiling is
# this times the spread of `val` relative to its 4-hour reference-block spread, so
# it tracks the resolution instead of silently penalising finer data (W1 is
# homogeneous of degree 1 in the scale of its inputs).
REFERENCE_MAX_W_DIST = 2.5


def _infer_steps_per_day(result_list, default=REFERENCE_STEPS_PER_DAY):
    """Infer the number of sampling steps per day from the result's DatetimeIndex."""
    try:
        return infer_steps_per_day(result_list[0].columns, default=default)
    except Exception:
        return default


def temporal_correlation(generated_trajectories, expert_trajectories, ep_length,
                         steps_per_day=REFERENCE_STEPS_PER_DAY):
    """
    Calculate correlation between the average temporal patterns of generated and
    expert trajectories at the 4-hour reference, native (per-step) and daily
    resolutions.

    The reference-block correlation is the one that enters combined_score. Averaging
    both profiles into 4-hour blocks first makes the metric independent of the
    sampling resolution: at 4 hours the block is one step and nothing changes, while
    at hourly resolution it removes the intra-block structure that a 4-hour run could
    not have been asked to reproduce. Correlating the raw hourly profile instead
    would compare a 720-point curve against a 180-point one and score the same policy
    lower purely for having finer data.

    Args:
        generated_trajectories: 1-D array of concatenated per-step consumption values
        expert_trajectories: 1-D array of concatenated per-step consumption values
        ep_length: Length of each episode (number of timesteps)
        steps_per_day: Number of timesteps per day (6 at 4-hour resolution, 24 hourly).

    Returns:
        tuple: (correlation_reference, correlation_daily, correlation_native)
            - correlation_reference: Correlation of the 4-hour-block profiles; equals
              correlation_native at 4-hour resolution.
            - correlation_daily: Correlation coefficient at daily resolution
            - correlation_native: Correlation at the data's own per-step resolution,
              reported as a diagnostic only.
    """
    generated_trajectories = np.asarray(generated_trajectories)
    expert_trajectories = np.asarray(expert_trajectories)

    # Ensure all trajectories have the same length for averaging
    remainder = len(generated_trajectories) % ep_length
    if remainder > 0:
        generated_trajectories = generated_trajectories[:-remainder]
    generated_trajectories = generated_trajectories.reshape(-1, ep_length)

    remainder = len(expert_trajectories) % ep_length
    if remainder > 0:
        expert_trajectories = expert_trajectories[:-remainder]
    expert_trajectories = expert_trajectories.reshape(-1, ep_length)

    # Native resolution correlation (diagnostic only)
    gen_avg_pattern = np.mean(generated_trajectories, axis=0)
    exp_avg_pattern = np.mean(expert_trajectories, axis=0)
    correlation_native = np.corrcoef(gen_avg_pattern, exp_avg_pattern)[0, 1]

    # Reference-block (4-hour) correlation: the resolution-invariant one that the
    # combined score uses. block == 1 at 4-hour resolution, so this is then exactly
    # correlation_native and historical scores are reproduced unchanged.
    block = steps_per_reference_block(steps_per_day)
    if block <= 1:
        correlation_reference = correlation_native
    else:
        correlation_reference = np.corrcoef(block_means(gen_avg_pattern, block),
                                            block_means(exp_avg_pattern, block))[0, 1]

    # Daily resolution correlation: sum within each day. Truncate to whole days so
    # a partial trailing day cannot break the reshape.
    usable = (ep_length // steps_per_day) * steps_per_day
    if usable < steps_per_day:
        return correlation_reference, float('nan'), correlation_native

    num_days = usable // steps_per_day
    gen_daily = generated_trajectories[:, :usable].reshape(-1, num_days, steps_per_day).sum(axis=2)
    exp_daily = expert_trajectories[:, :usable].reshape(-1, num_days, steps_per_day).sum(axis=2)

    gen_avg_pattern_daily = np.mean(gen_daily, axis=0)
    exp_avg_pattern_daily = np.mean(exp_daily, axis=0)
    correlation_daily = np.corrcoef(gen_avg_pattern_daily, exp_avg_pattern_daily)[0, 1]

    return correlation_reference, correlation_daily, correlation_native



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
                        expected_max_w_dist=None,
                        expected_max_consumption_error=1000):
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
        expected_max_w_dist: Expected maximum Wasserstein distance for normalization.
            None (default) derives it from the data: REFERENCE_MAX_W_DIST scaled by the
            spread of `val` relative to its 4-hour reference-block spread. That is
            exactly REFERENCE_MAX_W_DIST at 4-hour resolution and grows with finer
            data, so the term measures distribution mismatch rather than resolution.
            Pass a number to pin it (e.g. to reproduce a historical run).
        expected_max_consumption_error: Expected maximum per-episode energy consumption error
            (kWh). Default 1000 is calibrated for a ~30-day episode. This term is already
            resolution-independent - consumption_error is energy per episode, and an
            episode spans the same calendar days at any resolution - so only the episode
            length matters: use ``1000 * n_days / 30`` for a shorter window (e.g. ~467 for
            a 14-day one). Passed automatically by validate_period_retrain.py.

    Returns:
        tuple: (combined_score, individual_metrics_dict)

        combined_score uses the resolution-invariant 4-hour-block profile correlation.
        metrics_dict also carries 'combined_score_1h', the same weighted sum scored
        against the data's native per-step profile: on hourly data that is the stricter
        of the two, and on 4-hour data the two are identical by construction.
    """
    episode_length = expert_trajectories[0].obs.shape[0]
    steps_per_day = _infer_steps_per_day(result_list)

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
    # 'val' is the mean power (kWh/h) over one step, so multiply the per-step mean
    # consumption by the step duration to obtain true energy (kWh) per episode.
    hours_per_step = 24.0 / steps_per_day
    consumption_error = hours_per_step * abs(
        np.sum(generated_consumption) / (len(generated_consumption) / episode_length) - 
        np.sum(expert_consumption) / (len(expert_consumption) / episode_length)
    )
    correlation_4h, correlation_daily, correlation_native = temporal_correlation(
        generated_consumption, expert_consumption, episode_length, steps_per_day=steps_per_day)

    # Resolution scaling of the Wasserstein ceiling. W1 is homogeneous of degree 1 in
    # the scale of its inputs, so a finer resolution - whose per-step `val` is more
    # dispersed than the same data averaged into 4-hour blocks - produces a larger raw
    # W1 for an equally good fit. The ratio is measured on the expert side only (the
    # policy must not be able to move its own yardstick) and is 1.0 at 4-hour
    # resolution, leaving historical runs unchanged.
    _expert_by_episode = expert_consumption[:(len(expert_consumption) // episode_length)
                                            * episode_length].reshape(-1, episode_length)
    val_spread_ratio = spread_ratio(_expert_by_episode, steps_per_day)
    if expected_max_w_dist is None:
        expected_max_w_dist = REFERENCE_MAX_W_DIST * val_spread_ratio
    print(f"[resolution] steps_per_day={steps_per_day}, val spread vs 4h blocks="
          f"{val_spread_ratio:.3f}, expected_max_w_dist={expected_max_w_dist:.4f}")

    # Normalize metrics for combined score
    w_dist_norm = w_dist / expected_max_w_dist
    kg_actions_norm = kg_ks_statistic  # KS D-statistic in [0,1]; replaces saturated log10(pvalue) approach
    consumption_norm = consumption_error / expected_max_consumption_error
    temporal_corr_4h_norm = 1 - max(correlation_4h, 0)  # Convert correlation to error
    temporal_corr_native_norm = 1 - max(correlation_native, 0)
    temporal_corr_daily_norm = 1 - max(correlation_daily, 0)  # Convert correlation to error

    # Weighted combination. The two scores differ only in which profile correlation
    # fills the 0.2 slot:
    #   combined_score     4-hour reference blocks - comparable across resolutions, and
    #                      the metric the sweep optimises.
    #   combined_score_1h  the data's own per-step profile - at hourly resolution this
    #                      asks the policy to reproduce the intra-block shape too, which
    #                      a 4-hour run was never scored on.
    # On 4-hour data the two correlations are the same number, so the two scores are
    # identical; the split only becomes meaningful on finer data.
    _shared = (0.3 * w_dist_norm +
               0.2 * consumption_norm +
               0.15 * kg_actions_norm +
               0.15 * temporal_corr_daily_norm)
    combined_score = _shared + 0.2 * temporal_corr_4h_norm
    combined_score_1h = _shared + 0.2 * temporal_corr_native_norm

    # Return metrics (all on original scale)
    metrics_dict = {
        'wasserstein_distance': w_dist,
        'kg_pvalue': kg,
        'OoM_KG': math.log10(max(kg, 1e-300)),
        'kg_actions_norm': kg_actions_norm,
        'consumption_error': consumption_error,
        # Correlation of the 4-hour-block profiles: the same quantity the key has always
        # held, now computed that way at any resolution (identical at 4 hours).
        'temporal_correlation_4h': correlation_4h,
        'temporal_correlation_native': correlation_native,
        'temporal_correlation_daily': correlation_daily,
        'combined_score': combined_score,
        # Same formula scored against the native per-step profile instead of the
        # 4-hour blocks; equal to combined_score on 4-hour data.
        'combined_score_1h': combined_score_1h,
        # Resolution bookkeeping, so a run's score can be re-derived from its log
        'diag/steps_per_day': steps_per_day,
        'diag/val_spread_ratio': val_spread_ratio,
        'diag/expected_max_w_dist': expected_max_w_dist,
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

