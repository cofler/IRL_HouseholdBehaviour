import os
import warnings
from typing import Any, Callable, Optional, Union
import datetime


import gymnasium as gym
import numpy as np

from stable_baselines3_loc.stable_baselines3.common import type_aliases
from stable_baselines3_loc.stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor, is_vecenv_wrapped


def evaluate_policy(
    model: "type_aliases.PolicyPredictor",
    env: Union[gym.Env, VecEnv],
    n_eval_episodes: int = 10,
    deterministic: bool = True,
    render: bool = False,
    callback: Optional[Callable[[dict[str, Any], dict[str, Any]], None]] = None,
    reward_threshold: Optional[float] = None,
    return_episode_rewards: bool = False,
    warn: bool = True,
) -> Union[tuple[float, float], tuple[list[float], list[int]]]:
    """
    Runs policy for ``n_eval_episodes`` episodes and returns average reward.
    If a vector env is passed in, this divides the episodes to evaluate onto the
    different elements of the vector env. This static division of work is done to
    remove bias. See https://github.com/DLR-RM/stable-baselines3/issues/402 for more
    details and discussion.

    .. note::
        If environment has not been wrapped with ``Monitor`` wrapper, reward and
        episode lengths are counted as it appears with ``env.step`` calls. If
        the environment contains wrappers that modify rewards or episode lengths
        (e.g. reward scaling, early episode reset), these will affect the evaluation
        results as well. You can avoid this by wrapping environment with ``Monitor``
        wrapper before anything else.

    :param model: The RL agent you want to evaluate. This can be any object
        that implements a `predict` method, such as an RL algorithm (``BaseAlgorithm``)
        or policy (``BasePolicy``).
    :param env: The gym environment or ``VecEnv`` environment.
    :param n_eval_episodes: Number of episode to evaluate the agent
    :param deterministic: Whether to use deterministic or stochastic actions
    :param render: Whether to render the environment or not
    :param callback: callback function to do additional checks,
        called after each step. Gets locals() and globals() passed as parameters.
    :param reward_threshold: Minimum expected reward per episode,
        this will raise an error if the performance is not met
    :param return_episode_rewards: If True, a list of rewards and episode lengths
        per episode will be returned instead of the mean.
    :param warn: If True (default), warns user about lack of a Monitor wrapper in the
        evaluation environment.
    :return: Mean reward per episode, std of reward per episode.
        Returns ([float], [int]) when ``return_episode_rewards`` is True, first
        list containing per-episode rewards and second containing per-episode lengths
        (in number of steps).
    """
    is_monitor_wrapped = False
    # Avoid circular import
    from stable_baselines3_loc.stable_baselines3.common.monitor import Monitor
    if not isinstance(env, VecEnv):
        env = DummyVecEnv([lambda: env])  # type: ignore[list-item, return-value]
    is_monitor_wrapped = is_vecenv_wrapped(env, VecMonitor) or env.env_is_wrapped(Monitor)[0]
    if not is_monitor_wrapped and warn:
        warnings.warn(
            "Evaluation environment is not wrapped with a ``Monitor`` wrapper. "
            "This may result in reporting modified episode lengths and rewards, if other wrappers happen to modify these. "
            "Consider wrapping environment first with ``Monitor`` wrapper.",
            UserWarning,
        )
    n_envs = env.num_envs
    episode_rewards = []
    episode_lengths = []
    episode_counts = np.zeros(n_envs, dtype="int")
    # Divides episodes among different sub environments in the vector as evenly as possible
    episode_count_targets = np.array([(n_eval_episodes + i) // n_envs for i in range(n_envs)], dtype="int")
    current_rewards = np.zeros(n_envs)
    current_lengths = np.zeros(n_envs, dtype="int")
    observations = env.reset().flatten()
    states_list = []
    actions_list = []
    states = None
    episode_starts = np.ones((env.num_envs,), dtype=bool)
    while (episode_counts < episode_count_targets).any():
        actions, states = model.predict(
            observations,  # type: ignore[arg-type]
            state=states,
            episode_start=episode_starts,
            deterministic=deterministic,
        )
        new_observations, rewards, dones, infos = env.step(actions)
        current_rewards += rewards
        current_lengths += 1
        for i in range(n_envs):
            if episode_counts[i] < episode_count_targets[i]:
                # unpack values so that the callback can access the local variables
                reward = rewards[i]
                done = dones[i]
                info = infos[i]
                episode_starts[i] = done
                if callback is not None:
                    callback(locals(), globals())
                if dones[i]:
                    if is_monitor_wrapped:
                        # Atari wrapper can send a "done" signal when
                        # the agent loses a life, but it does not correspond
                        # to the true end of episode
                        if "episode" in info.keys():
                            # Do not trust "done" with episode endings.
                            # Monitor wrapper includes "episode" key in info if environment
                            # has been wrapped with it. Use those rewards instead.
                            episode_rewards.append(info["episode"]["r"])
                            episode_lengths.append(info["episode"]["l"])
                            # Only increment at the real end of an episode
                            episode_counts[i] += 1
                    else:
                        episode_rewards.append(current_rewards[i])
                        episode_lengths.append(current_lengths[i])
                        episode_counts[i] += 1
                    current_rewards[i] = 0
                    current_lengths[i] = 0
        states_list.append(states)
        actions_list.append(actions)
        observations = new_observations
        if render:
            env.render()
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    # mean_states = np.mean(states_list)
    # mean_actions = np.mean(actions_list)
    # std_states = np.std(states_list)
    # std_actions = np.std(actions_list)
    if reward_threshold is not None:
        assert mean_reward > reward_threshold, "Mean reward below threshold: " f"{mean_reward:.2f} < {reward_threshold:.2f}"
    if return_episode_rewards:
        return episode_rewards, episode_lengths
    return mean_reward, std_reward, states_list, actions_list

def evaluate_policy_with_energy_variables(
    model, env, n_eval_episodes=10, deterministic=True
):
    """
    Evaluate policy and track energy consumption environment variables over time
    """
    from stable_baselines3_loc.stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

    # Get the actual environment from the wrapper
    if isinstance(env, VecEnv):
        actual_env = env.envs[0]  # Get first environment from vector
    else:
        actual_env = env

    # If it's still wrapped, unwrap further
    while hasattr(actual_env, 'env') and not hasattr(actual_env, 'timestep'):
        actual_env = actual_env.env

    episode_data = []

    for episode in range(n_eval_episodes):
        # Reset environment
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        obs = obs.flatten()

        # Initialize episode tracking
        episode_vars = {
            'timestep': [],
            'consumption_current': [],
            'consumption_mean_past5': [],
            'actions': [],
            'rewards': [],
            'past_consumption_history': [],
            'env_vars': {},  # Dynamic: store all environment variables
        }

        # Get all environment variables: only numeric scalars and DataFrames (timeseries)
        import pandas as pd
        env_attrs = [attr for attr in dir(actual_env.unwrapped) if not attr.startswith('_') and not callable(getattr(actual_env.unwrapped, attr)) and isinstance(getattr(actual_env.unwrapped, attr), (int, float, bool, np.integer, np.floating, pd.DataFrame))]
        for attr in env_attrs:
            episode_vars['env_vars'][attr] = []

        episode_reward = 0
        done = False

        while not done:
            agent_location = actual_env.get_attr(attr_name="all")
            # Record current state variables from the actual environment
            episode_vars['timestep'].append(actual_env.unwrapped.timestep)
            episode_vars['consumption_current'].append(agent_location[0])
            episode_vars['consumption_mean_past5'].append(agent_location[1])

            # Record all environment variables
            for attr in env_attrs:
                val = getattr(actual_env.unwrapped, attr)
                if hasattr(val, '__getitem__') and hasattr(val, 'shape'):
                    if actual_env.unwrapped.timestep < val.shape[1]:
                        episode_vars['env_vars'][attr].append(float(val.iloc[0, actual_env.unwrapped.timestep]))
                    else:
                        episode_vars['env_vars'][attr].append(0.0)
                else:
                    episode_vars['env_vars'][attr].append(float(val))

            # Get action from model
            action, _ = model.predict(obs, deterministic=deterministic)
            episode_vars['actions'].append(float(action[0]))

            # Take step
            obs, reward, done, info = env.step(action)
            episode_reward += reward
            episode_vars['rewards'].append(reward)

            if isinstance(obs, tuple):
                obs = obs[0]
            obs = obs.flatten()

        episode_data.append({
            'episode': episode,
            'total_reward': episode_reward,
            'variables': episode_vars
        })

    return episode_data

def plot_consumption_statistics(episode_data, name, standardize=None, result_list=None):
    """
    Plot the average consumption +- 1 std across all episodes
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if not episode_data:
        print("No episode data provided")
        return

    # Find the maximum episode length to handle variable length episodes
    max_length = max(len(ep['variables']['consumption_current']) for ep in episode_data)

    # Initialize arrays to store all consumption data
    all_consumptions = []
    all_actions = []

    for ep in episode_data:
        consumption = ep['variables']['consumption_current']
        actions = ep['variables']['actions']

        # Pad shorter episodes with NaN to handle variable lengths
        padded_consumption = consumption + [np.nan] * (max_length - len(consumption))
        padded_actions = actions + [np.nan] * (max_length - len(actions))

        all_consumptions.append(padded_consumption)
        all_actions.append(padded_actions)

    # Convert to numpy arrays
    consumptions_array = np.array(all_consumptions)  # Shape: (n_episodes, max_timesteps)
    actions_array = np.array(all_actions)

    # Calculate statistics across episodes (axis=0), ignoring NaN values
    mean_consumption = np.nanmean(consumptions_array, axis=0)
    std_consumption = np.nanstd(consumptions_array, axis=0)
    mean_actions = np.nanmean(actions_array, axis=0)
    std_actions = np.nanstd(actions_array, axis=0)

    # Denormalize or destandardize
    if standardize is not None:
        if standardize:
            val_mean = result_list[3]['val']['mean']
            val_std = result_list[3]['val']['std']
            mean_consumption = mean_consumption * val_std + val_mean
            std_consumption = std_consumption * val_std
            mean_actions = mean_actions * val_std + val_mean
            std_actions = std_actions * val_std
        else:
            val_min = result_list[3]['val']['min']
            val_max = result_list[3]['val']['max']
            val_range = val_max - val_min
            mean_consumption = mean_consumption*val_range + val_min
            std_consumption = std_consumption*val_range
            mean_actions = mean_actions*val_range + val_min
            std_actions = std_actions*val_range

    # Create timestep array
    timesteps = np.arange(max_length)

    # Create the plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(f'Consumption Statistics Across {len(episode_data)} Episodes', fontsize=14)

    # Plot consumption with error bands
    ax1.plot(timesteps, mean_consumption, 'b-', label='Mean Consumption', linewidth=2)
    ax1.fill_between(timesteps,
                        mean_consumption - std_consumption,
                        mean_consumption + std_consumption,
                        alpha=0.3, color='blue', label='± 1 Standard Deviation')

    ax1.set_title('Electricity Consumption Over Time')
    ax1.set_ylabel('Consumption (normalized)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot actions with error bands
    ax2.plot(timesteps, mean_actions, 'r-', label='Mean Actions', linewidth=2)
    ax2.fill_between(timesteps,
                        mean_actions - std_actions,
                        mean_actions + std_actions,
                        alpha=0.3, color='red', label='± 1 Standard Deviation')

    ax2.set_title('Agent Actions Over Time')
    ax2.set_xlabel('Timestep')
    ax2.set_ylabel('Action Value')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"plots/consumption_statistics_{name}_{str(datetime.datetime.now()).replace(':', '_')}.png")

    # Print some statistics
    print("\nConsumption Statistics:")
    print(f"Overall mean consumption: {np.nanmean(mean_consumption):.4f}")
    print(f"Overall std consumption: {np.nanmean(std_consumption):.4f}")
    print(f"Final mean consumption: {mean_consumption[-1]:.4f}")
    print(f"Max mean consumption: {np.nanmax(mean_consumption):.4f}")
    print(f"Min mean consumption: {np.nanmin(mean_consumption):.4f}")

    print("\nAction Statistics:")
    print(f"Overall mean action: {np.nanmean(mean_actions):.4f}")
    print(f"Overall std action: {np.nanmean(std_actions):.4f}")

    # Log all environment variables to a file for analysis
    os.makedirs("logs", exist_ok=True)
    with open(f"logs/env_vars_{name}_{str(datetime.datetime.now()).replace(':', '_')}.txt", 'w') as f:
        for ep in episode_data:
            f.write(f"Episode {ep['episode']}\n")
            for var, values in ep['variables']['env_vars'].items():
                f.write(f"{var}: {values}\n")
            f.write("\n")



