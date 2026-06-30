# -*- coding: utf-8 -*-
"""
Created on Thu Jan 23 17:33:25 2025

@author: utente
"""

import datetime
import pandas as pd
from stable_baselines3_loc.stable_baselines3 import PPO
from scipy.stats import ks_2samp
import random
import numpy as np
import matplotlib.pyplot as plt

def extract_ppo_samples(model: PPO, n_samples: int = 100) -> pd.DataFrame:
    """
    Extract samples from a trained PPO model and store in a DataFrame.
    
    Args:
        model (PPO): Trained PPO model
        n_samples (int): Number of samples to extract
    
    Returns:
        pd.DataFrame: DataFrame containing extracted samples
    """
    
    # Prepare to store samples
    samples_data = {
        'observations': [],
        'actions': [],
        'rewards': [],
        'log_probs': []
    }

    mean_data = {
        'observations': [],
        'actions': [],
        'observations_std': [],
        'actions_std': []
    }

    buffer = model.rollout_buffer
    indices = range(1,n_samples)

    for idx in indices:
        samples_data['observations'].append(buffer.observations[idx].flatten())
        samples_data['actions'].append(buffer.actions[idx].flatten())
        samples_data['rewards'].append(buffer.rewards[idx])
        samples_data['log_probs'].append(buffer.log_probs[idx])
    
    return pd.DataFrame(samples_data)


def plot_ppo_samples(df, trajectories, name):
    
    sampled_arrays = random.sample(trajectories, 15)

    expert_consumption = []
    for arr in sampled_arrays:
        expert_consumption.extend(arr.obs.T[0])
    expert_consumption = np.array(expert_consumption).flatten()

    expert_actions = []
    for arr in sampled_arrays:
        expert_actions.extend(arr.acts)
    expert_actions = np.array(expert_actions).flatten()

    fig, axs = plt.subplots(2, 3, figsize=(15, 10))

    axs[0, 0].plot(df['observations'].apply(lambda x: x[0]))
    axs[0, 0].set_title('Generator consumption')

    axs[0, 1].plot(df['observations'].apply(lambda x: x[1]))
    axs[0, 1].set_title('Generator consumption with roll average')

    axs[0, 2].plot(expert_consumption[0:180])
    axs[0, 2].set_title('Expert consumption')

    df["actions"] = df["actions"].astype(float)

    # Actions expert
    axs[1, 0].hist(expert_actions, bins=20, density = True)
    axs[1, 0].set_title('Expert actions')

    # Actions generator
    gen_actions = df['actions'].values
    axs[1, 1].hist(gen_actions, bins=20, density = True)
    axs[1, 1].set_title(f'Generator actions - KG {ks_2samp(expert_actions, gen_actions).pvalue}')

    print(f"KG {ks_2samp(expert_actions, gen_actions).pvalue}")
    print("Data type:", df['actions'].dtype)
    print("Unique values:", df['actions'].nunique())
    print("Sample of values:", df['actions'].head())
    print("Value range:", df['actions'].min(), "to", df['actions'].max())

    plt.tight_layout()
    plt.show()
    plt.savefig(f"plots/generator_samples_{name}_{str(datetime.datetime.now()).replace(':', '_')}.png")





    return ks_2samp(expert_actions, gen_actions).pvalue
