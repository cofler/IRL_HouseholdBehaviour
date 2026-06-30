# -*- coding: utf-8 -*-
"""
Created on Fri Dec 20 14:57:25 2024

@author: utente
"""
from typing import Optional
import numpy as np
import gymnasium as gym
import pandas as pd
import cyclic_encoding
from typing import Any, Union
from collections.abc import Iterable
from demonstrations_to_airl import demonstrations_to_airl

VecEnvIndices = Union[None, int, Iterable[int]]


class EnerConsHouse(gym.Env):

    time_rows = None
    demonstrations = None
    path = None
    _demo_cache: dict = {}  # (path, standardize, has_pun, val_start_day, val_end_day) -> (result, time_rows)

    def __init__(self, demonstrationsPath: str = "demonstrations_7.csv",
                 standardize: bool = False, pun_data=None,
                 val_start_day: int = None, val_end_day: int = None,
                 excluded_context_vars=None, excluded_dynamic_vars=None):

        self.standardize = standardize
        self._excl = frozenset(excluded_context_vars or ())
        self._excl_dyn = frozenset(excluded_dynamic_vars or ())

        _cache_key = (demonstrationsPath, standardize, pun_data is not None, val_start_day, val_end_day)
        if _cache_key not in EnerConsHouse._demo_cache:
            result_list = demonstrations_to_airl(demonstrationsPath, standardize, pun_data=pun_data)
            result = result_list[0]
            _time_rows = result_list[1]

            # Filter columns to the requested day-of-month window (result.columns is a DatetimeIndex)
            if val_start_day is not None and val_end_day is not None:
                col_mask = (result.columns.day >= val_start_day) & (result.columns.day <= val_end_day)
                result = result.loc[:, col_mask]
                _time_rows = _time_rows[col_mask].reset_index(drop=True)

            # Sample up to 100 pods to find modal variable count, then drop anomalous pods
            _all_pods = result.index.get_level_values('pod').unique()
            _sample = _all_pods[:min(100, len(_all_pods))]
            _modal = int(result.loc[_sample].groupby(level='pod').size().mode().iloc[0])
            _all_counts = result.groupby(level='pod').size()
            _valid = _all_counts[_all_counts == _modal].index
            if len(_valid) < len(_all_pods):
                print(f"[EnerConsHouse] Dropping {len(_all_pods)-len(_valid)}/{len(_all_pods)} pods with n_vars != {_modal}")
                result = result.loc[_valid]

            EnerConsHouse._demo_cache[_cache_key] = (result, _time_rows)

        result, _time_rows = EnerConsHouse._demo_cache[_cache_key]
        EnerConsHouse.time_rows = _time_rows
        EnerConsHouse.path = demonstrationsPath
        EnerConsHouse.demonstrations = result

        _pods = result.index.get_level_values('pod').unique()
        demo = result.loc[[_pods[self.np_random.integers(0, len(_pods))]]]

        self._pods_seen: set = set()

        self.num_envs = 1 # for using stable_baselines3 wrappers

        # Extract data with proper processing (skip excluded dynamic vars)
        self.UTCI   = None if 'UTCI'   in self._excl_dyn else demo.xs('UTCI',   level='variable').T.reset_index(drop=True).T.reset_index(drop=True).fillna(0)
        self.UTCI24 = None if 'UTCI24' in self._excl_dyn else demo.xs('UTCI24', level='variable').T.reset_index(drop=True).T.reset_index(drop=True).fillna(0)

        # Get all context variables (excluding UTCI, val, and their 24h/lag versions)
        context_vars = [var for var in demo.index.get_level_values('variable').unique()
                        if not var.startswith(('UTCI', 'val')) and var not in self._excl]

        # Extract and store each context variable
        for var in context_vars:
            setattr(self, var, demo.xs(var, level='variable').T.reset_index(drop=True).T.reset_index(drop=True).fillna(0))

        self.context_vars = context_vars
        self.timestep = 0
        self._past_agent_cons = np.array(0)

        # Compute dynamic observation layout: val + 4 lags + optional UTCI + optional UTCI24 + 5 time features
        self._n_dynamic = 12 - ('UTCI' in self._excl_dyn) - ('UTCI24' in self._excl_dyn)
        _next = 5  # slot after val + 4 lags
        if 'UTCI' not in self._excl_dyn:
            self._utci_idx = _next
            _next += 1
        else:
            self._utci_idx = None
        if 'UTCI24' not in self._excl_dyn:
            self._utci24_idx = _next
            _next += 1
        else:
            self._utci24_idx = None
        self._time_rows_start = _next  # always 5 time features after UTCI slots

        # Set observation space bounds based on standardization
        if standardize:
            # For standardized data, allow wider range (typically ~3 standard deviations)
            self.size = [[-3] * (self._n_dynamic + len(context_vars)), [3] * (self._n_dynamic + len(context_vars))]
            # Action bounds for standardized consumption
            self.action_low = -3.6
            self.action_high = 3.6
            self.consumption_low = -3.0
            self.consumption_high = 3.0
        else:
            # For normalized data, keep [0,1] range
            self.size = [[0] * (self._n_dynamic + len(context_vars)), [1] * (self._n_dynamic + len(context_vars))]
            # Action bounds for normalized consumption
            self.action_low = -0.6
            self.action_high = 0.6
            self.consumption_low = 0.0
            self.consumption_high = 1.0

        # Build center vector: val, 4 lags, optional UTCI, optional UTCI24, time features, context vars
        self.center = [
            demo.xs('val', level='variable').iloc[0, 0],
            0.0, 0.0, 0.0, 0.0,  # val_lag1..4 (no history at episode start)
        ]
        if self._utci_idx is not None:
            self.center.append(self.UTCI[self.timestep])
        if self._utci24_idx is not None:
            self.center.append(self.UTCI24[self.timestep])
        self.center.extend(EnerConsHouse.time_rows.iloc[self.timestep, :].tolist())

        # Append all context variables (static: shape (1, T), so always use [0, 0])
        for var in self.context_vars:
            self.center.append(getattr(self, var).iloc[0, 0])

        self.center = [float(x) if isinstance(x, (float, int, np.floating, np.integer)) else float(x[0]) if isinstance(x, np.ndarray) else float(x.iloc[0]) for x in self.center]

        print(f"center {len(self.center)} \n{self.center}")

        self.reward = None

        self._agent_location = np.array(self.center, dtype=np.float32)
        self._precompute_arrays()

        # Observations are dictionaries with the agent's and the target's location.
        # Each location is encoded as an element of {0, ..., `size`-1}^2
        self.observation_space = gym.spaces.Box(low=np.array(self.size[0]), high=np.array(self.size[1]), dtype=np.float32)

        # Actions: electricity consumption in kWh
        self.action_space = gym.spaces.Box(low=self.action_low, high=self.action_high, dtype=np.float32)

    def _precompute_arrays(self):
        """Convert all per-step pandas lookups to numpy arrays for fast step() access."""
        T = EnerConsHouse.time_rows.shape[0]
        self._UTCI_arr      = self.UTCI.to_numpy().flatten().astype(np.float32)   if self.UTCI   is not None else None
        self._UTCI24_arr    = self.UTCI24.to_numpy().flatten().astype(np.float32) if self.UTCI24 is not None else None
        self._time_rows_arr = EnerConsHouse.time_rows.to_numpy().astype(np.float32)  # (T, 5)
        self._context_arr   = np.array(
            [float(getattr(self, var).iloc[0, 0]) for var in self.context_vars],
            dtype=np.float32
        )
        self._past_cons_buf = np.zeros(T + 2, dtype=np.float32)  # index 0 = leading zero
        self._past_cons_ptr = 1

    def _get_obs(self):
        return self._agent_location


    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):

        super().reset(seed=seed)

        result = EnerConsHouse.demonstrations

        _pods = result.index.get_level_values('pod').unique()
        self._current_pod = _pods[self.np_random.integers(0, len(_pods))]
        self._pods_seen.add(self._current_pod)
        demo = result.loc[[self._current_pod]]

        self.num_envs = 1 # for using stable_baselines3 wrappers

        # Extract data with proper processing (skip excluded dynamic vars)
        self.UTCI   = None if 'UTCI'   in self._excl_dyn else demo.xs('UTCI',   level='variable').T.reset_index(drop=True).T.reset_index(drop=True).fillna(0)
        self.UTCI24 = None if 'UTCI24' in self._excl_dyn else demo.xs('UTCI24', level='variable').T.reset_index(drop=True).T.reset_index(drop=True).fillna(0)

        # Get all context variables (excluding UTCI, val, and their 24h/lag versions)
        context_vars = [var for var in demo.index.get_level_values('variable').unique()
                        if not var.startswith(('UTCI', 'val')) and var not in self._excl]

        # Extract and store each context variable
        for var in context_vars:
            setattr(self, var, demo.xs(var, level='variable').T.reset_index(drop=True).T.reset_index(drop=True).fillna(0))

        self.context_vars = context_vars
        self.timestep = 0
        self._past_agent_cons = np.array(0)  # Also reset past consumption

        # Recalculate center with new demo data
        self.center = [
            demo.xs('val', level='variable').iloc[0, 0],
            0.0, 0.0, 0.0, 0.0,  # val_lag1..4 (no history at episode start)
        ]
        if self._utci_idx is not None:
            self.center.append(self.UTCI[self.timestep])
        if self._utci24_idx is not None:
            self.center.append(self.UTCI24[self.timestep])
        self.center.extend(EnerConsHouse.time_rows.iloc[self.timestep, :].tolist())

        # Append all context variables (static: shape (1, T), so always use [0, 0])
        for var in context_vars:
            self.center.append(getattr(self, var).iloc[0, 0])

        self.center = [float(x) if isinstance(x, (float, int, np.floating, np.integer)) else float(x[0]) if isinstance(x, np.ndarray) else float(x.iloc[0]) for x in self.center]

        self.reward = None

        self._agent_location = np.array(self.center, dtype=np.float32)
        self._precompute_arrays()

        info = {"info": "none"}

        return tuple([self._agent_location, info])


    def step(self, action):

        if self.timestep >= self.time_rows.shape[0]:
            print(f"WARNING: step() called after episode ended!")
            return tuple([np.array(self._agent_location, dtype=np.float32), 0, True, False, {"info": "episode_ended"}])


        # Record current consumption in history buffer (replaces growing np.concatenate)
        self._past_cons_buf[self._past_cons_ptr] = self._agent_location[0]
        self._past_cons_ptr += 1
        ptr = self._past_cons_ptr

        t = self.timestep
        obs = np.empty(self._n_dynamic + len(self.context_vars), dtype=np.float32)
        obs[0] = np.clip(self._agent_location[0] + action, self.consumption_low, self.consumption_high)
        for k in range(1, 5):
            obs[k] = self._past_cons_buf[ptr - 1 - k] if ptr > k else 0.0
        if self._utci_idx is not None:
            obs[self._utci_idx] = self._UTCI_arr[t]
        if self._utci24_idx is not None:
            obs[self._utci24_idx] = self._UTCI24_arr[t]
        obs[self._time_rows_start:self._time_rows_start + 5] = self._time_rows_arr[t]
        obs[self._n_dynamic:] = self._context_arr
        self._agent_location = obs

        self.timestep += 1
        done = True if self.timestep == self.time_rows.shape[0] else False

        return tuple([np.array(self._agent_location, dtype=np.float32) , 0, done, False, {"info": "none"}])

    def get_pods_seen(self):
        return set(self._pods_seen)

    def reset_pods_seen(self):
        self._pods_seen.clear()

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:

        if(attr_name != "all"):
            print("get_attr returns all agent_location variables!")
        return self._agent_location
