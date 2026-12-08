# -*- coding: utf-8 -*-
"""
Created on Fri Dec 20 14:57:25 2024

@author: utente
"""
from typing import Optional
import re
import numpy as np
import gymnasium as gym
import pandas as pd
import cyclic_encoding
from typing import Any, Union
from collections.abc import Iterable
from demonstrations_to_airl import demonstrations_to_airl, filter_pivot_pods, normalize_pod_id

VecEnvIndices = Union[None, int, Iterable[int]]

# Historical standardized-mode bounds, calibrated on 4-hour data. They are now the
# FLOOR of the data-driven bounds rather than the bounds themselves: see the comment
# at the bound computation in EnerConsHouse.__init__.
LEGACY_CONSUMPTION_CLIP = 3.0
LEGACY_ACTION_BOUND = 3.6
# Share of the expert distribution the widened bounds are allowed to leave outside, per
# tail. Small enough that a single freak reading cannot blow up the action space, large
# enough that the bulk of a skewed hourly distribution stays reachable.
DEFAULT_BOUND_QUANTILE = 0.001


class EnerConsHouse(gym.Env):

    time_rows = None
    demonstrations = None
    path = None
    _demo_cache: dict = {}  # (path, standardize, has_pun, val_start_day, val_end_day) -> (result, time_rows)

    def __init__(self, demonstrationsPath="demonstrations_7.csv",
                 standardize: bool = False, pun_data=None,
                 val_start_day: int = None, val_end_day: int = None,
                 excluded_context_vars=None, excluded_dynamic_vars=None, n_lags=None,
                 keep_pods=None, exclude_pods=None,
                 legacy_bounds: bool = False,
                 bound_quantile: float = DEFAULT_BOUND_QUANTILE,
                 bounds_override=None):

        self.standardize = standardize
        self._excl = frozenset(excluded_context_vars or ())
        self._excl_dyn = frozenset(excluded_dynamic_vars or ())
        self._keep_pods = frozenset(normalize_pod_id(p) for p in keep_pods) if keep_pods else None
        self._exclude_pods = frozenset(normalize_pod_id(p) for p in exclude_pods) if exclude_pods else None

        # demonstrationsPath may be a single CSV or the same list of period files the
        # expert trajectories were built from. Passing the list matters: the environment
        # then normalizes its observations with the SAME combined statistics as the
        # demonstrations (demonstrations_to_airl computes them across all listed files
        # and returns the first one as the primary period). Passing only the first file
        # while the trajectories were built from several silently scales expert and
        # policy observations differently.
        _paths = [demonstrationsPath] if isinstance(demonstrationsPath, str) else list(demonstrationsPath)

        # The pod filter is deliberately NOT part of the cache key: demonstrations_to_airl
        # computes its normalization stats on the full pod population, so two envs that
        # differ only by pod subset (retrain-on-train-pods vs eval-on-holdout) share one
        # parsed+normalized copy of the file and one observation scaling.
        _cache_key = (tuple(_paths), standardize, pun_data is not None, val_start_day, val_end_day,
                      n_lags)
        if _cache_key not in EnerConsHouse._demo_cache:
            result_list = demonstrations_to_airl(_paths, standardize, pun_data=pun_data, n_lags=n_lags,
                                                 only_primary=True)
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
        # Bounds are derived from the FULL pod population, before the filter below, for
        # the same reason demonstrations_to_airl computes its normalization stats that
        # way: two envs that differ only by pod subset (training on train pods,
        # validating on the hold-out) must declare identical observation and action
        # spaces, or the policy is scored in a space it was not trained in.
        _bounds_source = result

        if self._keep_pods is not None or self._exclude_pods is not None:
            result = filter_pivot_pods(result, self._keep_pods, self._exclude_pods)
            if result.empty:
                raise ValueError(
                    f"[EnerConsHouse] pod filter left no pods for {_paths[0]} "
                    f"(keep={len(self._keep_pods or ())}, exclude={len(self._exclude_pods or ())}); "
                    f"the held-out pod ids are probably absent from this period's cluster file.")

        EnerConsHouse.time_rows = _time_rows
        EnerConsHouse.path = _paths[0]
        EnerConsHouse.demonstrations = result
        # Per-instance copies so multiple envs with different pod filters (or different
        # files) can coexist in one process, e.g. retrain-on-train-pods vs
        # eval-on-holdout, or the training env alongside the validation-period env.
        self._demonstrations = result
        self._time_rows = _time_rows

        _pods = result.index.get_level_values('pod').unique()
        demo = result.loc[[_pods[self.np_random.integers(0, len(_pods))]]]

        self._pods_seen: set = set()

        # Number of val history lags present in the loaded demonstrations.
        _variables = result.index.get_level_values('variable').unique()
        self._n_lags = sum(1 for v in _variables if re.fullmatch(r'val_lag\d+', str(v)))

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

        # Compute dynamic observation layout: val + N lags + optional UTCI + optional UTCI24 + 5 time features
        self._n_dynamic = (1 + self._n_lags
                           + (0 if 'UTCI' in self._excl_dyn else 1)
                           + (0 if 'UTCI24' in self._excl_dyn else 1)
                           + 5)
        _next = 1 + self._n_lags  # slot after val + N lags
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

        # Set observation and action bounds. In standardized mode these were fixed at
        # +/-3 sigma (state) and +/-3.6 sigma (action), which is only wide enough for the
        # skew of 4-hour data: at hourly resolution `val` is markedly more right-skewed,
        # so several percent of the expert's own consumption sits above +3 sigma, is
        # unreachable for the policy (step() clips obs[0] into these bounds while expert
        # observations are never clipped), and turns into Wasserstein and action-KS error
        # no matter how good the model is. The bounds are therefore widened to cover the
        # expert distribution actually present in the loaded demonstrations. They never
        # narrow below the historical values, so a 4-hour run only gains reach where its
        # expert needs it, and legacy_bounds=True pins the old constants exactly.
        self._bound_quantile = float(bound_quantile)
        self._legacy_bounds = bool(legacy_bounds)
        n_obs = self._n_dynamic + len(context_vars)
        if standardize:
            cons_lo, cons_hi = -LEGACY_CONSUMPTION_CLIP, LEGACY_CONSUMPTION_CLIP
            act_lo, act_hi = -LEGACY_ACTION_BOUND, LEGACY_ACTION_BOUND
            if bounds_override is not None:
                # A policy must be evaluated in the space it was trained in, so the
                # caller can pin the training run's bounds on an env built from a
                # different period whose own expert distribution would give others.
                cons_lo, cons_hi, act_lo, act_hi = (float(x) for x in bounds_override)
            elif not self._legacy_bounds:
                cons_lo, cons_hi, act_lo, act_hi = self._expert_bounds(
                    _bounds_source, cons_lo, cons_hi, act_lo, act_hi)
            self.consumption_low, self.consumption_high = cons_lo, cons_hi
            self.action_low, self.action_high = act_lo, act_hi
            # The observation box must at least contain the reachable consumption range.
            obs_bound = max(LEGACY_CONSUMPTION_CLIP, abs(cons_lo), abs(cons_hi))
            self.size = [[-obs_bound] * n_obs, [obs_bound] * n_obs]
        else:
            # Min-max normalization already confines every variable to [0,1], so the
            # clip cannot truncate the expert distribution and the bounds stay fixed.
            self.size = [[0] * n_obs, [1] * n_obs]
            self.action_low = -0.6
            self.action_high = 0.6
            self.consumption_low = 0.0
            self.consumption_high = 1.0
        print(f"[EnerConsHouse] bounds: consumption [{self.consumption_low:.3f}, "
              f"{self.consumption_high:.3f}], action [{self.action_low:.3f}, "
              f"{self.action_high:.3f}]"
              f"{' (override)' if bounds_override is not None else ''}"
              f"{' (legacy)' if self._legacy_bounds and bounds_override is None else ''}")

        # Build center vector: val, N lags, optional UTCI, optional UTCI24, time features, context vars
        self.center = [
            demo.xs('val', level='variable').iloc[0, 0],
        ] + [0.0] * self._n_lags  # val_lag1..N (no history at episode start)
        if self._utci_idx is not None:
            self.center.append(self.UTCI[self.timestep])
        if self._utci24_idx is not None:
            self.center.append(self.UTCI24[self.timestep])
        self.center.extend(self._time_rows.iloc[self.timestep, :].tolist())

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

    def _expert_bounds(self, result, cons_lo, cons_hi, act_lo, act_hi):
        """Widen the standardized state/action bounds to cover the expert distribution.

        `result` holds every pod of the loaded period(s), already standardized, so the
        quantiles below describe exactly the demonstrations the discriminator is trained
        against. Actions are the step-to-step difference of `val`, matching how
        build_trajectories_from_result derives the expert action sequence; differences
        are taken per pod so no action straddles two households.

        Bounds only ever widen: at 4-hour resolution, where the historical constants
        already cover the distribution, this is close to a no-op, while at hourly
        resolution it restores the reach the +/-3 sigma clip would otherwise remove.
        """
        try:
            val = result.xs('val', level='variable').to_numpy(dtype=float)
        except KeyError:
            return cons_lo, cons_hi, act_lo, act_hi
        flat = val[np.isfinite(val)]
        if flat.size < 2:
            return cons_lo, cons_hi, act_lo, act_hi

        q = min(max(self._bound_quantile, 0.0), 0.5)
        cons_hi = float(max(cons_hi, np.quantile(flat, 1.0 - q)))
        cons_lo = float(min(cons_lo, np.quantile(flat, q)))

        d = np.diff(val, axis=1)
        d = d[np.isfinite(d)]
        if d.size >= 2:
            # Symmetric: the action distribution of a consumption series is close to
            # symmetric by construction (every rise is followed by a fall), and an
            # asymmetric bound would bias the policy's Laplace mean.
            reach = float(np.quantile(np.abs(d), 1.0 - q))
            act_hi = float(max(act_hi, reach))
            act_lo = float(min(act_lo, -reach))
        return cons_lo, cons_hi, act_lo, act_hi

    def _precompute_arrays(self):
        """Convert all per-step pandas lookups to numpy arrays for fast step() access."""
        T = self._time_rows.shape[0]
        self._UTCI_arr      = self.UTCI.to_numpy().flatten().astype(np.float32)   if self.UTCI   is not None else None
        self._UTCI24_arr    = self.UTCI24.to_numpy().flatten().astype(np.float32) if self.UTCI24 is not None else None
        self._time_rows_arr = self._time_rows.to_numpy().astype(np.float32)  # (T, 5)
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

        result = self._demonstrations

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
        ] + [0.0] * self._n_lags  # val_lag1..N (no history at episode start)
        if self._utci_idx is not None:
            self.center.append(self.UTCI[self.timestep])
        if self._utci24_idx is not None:
            self.center.append(self.UTCI24[self.timestep])
        self.center.extend(self._time_rows.iloc[self.timestep, :].tolist())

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

        if self.timestep >= self._time_rows.shape[0]:
            print(f"WARNING: step() called after episode ended!")
            return tuple([np.array(self._agent_location, dtype=np.float32), 0, True, False, {"info": "episode_ended"}])


        # Record current consumption in history buffer (replaces growing np.concatenate)
        self._past_cons_buf[self._past_cons_ptr] = self._agent_location[0]
        self._past_cons_ptr += 1
        ptr = self._past_cons_ptr

        t = self.timestep
        obs = np.empty(self._n_dynamic + len(self.context_vars), dtype=np.float32)
        obs[0] = np.clip(self._agent_location[0] + action, self.consumption_low, self.consumption_high)
        for k in range(1, self._n_lags + 1):
            obs[k] = self._past_cons_buf[ptr - 1 - k] if ptr > k else 0.0
        if self._utci_idx is not None:
            obs[self._utci_idx] = self._UTCI_arr[t]
        if self._utci24_idx is not None:
            obs[self._utci24_idx] = self._UTCI24_arr[t]
        obs[self._time_rows_start:self._time_rows_start + 5] = self._time_rows_arr[t]
        obs[self._n_dynamic:] = self._context_arr
        self._agent_location = obs

        self.timestep += 1
        done = True if self.timestep == self._time_rows.shape[0] else False

        return tuple([np.array(self._agent_location, dtype=np.float32) , 0, done, False, {"info": "none"}])

    def get_pods_seen(self):
        return set(self._pods_seen)

    def reset_pods_seen(self):
        self._pods_seen.clear()

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:

        if(attr_name != "all"):
            print("get_attr returns all agent_location variables!")
        return self._agent_location
