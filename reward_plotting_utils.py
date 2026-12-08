# -*- coding: utf-8 -*-
"""
Auxiliary functions for reward_plotting.py.
"""

import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------------
# Legacy ridge-extraction helpers (unused in main flow, kept for reference)
# ---------------------------------------------------------------------------

def extract_maxima_ridge(z_values, x_grid, y_grid, percentile=99):
    """
    Extract the ridge of maxima from a 2D heatmap

    Parameters:
    - z_values: 2D numpy array of values
    - x_grid, y_grid: Coordinate grids
    - percentile: Percentile threshold - keep only top (100-percentile)% values overall

    Returns:
    - x_maxima: x-coordinates of top values
    - y_maxima: y-coordinates of top values
    - z_maxima: z-values of top values
    """
    z_copy = np.copy(z_values)

    if np.any(np.isnan(z_copy)):
        min_val = np.nanmin(z_copy)
        z_copy[np.isnan(z_copy)] = min_val - 1

    threshold = np.percentile(z_copy, percentile)
    high_indices = np.where(z_copy >= threshold)

    x_maxima = x_grid[0, high_indices[1]]
    y_maxima = y_grid[high_indices[0], 0]
    z_maxima = z_copy[high_indices]

    if len(x_maxima) > 1000:
        sample_size = 1000
        indices = np.random.choice(len(x_maxima), size=sample_size, replace=False)
        x_maxima = x_maxima[indices]
        y_maxima = y_maxima[indices]
        z_maxima = z_maxima[indices]

    print(f"Threshold value: {threshold}")
    print(f"Found {len(x_maxima)} maxima points")
    if len(x_maxima) > 0:
        print(f"Z values range: {z_maxima.min()} to {z_maxima.max()}")

    return x_maxima, y_maxima, z_maxima


def fit_maxima_ridge_polynomial(max_points, degree=3):
    """
    Fit a polynomial to the maxima ridge with confidence interval

    Parameters:
    - max_points: List of tuples (x, y, z) representing maxima points
    - degree: Degree of polynomial to fit

    Returns:
    - popt: Optimal parameters for the fit
    - pcov: Covariance of parameters
    """
    x_maxima = np.array([point[0] for point in max_points])
    y_maxima = np.array([point[1] for point in max_points])
    z_maxima = np.array([point[2] for point in max_points])

    def polynomial_model(x, *coeffs):
        return np.polyval(coeffs, x)

    p0 = np.zeros(degree + 1)
    p0[-2] = 1

    popt, pcov = curve_fit(polynomial_model, x_maxima, y_maxima,
                           p0=p0,
                           sigma=1/z_maxima,
                           absolute_sigma=True)

    return popt, pcov


def plot_maxima_ridge_polynomial(x_grid, y_grid, z_values, max_points, popt, pcov,
                                 degree, var_1, var_2, percentile, reward_file):
    """
    Plot the original heatmap, maxima points, and fitted polynomial ridge

    Parameters:
    - x_grid, y_grid: Coordinate grids
    - z_values: 2D numpy array of values
    - max_points: List of tuples (x, y, z) representing maxima points
    - popt: Optimal parameters for the fit
    - pcov: Covariance of parameters
    - degree: Degree of polynomial fit
    - reward_file: reward file stem used in the output filename
    """
    x_maxima = np.array([point[0] for point in max_points])
    y_maxima = np.array([point[1] for point in max_points])

    plt.figure(figsize=(12, 7))

    plt.subplot(2, 1, 1)
    plt.imshow(z_values, origin='lower', extent=[0, 1, 0, 1],
               aspect='auto', cmap='viridis')
    plt.colorbar(label='Z values')
    plt.scatter(x_maxima, y_maxima, color='red', label='Maxima Points', alpha=0.3, linewidth=0.3)

    x_line = np.linspace(x_grid.min(), x_grid.max(), 200)
    y_line = np.polyval(popt, x_line)

    n_samples = 1000
    y_samples = np.zeros((n_samples, len(x_line)))
    for i in range(n_samples):
        sampled_params = np.random.multivariate_normal(popt, pcov)
        y_samples[i] = np.polyval(sampled_params, x_line)

    y_lower = np.percentile(y_samples, percentile / 200, axis=0)
    y_upper = np.percentile(y_samples, 100 - percentile / 200, axis=0)

    plt.plot(x_line, y_line, color='white', label=f'Fitted Polynomial (Degree {degree})')
    plt.fill_between(x_line, y_lower, y_upper, color='white', alpha=0.3,
                     label=f'{percentile}% Confidence Interval')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel(var_1)
    plt.ylabel(var_2)
    plt.title('Maxima Ridge Extraction and Polynomial Fitting')
    plt.legend()

    plt.subplot(2, 1, 2)
    y_fit = np.polyval(popt, x_maxima)
    residuals = y_maxima - y_fit
    plt.scatter(x_maxima, residuals, color='blue')
    plt.axhline(y=0, color='red', linestyle='--')
    plt.xlabel(var_1)
    plt.ylabel('Residuals')
    plt.title('Residual Plot')

    print("Polynomial Coefficients (from highest to lowest degree):")
    for i, (coeff, std) in enumerate(zip(popt, np.sqrt(np.diag(pcov)))):
        print(f"Degree {degree-i}: {coeff:.4f} ± {std:.4f}")

    plt.savefig(f"plots/reward_function_heatmap_curveFIT_{reward_file}_{var_1}_{var_2}.png")
    plt.close()


# ---------------------------------------------------------------------------
# Active helpers used throughout reward_plotting.py
# ---------------------------------------------------------------------------

def get_time_masks(d_to_samp, time_rows_stats, standardize):
    """
    Decode hour and day-type from the normalised/standardised time columns in
    d_to_samp and return boolean masks for common splits.

    Day/night split (4 h time resolution of the data):
      Day   = observation timestamps at hours {8, 12, 16}  (08:00 - 20:00)
      Night = observation timestamps at hours {0,  4, 20}  (20:00 - 08:00)

    d_type encoding: 1 = working weekday,
                     0 = weekend or Italian public holiday.
    """
    h1 = d_to_samp['h_enc1'].values
    h2 = d_to_samp['h_enc2'].values
    dt = d_to_samp['d_type'].values
    if standardize:
        h1_raw = h1 * time_rows_stats['h_enc1']['std'] + time_rows_stats['h_enc1']['mean']
        h2_raw = h2 * time_rows_stats['h_enc2']['std'] + time_rows_stats['h_enc2']['mean']
        dt_raw = dt * time_rows_stats['d_type']['std'] + time_rows_stats['d_type']['mean']
    else:
        h1_raw = h1 * (time_rows_stats['h_enc1']['max'] - time_rows_stats['h_enc1']['min']) + time_rows_stats['h_enc1']['min']
        h2_raw = h2 * (time_rows_stats['h_enc2']['max'] - time_rows_stats['h_enc2']['min']) + time_rows_stats['h_enc2']['min']
        dt_raw = dt * (time_rows_stats['d_type']['max'] - time_rows_stats['d_type']['min']) + time_rows_stats['d_type']['min']
    hour = np.round(np.arctan2(h1_raw, h2_raw) * 24 / (2 * np.pi)).astype(int) % 24
    return {
        'weekday': dt_raw >= 0.5,
        'weekend': dt_raw < 0.5,
        'day':     np.isin(hour, [8, 12, 16]),
        'night':   np.isin(hour, [0, 4, 20]),
    }


def get_bill_masks(price_series):
    """
    Split observations into high-price and low-price halves based on the median
    mean_price (€/kWh) value.  price_series is already in original units.

    Returns an empty dict if price_series is None or empty.
    """
    if price_series is None or len(price_series) == 0:
        return {}
    bill_vals = np.asarray(price_series, dtype=float)
    median_price = np.nanmedian(bill_vals)
    return {
        'high_bill': bill_vals > median_price,
        'low_bill':  bill_vals <= median_price,
    }


def compute_mean_price(df, pod_series, result_stats, standardize, hours_per_step=4.0):
    """
    Compute the consumption-weighted mean price (€/kWh) per billing period.

    mean_price = total_bill_cost_€ / (Σ val_kW × hours_per_step)

    hours_per_step is the physical length of one timestep: 4.0 for the 4-hour cluster
    files (the default, so existing callers are unchanged) and 1.0 for hourly ones.
    Passing the wrong one rescales every price by that factor. Callers that have the
    demonstrations' time axis should derive it with resolution.hours_per_step().

    Returns None if 'total_bill_cost' is not in df.
    """
    if 'total_bill_cost' not in df.columns:
        return None
    if standardize:
        bill = (df['total_bill_cost'] * result_stats['total_bill_cost']['std']
                + result_stats['total_bill_cost']['mean'])
        val  = df['val'] * result_stats['val']['std'] + result_stats['val']['mean']
    else:
        bill = (df['total_bill_cost']
                * (result_stats['total_bill_cost']['max'] - result_stats['total_bill_cost']['min'])
                + result_stats['total_bill_cost']['min'])
        val  = (df['val']
                * (result_stats['val']['max'] - result_stats['val']['min'])
                + result_stats['val']['min'])
    val_kwh = val.groupby([pod_series, df['total_bill_cost']]).transform('sum') * hours_per_step
    val_kwh = val_kwh.replace(0, np.nan)
    return bill / val_kwh


def _val_sweep_in_kwh(val_norm_min, val_norm_max, result_stats, standardize,
                      N_VAL_SWEEP=80):
    """Build the (val_sweep_norm, val_sweep_kwh) pair used by the per-obs path."""
    val_sweep_norm = np.linspace(val_norm_min, val_norm_max, N_VAL_SWEEP).astype(np.float32)
    if standardize:
        val_sweep_kwh = (val_sweep_norm * result_stats['val']['std']
                         + result_stats['val']['mean'])
    else:
        val_sweep_kwh = (val_sweep_norm
                         * (result_stats['val']['max'] - result_stats['val']['min'])
                         + result_stats['val']['min'])
    return val_sweep_norm, val_sweep_kwh.astype(np.float32)


def _compute_reward_grid_per_obs(obs_np, model, has_context_encoder, val_idx,
                                 val_sweep_norm, batch_size=65536, progress_every=4):
    """
    Build R_per_obs[i, vi] = R(s_i with val := val_sweep_norm[vi]) for every
    observation i. One reward-net forward pass per val grid point per batch.
    Returns float32 ndarray of shape (N, N_VAL_SWEEP).
    """
    N = obs_np.shape[0]
    N_VAL_SWEEP = len(val_sweep_norm)
    R_per_obs = np.empty((N, N_VAL_SWEEP), dtype=np.float32)
    with torch.no_grad():
        for b0 in range(0, N, batch_size):
            b1 = min(b0 + batch_size, N)
            bs = b1 - b0
            for vi, vn in enumerate(val_sweep_norm):
                obs_v = obs_np[b0:b1].copy()
                obs_v[:, val_idx] = vn
                t_obs  = torch.tensor(obs_v)
                t_act  = torch.zeros(bs, 1, dtype=torch.float32)
                t_done = torch.zeros(bs, 1, dtype=torch.float32)
                if has_context_encoder:
                    n_dyn = model.n_dynamic_features
                    z_s   = model.context_encoder(t_obs[:, n_dyn:])
                    enc_s = torch.cat([t_obs[:, :n_dyn], z_s], dim=1)
                    r_s   = model.base.base(enc_s, t_act, enc_s, t_done).squeeze(-1)
                else:
                    r_s = model.base(t_obs, t_act, t_obs, t_done).squeeze(-1)
                R_per_obs[b0:b1, vi] = r_s.numpy()
            if progress_every and (b0 // batch_size) % progress_every == 0:
                print(f"    MC reward grid: {b1}/{N}")
    return R_per_obs


def compute_softmax_e_per_obs(
    obs_np, model, has_context_encoder,
    val_idx, val_norm_min, val_norm_max,
    result_stats, standardize, tau,
    N_VAL_SWEEP=80, batch_size=65536,
):
    """
    Per-observation softmax expectation E[e | s_i] at a given τ.
    Kept as a thin wrapper around _compute_reward_grid_per_obs + softmax,
    for callers that already have a τ in hand.
    """
    val_sweep_norm, val_sweep_kwh = _val_sweep_in_kwh(
        val_norm_min, val_norm_max, result_stats, standardize, N_VAL_SWEEP)
    R_per_obs = _compute_reward_grid_per_obs(
        obs_np, model, has_context_encoder, val_idx, val_sweep_norm,
        batch_size=batch_size)
    W = _softmax_weights(R_per_obs, float(tau))
    return (W * val_sweep_kwh[None, :]).sum(axis=1).astype(np.float32)


def compute_mc_softmax_pipeline(
    obs_np, model, has_context_encoder,
    val_idx, val_norm_min, val_norm_max,
    result_stats, standardize,
    empirical_mean_kWh,
    N_VAL_SWEEP=80, batch_size=65536,
):
    """
    Full per-observation softmax pipeline:
      1. Build R_per_obs[i, vi] = R(s_i; val := val_sweep[vi]).
      2. Compute τ_iqr from the per-obs R distribution.
      3. Calibrate τ so the global mean of E[e | s_i] matches empirical_mean_kWh.
      4. Compute per-obs softmax expectation E[e | s_i] at τ_calib.

    This is the per-obs MC counterpart of compute_softmax_surface — it
    evaluates the softmax at the FULL empirical state of each observation
    rather than at (UTCI, bill)-cell-averaged rewards, so all other state
    variables (urbanization, vintage, GVI, AC ownership, income, hour,
    season, ...) enter at their true per-obs values.

    Returns
    -------
    E_e_per_obs   : float32 ndarray (N,)  — softmax-expected consumption per obs (kWh)
    tau_calib     : float
    tau_iqr       : float
    val_sweep_kwh : float32 ndarray (N_VAL_SWEEP,)
    """
    val_sweep_norm, val_sweep_kwh = _val_sweep_in_kwh(
        val_norm_min, val_norm_max, result_stats, standardize, N_VAL_SWEEP)
    R_per_obs = _compute_reward_grid_per_obs(
        obs_np, model, has_context_encoder, val_idx, val_sweep_norm,
        batch_size=batch_size)

    finite_vals = R_per_obs[np.isfinite(R_per_obs)]
    tau_iqr = float(np.percentile(finite_vals, 75) - np.percentile(finite_vals, 25))
    if tau_iqr <= 0:
        tau_iqr = float(np.std(finite_vals)) or 1.0

    R64 = R_per_obs.astype(np.float64)
    vk64 = val_sweep_kwh.astype(np.float64)
    tau_calib = _find_calibrated_tau(
        R64, vk64, empirical_mean_kWh,
        tau_lo=tau_iqr * 0.001, tau_hi=tau_iqr * 1000.0,
    )
    if tau_calib >= tau_iqr * 900:
        print(f"    MC softmax: τ_iqr={tau_iqr:.4f}  τ_calib={tau_calib:.4f}"
              f"  [WARN: degenerate — val-axis R sensitivity too low to calibrate]"
              f"  (target={empirical_mean_kWh:.4f} kWh)")
    else:
        print(f"    MC softmax: τ_iqr={tau_iqr:.4f}  τ_calib={tau_calib:.4f}"
              f"  (target={empirical_mean_kWh:.4f} kWh)")

    W = _softmax_weights(R_per_obs, float(tau_calib))
    E_e_per_obs = (W * val_sweep_kwh[None, :]).sum(axis=1).astype(np.float32)
    return E_e_per_obs, float(tau_calib), float(tau_iqr), val_sweep_kwh


# ---------------------------------------------------------------------------
# Alternate sweeps for the softmax-optimal-consumption diagnostic:
#   (a) shrink the val sweep to a local, per-UTCI-bin percentile range of the
#       actually-observed val distribution instead of the full env bounds
#       (keeps the probed range on-manifold);
#   (b) shift the val_lag* features forward the way EnerConsHouse.step()
#       does, so the hypothetical val is evaluated with a history that is
#       causally consistent with it, instead of the real observation's
#       (unrelated) lag history.
# Both reuse the tau already calibrated by compute_mc_softmax_pipeline — the
# point is to isolate the effect of the sweep construction, not to
# recalibrate against a different target.
# ---------------------------------------------------------------------------

def compute_softmax_local_range_per_obs(
    obs_np, utci_plot, model, has_context_encoder, val_idx,
    result_stats, standardize, tau, bins_u,
    pct_lo=1.0, pct_hi=99.0, min_bin_obs=10,
    N_VAL_SWEEP=80, batch_size=65536,
):
    """
    Per-observation softmax expectation E[e | s_i] at a fixed tau, with the
    val sweep range shrunk — per UTCI bin (edges `bins_u`) — to the
    [pct_lo, pct_hi] percentile range of the REAL val values observed in
    that bin, instead of the full environment consumption bounds.

    Bins with fewer than `min_bin_obs` observations are left as NaN (too few
    points for a stable local percentile range).

    Returns
    -------
    E_e_per_obs : float32 ndarray (N,) — NaN where the obs's bin was skipped
    """
    N = obs_np.shape[0]
    E_e = np.full(N, np.nan, dtype=np.float32)

    if standardize:
        real_val_kwh = (obs_np[:, val_idx] * result_stats['val']['std']
                         + result_stats['val']['mean'])
    else:
        real_val_kwh = (obs_np[:, val_idx]
                         * (result_stats['val']['max'] - result_stats['val']['min'])
                         + result_stats['val']['min'])

    bin_ids = np.digitize(utci_plot, bins_u) - 1
    n_bins = len(bins_u) - 1
    for b in range(n_bins):
        mask = bin_ids == b
        n_obs = int(mask.sum())
        if n_obs < min_bin_obs:
            continue
        lo_kwh, hi_kwh = np.percentile(real_val_kwh[mask], [pct_lo, pct_hi])
        if hi_kwh <= lo_kwh:
            hi_kwh = lo_kwh + 1e-3
        if standardize:
            v_lo = (lo_kwh - result_stats['val']['mean']) / result_stats['val']['std']
            v_hi = (hi_kwh - result_stats['val']['mean']) / result_stats['val']['std']
        else:
            v_lo = (lo_kwh - result_stats['val']['min']) / (result_stats['val']['max'] - result_stats['val']['min'])
            v_hi = (hi_kwh - result_stats['val']['min']) / (result_stats['val']['max'] - result_stats['val']['min'])
        E_e[mask] = compute_softmax_e_per_obs(
            obs_np[mask], model, has_context_encoder, val_idx,
            v_lo, v_hi, result_stats, standardize, tau,
            N_VAL_SWEEP=N_VAL_SWEEP, batch_size=batch_size,
        )
    return E_e


def build_lag_shifted_obs(obs_np, val_idx, lag_idx, result_stats, standardize):
    """
    Return a copy of obs_np with the val_lag1..N columns shifted forward one
    step using the REAL observed history — new_lag1 <- real val, new_lag_k
    <- real lag_{k-1} for k=2..N — mirroring the FIFO shift register in
    EnerConsHouse.step(). Each variable is renormalised through its own
    result_stats entry (val_lag_k is standardised/min-max-scaled independently
    of val and of the other lags). Independent of the swept val value, so it
    is computed once and reused for every point of the val sweep.

    lag_idx : list of column indices for val_lag1..val_lagN, in order.
    """
    obs_shift = obs_np.copy()
    if not lag_idx:
        return obs_shift

    def _renorm(x, from_stats, to_stats):
        if standardize:
            kwh = x * from_stats['std'] + from_stats['mean']
            return (kwh - to_stats['mean']) / to_stats['std']
        else:
            kwh = x * (from_stats['max'] - from_stats['min']) + from_stats['min']
            return (kwh - to_stats['min']) / (to_stats['max'] - to_stats['min'])

    val_stats = result_stats['val']
    lag_stats = [result_stats[f'val_lag{k}'] for k in range(1, len(lag_idx) + 1)]

    obs_shift[:, lag_idx[0]] = _renorm(obs_np[:, val_idx], val_stats, lag_stats[0])
    for k in range(1, len(lag_idx)):
        obs_shift[:, lag_idx[k]] = _renorm(
            obs_np[:, lag_idx[k - 1]], lag_stats[k - 1], lag_stats[k])
    return obs_shift


def compute_argmax_surface(
    obs_np,
    utci_plot,
    bill_plot,
    model,
    has_context_encoder,
    val_idx,
    val_norm_min,
    val_norm_max,
    result_stats,
    standardize,
    N_VAL_SWEEP=80,
    MIN_OBS=2,
    return_raw=False,
    utci_range=None,
):
    """
    For each (UTCI, price) grid cell find the consumption value that maximises
    the mean reward — the "most expert-like" consumption at that condition.

    Parameters
    ----------
    obs_np : float32 ndarray (N, D)
        Daytime-filtered observation matrix (normalised/standardised).
    utci_plot : float ndarray (N,)
        Denormalised UTCI values (°C) for each observation row.
    bill_plot : float ndarray (N,)
        Mean electricity price (€/kWh) for each observation row.
    model : reward network (torch.nn.Module, eval mode)
    has_context_encoder : bool
    val_idx : int
        Column index of 'val' in obs_np.
    val_norm_min, val_norm_max : float
        Normalised/standardised min and max of the 'val' variable.
    result_stats : dict  {var: {std, mean} or {min, max}}
    standardize : bool
    N_VAL_SWEEP : int  (default 80)
    MIN_OBS : int  (default 2)
    utci_range : (float, float) or None
        If provided, use a fixed UTCI axis [utci_range[0], utci_range[1]] instead
        of data-driven percentiles. Observations outside this range are excluded.

    Returns
    -------
    argmax_surface : float ndarray (n_bins_u, n_bins_b)  — kWh values
    bins_u : float ndarray (n_bins_u + 1,)
    bins_b : float ndarray (n_bins_b + 1,)
    """
    from collections import defaultdict

    if utci_range is not None:
        bins_u = np.linspace(utci_range[0], utci_range[1], 101)
    else:
        bins_u = np.linspace(np.percentile(utci_plot, 1),
                             np.percentile(utci_plot, 99), 101)
    bins_b = np.linspace(np.percentile(bill_plot,  1),
                         np.percentile(bill_plot,  99), 101)
    n_bins_u = len(bins_u) - 1
    n_bins_b = len(bins_b) - 1
    argmax_surface = np.full((n_bins_u, n_bins_b), np.nan)

    iu_assign = np.searchsorted(bins_u, utci_plot, side='right') - 1
    ib_assign = np.searchsorted(bins_b, bill_plot, side='right') - 1
    valid_mask = ((iu_assign >= 0) & (iu_assign < n_bins_u) &
                  (ib_assign >= 0) & (ib_assign < n_bins_b))

    cell_to_raw = defaultdict(list)
    for n in np.where(valid_mask)[0]:
        cell_to_raw[(iu_assign[n], ib_assign[n])].append(n)

    cell_keys        = []
    cell_chunks      = []
    cell_orig_sizes  = []
    for (iu_k, ib_k), raw_idx in cell_to_raw.items():
        raw_idx = np.array(raw_idx)
        if len(raw_idx) < MIN_OBS:
            continue
        cell_orig_sizes.append(len(raw_idx))
        if len(raw_idx) > 150:
            raw_idx = np.random.choice(raw_idx, 150, replace=False)
        cell_keys.append((iu_k, ib_k))
        cell_chunks.append(raw_idx)

    n_obs_surface = np.zeros((n_bins_u, n_bins_b), dtype=np.int32)
    for ci, (iu_k, ib_k) in enumerate(cell_keys):
        n_obs_surface[iu_k, ib_k] = cell_orig_sizes[ci]

    if not cell_keys:
        return argmax_surface, bins_u, bins_b, n_obs_surface

    cell_sizes   = np.array([len(c) for c in cell_chunks], dtype=np.int64)
    obs_cell_ids = np.repeat(np.arange(len(cell_keys)), cell_sizes)
    packed_obs   = np.concatenate([obs_np[c] for c in cell_chunks]).astype(np.float32)
    total_obs    = packed_obs.shape[0]
    n_cells      = len(cell_keys)
    print(f"    Argmax: {n_cells} occupied cells, {total_obs} packed obs")

    val_sweep  = np.linspace(val_norm_min, val_norm_max, N_VAL_SWEEP)
    all_mean_R = np.zeros((n_cells, N_VAL_SWEEP), dtype=np.float32)
    t_act  = torch.zeros(total_obs, 1, dtype=torch.float32)
    t_done = torch.zeros(total_obs, 1, dtype=torch.float32)

    with torch.no_grad():
        for vi, vn in enumerate(val_sweep):
            obs_v = packed_obs.copy()
            obs_v[:, val_idx] = vn
            t_obs = torch.tensor(obs_v)
            if has_context_encoder:
                n_dyn = model.n_dynamic_features
                z_s   = model.context_encoder(t_obs[:, n_dyn:])
                enc_s = torch.cat([t_obs[:, :n_dyn], z_s], dim=1)
                r_s   = model.base.base(enc_s, t_act, enc_s, t_done).squeeze(-1)
            else:
                r_s = model.base(t_obs, t_act, t_obs, t_done).squeeze(-1)
            r_np  = r_s.numpy()
            r_sum = np.bincount(obs_cell_ids, weights=r_np, minlength=n_cells)
            all_mean_R[:, vi] = r_sum / cell_sizes
            if vi % 10 == 0:
                print(f"    Argmax sweep: {vi}/{N_VAL_SWEEP}")

    for ci, (iu_k, ib_k) in enumerate(cell_keys):
        best_norm = val_sweep[np.argmax(all_mean_R[ci])]
        if standardize:
            best_kw = best_norm * result_stats['val']['std'] + result_stats['val']['mean']
        else:
            best_kw = (best_norm * (result_stats['val']['max'] - result_stats['val']['min'])
                       + result_stats['val']['min'])
        argmax_surface[iu_k, ib_k] = best_kw

    if return_raw:
        return argmax_surface, bins_u, bins_b, n_obs_surface, all_mean_R, val_sweep, cell_keys
    return argmax_surface, bins_u, bins_b, n_obs_surface


def compute_obs_mean_surface(val_obs, utci_obs, price_obs, bins_u, bins_b):
    """
    Bin observed consumption into a (UTCI, price) grid and return the mean
    and observation count per cell — the standard counterpart to
    compute_argmax_surface (which uses the reward network).

    Parameters
    ----------
    val_obs   : 1-D float array  — observed consumption (kWh, denormalised)
    utci_obs  : 1-D float array  — observed UTCI (°C, denormalised)
    price_obs : 1-D float array  — observed mean price (€/kWh)
    bins_u    : 1-D float array  — UTCI bin edges  (n_bins_u + 1,)
    bins_b    : 1-D float array  — price bin edges (n_bins_b + 1,)

    Returns
    -------
    obs_surface : float ndarray (n_bins_u, n_bins_b)  — mean observed Q per cell
    n_obs       : int   ndarray (n_bins_u, n_bins_b)  — observation count per cell
    """
    n_u = len(bins_u) - 1
    n_b = len(bins_b) - 1
    u_idx    = np.clip(np.digitize(utci_obs,  bins_u) - 1, 0, n_u - 1)
    b_idx    = np.clip(np.digitize(price_obs, bins_b) - 1, 0, n_b - 1)
    flat_idx = u_idx * n_b + b_idx
    n_cells  = n_u * n_b

    count_flat = np.bincount(flat_idx, minlength=n_cells)
    sum_flat   = np.bincount(flat_idx, weights=val_obs.astype(float),
                             minlength=n_cells)
    mean_flat  = np.where(count_flat > 0, sum_flat / count_flat, np.nan)

    obs_surface = mean_flat.reshape(n_u, n_b)
    n_obs       = count_flat.reshape(n_u, n_b).astype(np.int32)
    obs_surface[n_obs == 0] = np.nan
    return obs_surface, n_obs


def plot_argmax_surface(argmax_surface, bins_u, bins_b, title, out_path, dpi=300,
                        n_obs_surface=None, min_obs_plot=None):
    """
    Render the argmax consumption surface as an imshow + contour map and save.

    Parameters
    ----------
    argmax_surface : float ndarray (n_bins_u, n_bins_b)
    bins_u : float ndarray  — UTCI bin edges (°C)
    bins_b : float ndarray  — price bin edges (€/kWh)
    title  : str
    out_path : str or Path
    dpi    : int
    n_obs_surface : int ndarray (n_bins_u, n_bins_b) or None
        Observation count per cell; used together with min_obs_plot.
    min_obs_plot : int or None
        Cells with fewer observations than this threshold are masked to 0.
    """
    argmax_surface = argmax_surface.copy()
    if n_obs_surface is not None and min_obs_plot is not None:
        argmax_surface[n_obs_surface < min_obs_plot] = np.nan
    # Replace remaining NaN (unvisited cells) with 0 so they render at the
    # neutral center of the colormap rather than as white "missing data" patches.
    argmax_surface = np.nan_to_num(argmax_surface, nan=0.0)

    # Use a diverging palette centred at 0 when the surface has both signs.
    _has_neg = np.any(argmax_surface < 0)
    _has_pos = np.any(argmax_surface > 0)
    if _has_neg and _has_pos:
        import matplotlib.colors as _mcolors
        _vmax = float(np.nanpercentile(np.abs(argmax_surface), 98)) or 1.0
        _norm = _mcolors.TwoSlopeNorm(vcenter=0,
                                       vmin=-_vmax, vmax=_vmax)
        _cmap = 'RdBu_r'
    else:
        _norm = None
        _cmap = 'viridis'

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(
        argmax_surface.T, origin='lower', aspect='auto', cmap=_cmap,
        norm=_norm, extent=[bins_u[0], bins_u[-1], bins_b[0], bins_b[-1]],
    )
    plt.colorbar(im, ax=ax, label='Argmax consumption (kWh/h)')
    ax.set_xlabel('UTCI (°C)')
    ax.set_ylabel('Mean price (€/kWh)')
    ax.set_title(title)
    u_centers = (bins_u[:-1] + bins_u[1:]) / 2
    b_centers = (bins_b[:-1] + bins_b[1:]) / 2
    valid = ~np.all(np.isnan(argmax_surface), axis=0)
    if valid.any():
        cs = ax.contour(
            u_centers, b_centers, argmax_surface.T,
            levels=6, colors='white', linewidths=0.8, alpha=0.6,
        )
        ax.clabel(cs, inline=True, fontsize=7, fmt='%.2f')
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Softmax-weighted expected consumption surfaces
# ---------------------------------------------------------------------------

def _softmax_weights(R_cells, tau):
    """
    Vectorised numerically-stable softmax over the val axis.

    Parameters
    ----------
    R_cells : float ndarray (n_cells, N_VAL_SWEEP)
    tau     : float — temperature

    Returns
    -------
    weights : float ndarray (n_cells, N_VAL_SWEEP)  — each row sums to 1
    """
    log_w = R_cells / tau
    log_w = log_w - log_w.max(axis=1, keepdims=True)
    w = np.exp(log_w)
    w /= w.sum(axis=1, keepdims=True)
    return w


def _global_mean_softmax(R_cells, val_kWh, tau):
    """Mean expected consumption over all cells at temperature tau."""
    w = _softmax_weights(R_cells, tau)
    return float((w * val_kWh[None, :]).sum(axis=1).mean())


def _find_calibrated_tau(R_cells, val_kWh, target_mean,
                         tau_lo, tau_hi, n_iter=400):
    """
    Bisect for the temperature tau such that the global mean of the
    softmax-expected consumption equals target_mean (kWh per timestep).

    Returns tau_calib, or the log-midpoint of [tau_lo, tau_hi] if no
    sign change is found (calibration is not achievable in that range).
    """
    f_lo = _global_mean_softmax(R_cells, val_kWh, tau_lo) - target_mean
    f_hi = _global_mean_softmax(R_cells, val_kWh, tau_hi) - target_mean

    if not (np.isfinite(f_lo) and np.isfinite(f_hi)):
        return float(np.exp((np.log(tau_lo) + np.log(tau_hi)) / 2))

    if f_lo * f_hi > 0:
        # No sign change — target is outside the achievable range.
        # Return whichever endpoint is closest to target.
        best = tau_lo if abs(f_lo) < abs(f_hi) else tau_hi
        achievable_lo = target_mean + f_lo   # == E[Q](tau_lo)
        achievable_hi = target_mean + f_hi   # == E[Q](tau_hi)
        if best == tau_lo:
            print(
                f"    [WARN tau_calib degenerate — lower bound] "
                f"Target {target_mean:.4f} kWh is ABOVE the achievable range "
                f"[{achievable_hi:.4f}, {achievable_lo:.4f}] kWh. "
                f"Even at τ→0 the reward model concentrates on too-low consumption. "
                f"tau_calib=τ_lo={tau_lo:.5f} is a fallback, not a true calibration."
            )
        else:
            print(
                f"    [WARN tau_calib degenerate — upper bound] "
                f"Target {target_mean:.4f} kWh is BELOW the achievable range "
                f"[{achievable_hi:.4f}, {achievable_lo:.4f}] kWh. "
                f"Even at τ→∞ the reward model concentrates on too-high consumption. "
                f"tau_calib=τ_hi={tau_hi:.5f} is a fallback, not a true calibration."
            )
        return best

    tau_mid = tau_lo
    for _ in range(n_iter):
        tau_mid = float(np.exp((np.log(tau_lo) + np.log(tau_hi)) / 2))
        f_mid = _global_mean_softmax(R_cells, val_kWh, tau_mid) - target_mean
        if abs(f_mid) < 1e-9:
            break
        if f_lo * f_mid < 0:
            tau_hi = tau_mid
            f_hi = f_mid
        else:
            tau_lo = tau_mid
            f_lo = f_mid
    return tau_mid


def compute_softmax_surface(
    all_mean_R,
    val_sweep_norm,
    cell_keys,
    n_bins_u,
    n_bins_b,
    result_stats,
    standardize,
    n_obs_surface,
    min_obs=2,
    empirical_mean_kWh=None,
    fixed_tau=None,
):
    """
    Compute softmax-weighted expected consumption surfaces at three temperature
    scales derived from the reward distribution:

      τ_low   = 0.1 × IQR(R)   →  near-argmax (sharp)
      τ_calib = calibrated so that the global mean matches empirical_mean_kWh
                (falls back to τ_iqr when empirical_mean_kWh is None)
      τ_high  = 5 × IQR(R)     →  broad / near-uniform

    Sparse cells (n_obs < min_obs) are masked to NaN.

    Parameters
    ----------
    all_mean_R      : float32 ndarray (n_cells, N_VAL_SWEEP)
    val_sweep_norm  : float ndarray (N_VAL_SWEEP,)  — normalised val grid
    cell_keys       : list of (iu, ib) int tuples
    n_bins_u, n_bins_b : int
    result_stats    : dict
    standardize     : bool
    n_obs_surface   : int ndarray (n_bins_u, n_bins_b)
    min_obs         : int
    empirical_mean_kWh : float or None
        Per-timestep empirical mean consumption used to calibrate τ_calib.

    Returns
    -------
    surfaces  : dict  {label: ndarray (n_bins_u, n_bins_b)}  — kWh
    std_calib : ndarray (n_bins_u, n_bins_b)  — std[val] at τ_calib
    tau_values : dict {label: float}
    """
    # Denormalise val grid to kWh
    if standardize:
        val_kWh = (val_sweep_norm * result_stats['val']['std']
                   + result_stats['val']['mean'])
    else:
        val_kWh = (val_sweep_norm
                   * (result_stats['val']['max'] - result_stats['val']['min'])
                   + result_stats['val']['min'])

    # Build a validity mask over cells (exclude sparse)
    valid_cell = np.array([
        n_obs_surface[iu, ib] >= min_obs
        for (iu, ib) in cell_keys
    ])
    R_valid = all_mean_R[valid_cell].astype(np.float64)

    # --- Tau selection ---
    finite_vals = R_valid[np.isfinite(R_valid)]
    tau_iqr = float(np.percentile(finite_vals, 75) - np.percentile(finite_vals, 25))
    if tau_iqr <= 0:
        tau_iqr = float(np.std(finite_vals)) or 1.0

    if fixed_tau is not None:
        tau_calib = fixed_tau
        tau_low  = fixed_tau * 0.1
        print(f"    Softmax: τ_iqr={tau_iqr:.4f}  τ_calib={tau_calib:.4f} (fixed)")
    else:
        tau_low  = tau_iqr * 0.1

        if empirical_mean_kWh is not None:
            tau_calib = _find_calibrated_tau(
                R_valid, val_kWh, empirical_mean_kWh,
                tau_lo=tau_iqr * 0.001, tau_hi=tau_iqr * 1000.0,
            )
            if tau_calib >= tau_iqr * 900:
                print(f"    Softmax: τ_iqr={tau_iqr:.4f}  τ_calib={tau_calib:.4f}"
                      f"  [WARN: degenerate — val-axis R sensitivity too low to calibrate]"
                      f"  (target={empirical_mean_kWh:.4f} kWh)")
            else:
                print(f"    Softmax: τ_iqr={tau_iqr:.4f}  τ_calib={tau_calib:.4f}"
                      f"  (target={empirical_mean_kWh:.4f} kWh)")
        else:
            tau_calib = tau_iqr * 10.0
            print(f"    Softmax: τ_iqr={tau_iqr:.4f}  τ_calib=10×τ_iqr (no empirical mean)")

    tau_specs = [
        (f'τ_low={tau_low:.3f}',     tau_low,   False),
        (f'τ_iqr={tau_iqr:.3f}',     tau_iqr,   False),
        (f'τ_calib={tau_calib:.3f}', tau_calib, True),
    ]

    surfaces  = {}
    std_calib = np.full((n_bins_u, n_bins_b), np.nan)
    tau_values = {}

    for label, tau, is_calib in tau_specs:
        tau_values[label] = tau
        surf     = np.full((n_bins_u, n_bins_b), np.nan)
        std_surf = np.full((n_bins_u, n_bins_b), np.nan)

        # Vectorised: compute for all valid cells at once
        w = _softmax_weights(R_valid, tau)          # (n_valid, N_VAL_SWEEP)
        e_val  = (w * val_kWh[None, :]).sum(axis=1) # (n_valid,)
        e_val2 = (w * val_kWh[None, :] ** 2).sum(axis=1)
        std_val = np.sqrt(np.clip(e_val2 - e_val ** 2, 0, None))

        vi = 0
        for ci, (iu_k, ib_k) in enumerate(cell_keys):
            if not valid_cell[ci]:
                continue
            surf[iu_k, ib_k]     = e_val[vi]
            std_surf[iu_k, ib_k] = std_val[vi]
            vi += 1

        surfaces[label] = surf
        if is_calib:
            std_calib = std_surf

    return surfaces, std_calib, tau_values


def plot_softmax_multiscale(
    surfaces,
    std_calib,
    bins_u,
    bins_b,
    n_obs_surface,
    min_obs_plot,
    title,
    out_path,
    empirical_mean_kWh=None,
    vmin_val=0.0,
    vmax_val=None,
    dpi=300,
    utci_hist_data=None,
    mean_opt_diff=None,
    demo_year=None,
    ylim_opt=None,
):
    """
    Four-panel figure: three softmax-expected consumption maps (τ_low,
    τ_calib, τ_high) sharing a common colour scale, plus a std[val]
    panel at τ_calib showing reward-landscape uncertainty.

    Sparse cells are masked to NaN (rendered in grey).

    Parameters
    ----------
    surfaces          : dict {label: ndarray (n_bins_u, n_bins_b)}
    std_calib         : ndarray (n_bins_u, n_bins_b)
    bins_u, bins_b    : bin-edge arrays
    n_obs_surface     : int ndarray (n_bins_u, n_bins_b)
    min_obs_plot      : int  — cells below this count are masked
    title             : str
    out_path          : str or Path
    empirical_mean_kWh: float or None  — shown as a reference line in titles
    vmax_val          : float or None  — if None, set to 99th pct of valid surface values
    dpi               : int
    """
    u_centers = (bins_u[:-1] + bins_u[1:]) / 2
    b_centers = (bins_b[:-1] + bins_b[1:]) / 2

    if vmax_val is None:
        _all_valid = []
        for _surf in surfaces.values():
            _s = _surf.copy()
            if n_obs_surface is not None and min_obs_plot is not None:
                _s[n_obs_surface < min_obs_plot] = np.nan
            _v = _s[np.isfinite(_s)]
            if len(_v):
                _all_valid.append(_v)
        vmax_val = float(np.percentile(np.concatenate(_all_valid), 99)) if _all_valid else 2.0

    from matplotlib.gridspec import GridSpec as _GridSpec
    _add_extra = utci_hist_data is not None
    _add_diff  = _add_extra and mean_opt_diff is not None
    # Single-column layout: histogram (narrow) / τ_calib raster / opt curve / diff
    if _add_diff:
        _h_ratios, _fig_h = [0.15, 1.0, 0.50, 0.50], 14.0
    elif _add_extra:
        _h_ratios, _fig_h = [0.15, 1.0, 0.50], 11.0
    else:
        _h_ratios, _fig_h = [1.0], 6.5
    _n_rows = len(_h_ratios)
    fig = plt.figure(figsize=(9.0, _fig_h))
    _gs = _GridSpec(_n_rows, 1, figure=fig, height_ratios=_h_ratios, hspace=0.42)
    _raster_row = 1 if _add_extra else 0
    if _add_extra:
        ax_hist_sm = fig.add_subplot(_gs[0, 0])
        ax_opt_sm  = fig.add_subplot(_gs[2, 0])
        ax_diff_sm = fig.add_subplot(_gs[3, 0]) if _add_diff else None
    else:
        ax_hist_sm = ax_opt_sm = ax_diff_sm = None
    ax_calib = fig.add_subplot(_gs[_raster_row, 0])

    def _mask(arr):
        a = arr.copy()
        if n_obs_surface is not None and min_obs_plot is not None:
            a[n_obs_surface < min_obs_plot] = np.nan
        return a

    def _imshow_contour(ax, data, cmap, vmin, vmax, cbar_label, panel_title):
        masked = _mask(data)
        ax.set_facecolor('#cccccc')
        im = ax.imshow(
            masked.T, origin='lower', aspect='auto',
            cmap=cmap, vmin=vmin, vmax=vmax,
            extent=[bins_u[0], bins_u[-1], bins_b[0], bins_b[-1]],
        )
        plt.colorbar(im, ax=ax, label=cbar_label, shrink=0.85)
        valid = np.isfinite(masked)
        if valid.any():
            try:
                cs = ax.contour(
                    u_centers, b_centers, masked.T,
                    levels=6, colors='white', linewidths=0.7, alpha=0.65,
                )
                ax.clabel(cs, inline=True, fontsize=7, fmt='%.2f')
            except Exception:
                pass
        ax.set_xlabel('UTCI (°C)')
        ax.set_ylabel('Mean price (€/kWh)')
        ax.set_title(panel_title, fontsize=9)
        ax.set_xlim(bins_u[0], bins_u[-1])
        ax.set_ylim(0.01, 0.25)

    # Single raster: τ_calib only
    _calib_key_plt = next(k for k in surfaces if 'calib' in k)
    _calib_surf_plt = surfaces[_calib_key_plt]
    _gm_calib = float(np.nanmean(_mask(_calib_surf_plt)))
    _calib_subtitle = f'{_calib_key_plt}\nE[val]={_gm_calib:.3f} kWh/h'
    if empirical_mean_kWh is not None:
        _calib_subtitle += f'  [emp={empirical_mean_kWh:.3f}]'
    _imshow_contour(ax_calib, _calib_surf_plt, 'viridis', vmin_val, vmax_val,
                    'E[val] (kWh/h)', _calib_subtitle)

    if _add_extra:
        # Histogram of UTCI values (all PODs, all hours)
        ax_hist_sm.hist(utci_hist_data, bins=60, range=(bins_u[0], bins_u[-1]),
                        color='steelblue', alpha=0.7, edgecolor='none')
        ax_hist_sm.set_xlim(bins_u[0], bins_u[-1])
        ax_hist_sm.set_xlabel('UTCI (°C)', fontsize=8)
        ax_hist_sm.set_ylabel('Count', fontsize=8)
        ax_hist_sm.set_title('UTCI frequency — all PODs, all hours', fontsize=8)
        ax_hist_sm.tick_params(labelsize=7)

        # Mean softmax-optimal E[e] vs UTCI (marginalize calib surface over price)
        _calib_k = next(k for k in surfaces if 'calib' in k)
        _cs = surfaces[_calib_k].copy()
        _cs[n_obs_surface < min_obs_plot] = np.nan
        _ow = np.where(n_obs_surface >= min_obs_plot, n_obs_surface.astype(float), 0.0)
        _ows = _ow.sum(axis=1)
        _mean_opt = np.where(_ows > 0, np.nansum(_cs * _ow, axis=1) / _ows, np.nan)
        _uctrs = 0.5 * (bins_u[:-1] + bins_u[1:])
        ax_opt_sm.plot(_uctrs, _mean_opt, color='darkred', lw=1.5, marker='o', ms=2.5,
                       label='Optimal E[e] (τ_calib)')
        if empirical_mean_kWh is not None:
            ax_opt_sm.axhline(empirical_mean_kWh, color='grey', lw=0.8, ls='--',
                              label=f'Empirical mean {empirical_mean_kWh:.3f} kWh/h')
        ax_opt_sm.set_xlabel('UTCI (°C)', fontsize=8)
        ax_opt_sm.set_ylabel('Mean E[e] (kWh/h)', fontsize=8)
        ax_opt_sm.set_title(
            'Mean softmax-optimal consumption vs UTCI (τ_calib, price-weighted, daytime)',
            fontsize=8)
        ax_opt_sm.tick_params(labelsize=7)
        ax_opt_sm.legend(fontsize=7)
        if ylim_opt is not None:
            ax_opt_sm.set_ylim(ylim_opt)

    if _add_diff:
        _yr_lbl = str(demo_year) if demo_year else 'this year'
        ax_diff_sm.plot(_uctrs, mean_opt_diff, color='darkorange', lw=1.5,
                        marker='o', ms=2.5, label=f'Δ E[e] ({_yr_lbl} − 2021)')
        ax_diff_sm.axhline(0, color='k', lw=0.8, ls='--')
        ax_diff_sm.set_xlabel('UTCI (°C)', fontsize=8)
        ax_diff_sm.set_ylabel('Δ Mean E[e] (kWh/h)', fontsize=8)
        ax_diff_sm.set_title(
            f'Shift in optimal consumption vs 2021 baseline (τ_calib, price-weighted)',
            fontsize=8)
        ax_diff_sm.set_ylim(-0.5, 0.5)
        ax_diff_sm.tick_params(labelsize=7)
        ax_diff_sm.legend(fontsize=7)

    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()
    print(f"  Saved: {out_path}")


def compute_reward_utci_val_surface(all_mean_R, val_sweep_norm, cell_keys,
                                    n_bins_u, result_stats, standardize,
                                    n_obs_surface=None):
    """
    Aggregate mean reward over the price dimension to produce an
    (n_bins_u, N_VAL_SWEEP) surface in (UTCI, consumption) space.

    Returns
    -------
    reward_surface : float ndarray (n_bins_u, N_VAL_SWEEP)  — mean R per cell
    val_sweep_kWh  : float ndarray (N_VAL_SWEEP,)           — consumption in kWh
    n_obs_u        : float ndarray (n_bins_u,)              — total obs per UTCI bin
    """
    N_VAL_SWEEP = all_mean_R.shape[1]
    reward_sum = np.zeros((n_bins_u, N_VAL_SWEEP), dtype=np.float64)
    weight_sum = np.zeros(n_bins_u, dtype=np.float64)

    for k, (i_u, i_b) in enumerate(cell_keys):
        w = float(n_obs_surface[i_u, i_b]) if n_obs_surface is not None else 1.0
        reward_sum[i_u] += all_mean_R[k] * w
        weight_sum[i_u] += w

    reward_surface = np.full((n_bins_u, N_VAL_SWEEP), np.nan)
    valid = weight_sum > 0
    reward_surface[valid] = reward_sum[valid] / weight_sum[valid, np.newaxis]

    if standardize:
        val_sweep_kWh = (val_sweep_norm * result_stats['val']['std']
                         + result_stats['val']['mean'])
    else:
        val_sweep_kWh = (val_sweep_norm
                         * (result_stats['val']['max'] - result_stats['val']['min'])
                         + result_stats['val']['min'])

    return reward_surface, val_sweep_kWh, weight_sum


def _normalize_to_range(arr, vmin, vmax):
    """Min-max normalize `arr` (ndarray or scalar, or None passthrough) against
    an explicit (vmin, vmax) range. Values outside [vmin, vmax] map outside
    [0, 1] rather than being clipped — the range is expected to already cover
    every year that will be plotted on the same axis."""
    if arr is None:
        return None
    _span = (vmax - vmin) or 1.0
    return (arr - vmin) / _span


def _pooled_range(*arrays):
    """(min, max) pooled across any number of ndarrays (None entries skipped),
    over finite values only. Returns None if nothing finite is found."""
    _finite = [a[np.isfinite(a)] for a in arrays if a is not None]
    _finite = [a for a in _finite if len(a)]
    if not _finite:
        return None
    _all = np.concatenate(_finite)
    return float(np.nanmin(_all)), float(np.nanmax(_all))


def _draw_shift_panel(ax, u_centers, bar_w, mean, baseline, x_range,
                      curve_color, curve_label, baseline_label, ylabel, title,
                      empirical_mean_kWh=None, ylim=None, se=None,
                      empirical_label_fmt='Empirical mean consumption = {:.3f} kWh/h'):
    """Draw an absolute-level consumption curve over UTCI with an optional 2021
    baseline and green/red shift bars (bar bottom = baseline, top = current
    level). Shared by the optimal-consumption panel and the empirical-consumption
    panel — per-panel differences (colour, labels, ylim, ±1.96·SE band) are passed
    as args. The green=higher / red=lower legend is shared at the figure bottom."""
    if baseline is not None:
        _diff   = mean - baseline
        _colors = ['#b06a78' if d < 0 else '#7ba07b' for d in _diff]
        ax.bar(u_centers, _diff, bottom=baseline, width=bar_w * 0.85,
               color=_colors, alpha=0.55, linewidth=0, zorder=1)
        ax.plot(u_centers, baseline, color='dimgray', lw=1.4, zorder=2,
                label=baseline_label)
    if se is not None:
        ax.fill_between(u_centers, mean - 1.96 * se, mean + 1.96 * se,
                        alpha=0.20, color=curve_color, linewidths=0, zorder=2)
    ax.plot(u_centers, mean, color=curve_color, lw=2.5, marker='o', ms=2.5,
            zorder=3, label=curve_label)
    if empirical_mean_kWh is not None:
        ax.axhline(empirical_mean_kWh, color='grey', lw=0.8, ls='--',
                   label=empirical_label_fmt.format(empirical_mean_kWh))
    ax.set_xlabel('UTCI (°C)', fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(title, fontsize=8)
    ax.set_xlim(x_range)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)


def plot_reward_utci_val(bins_u, out_path, utci_hist_data=None,
                         dpi=300, ylim_hist=None, utci_mean=None,
                         utci_hist_baseline=None, utci_mean_baseline=None,
                         hist_freq_ymax=None,
                         mean_opt_sm=None, empirical_mean_kWh=None,
                         ylim_opt=None, mean_opt_baseline=None, demo_year=None,
                         opt_level_shift=0.0,
                         emp_mean=None, emp_se=None, ylim_emp=None,
                         mean_emp_baseline=None, emp_month_span=None,
                         also_pdf=False):
    """
    Combined UTCI figure: three stacked equal-height panels, top→bottom —
      1. UTCI distribution histogram (count, or normalized-frequency shift vs
         2021 when a baseline is supplied),
      2. softmax-optimal E[e|s] vs UTCI,
      3. empirical <e> vs UTCI.

    Panels 2–3 share `_draw_shift_panel`: each draws the absolute-level curve
    plus, when a 2021 baseline array is given, green/red bars spanning
    baseline→current (green = up vs 2021, red = down). Any panel whose input is
    None is omitted; the remaining panels stay equal-height.

    Parameters
    ----------
    bins_u            : float ndarray (n_bins_u+1,)  — UTCI bin edges (°C)
    utci_hist_data    : float ndarray or None  — raw UTCI values for top histogram
    utci_hist_baseline: float ndarray or None  — 2021 raw UTCI histogram counts
                        (60 bins); switches the top panel to a normalized-frequency
                        shift-vs-2021 view
    utci_mean_baseline: float or None  — 2021 mean UTCI, marked as a grey line
    hist_freq_ymax    : float or None  — frequency-axis max, fixed by the
                        cluster's 2021 run (used as given, headroom included)
    mean_opt_sm       : float ndarray or None  — price-marginalized E[e] vs UTCI
    mean_opt_baseline : float ndarray or None  — 2021 baseline E[e] vs UTCI
    opt_level_shift   : float  — constant already added to mean_opt_sm so its
                        observation-weighted mean equals empirical_mean_kWh
                        (0 = absolute level kept). Only annotates the panel;
                        mean_opt_sm (and mean_opt_baseline) arrive already shifted.
    empirical_mean_kWh: float or None  — empirical mean (dashed reference line)
    emp_mean / emp_se : float ndarray or None  — empirical <e> mean & SE per bin
    ylim_emp          : (float, float) or None  — empirical-panel y-range
    mean_emp_baseline : float ndarray or None  — 2021 baseline <e> vs UTCI
    emp_month_span    : str or None  — appended to the empirical-panel title
    demo_year         : int or None
    also_pdf          : bool  — when out_path ends in .png, also save a sibling .pdf
    """
    from matplotlib.gridspec import GridSpec as _GridSpec

    _add_hist = utci_hist_data is not None
    _add_opt  = mean_opt_sm is not None
    _add_emp  = emp_mean is not None

    _panels = ([n for n, on in (('hist', _add_hist), ('opt', _add_opt),
                                ('emp', _add_emp)) if on])
    _n = len(_panels)

    fig = plt.figure(figsize=(9.0, 4.0 * _n))
    _gs = _GridSpec(_n, 1, figure=fig, height_ratios=[1.0] * _n, hspace=0.42)
    _axes = {name: fig.add_subplot(_gs[i, 0]) for i, name in enumerate(_panels)}
    ax_hist = _axes.get('hist')
    ax_opt  = _axes.get('opt')
    ax_emp  = _axes.get('emp')

    u_centers = 0.5 * (bins_u[:-1] + bins_u[1:])
    _bar_w    = bins_u[1] - bins_u[0]
    _x_range  = (bins_u[0], bins_u[-1])

    # ── Histogram (UTCI distribution; + shift vs 2021 for 2022/23) ───────── #
    if _add_hist:
        _hbins = np.linspace(bins_u[0], bins_u[-1], 61)
        _hcent = 0.5 * (_hbins[:-1] + _hbins[1:])
        _hw    = _hbins[1] - _hbins[0]
        _cur_cnt, _ = np.histogram(
            utci_hist_data[np.isfinite(utci_hist_data)], bins=_hbins)

        if utci_hist_baseline is not None:
            # Normalized-frequency shift vs 2021: bars span baseline→current
            # fraction-of-total per bin, so sample-size differences cancel.
            _base_cnt = np.asarray(utci_hist_baseline, dtype=float)
            _cur_tot, _base_tot = _cur_cnt.sum(), _base_cnt.sum()
            _cur_f  = _cur_cnt / _cur_tot   if _cur_tot  > 0 else _cur_cnt.astype(float)
            _base_f = _base_cnt / _base_tot if _base_tot > 0 else _base_cnt
            _hcolors = ['#b06a78' if d < 0 else '#7ba07b' for d in (_cur_f - _base_f)]
            ax_hist.bar(_hcent, _cur_f - _base_f, bottom=_base_f, width=_hw,
                        color=_hcolors, alpha=0.55, linewidth=0, zorder=1)
            ax_hist.step(_hcent, _base_f, where='mid', color='dimgray', lw=1.2,
                         zorder=2, label='2021 baseline')
            ax_hist.step(_hcent, _cur_f, where='mid', color='steelblue', lw=1.6,
                         zorder=3)
            ax_hist.set_ylabel('Frequency', fontsize=8)
            if hist_freq_ymax is not None:
                # Already carries the caller's headroom over the 2021 run.
                ax_hist.set_ylim(0, hist_freq_ymax)
            ax_hist.legend(fontsize=6, loc='upper right')
        else:
            ax_hist.bar(_hcent, _cur_cnt, width=_hw, color='steelblue',
                        alpha=0.7, linewidth=0)
            ax_hist.set_ylabel('Count', fontsize=8)
            if ylim_hist is not None:
                ax_hist.set_ylim(ylim_hist)

        ax_hist.set_xlim(bins_u[0], bins_u[-1])
        if utci_mean is not None:
            ax_hist.axvline(utci_mean, color='darkblue', lw=1.4, ls='--')
            ax_hist.text(utci_mean, ax_hist.get_ylim()[1] * 0.97,
                         rf' $\overline{{\mathrm{{UTCI}}}}$={utci_mean:.1f}°C',
                         color='darkblue', fontsize=11, fontweight='bold',
                         va='top', ha='left')
        if utci_mean_baseline is not None:
            ax_hist.axvline(utci_mean_baseline, color='dimgray', lw=1.0, ls='--')
            ax_hist.text(utci_mean_baseline, ax_hist.get_ylim()[1] * 0.80,
                         f'2021={utci_mean_baseline:.1f}°C ', color='dimgray',
                         fontsize=8, va='top', ha='right')
        ax_hist.set_xlabel('UTCI (°C)', fontsize=8)
        ax_hist.set_title('UTCI frequency — all PODs, all hours', fontsize=8)
        ax_hist.tick_params(labelsize=7)

    # ── Softmax-optimal consumption vs UTCI (+ shift vs 2021 baseline), ──── #
    # in kWh/h, already level-shifted onto the empirical mean, on a fixed
    # [0, 1] kWh/h axis (ylim_opt overrides it).
    if _add_opt:
        _opt_range = ylim_opt or (0.0, 1.0)
        _opt_title = ('Mean softmax-optimal consumption vs UTCI '
                      '(τ_calib, price-weighted, daytime)')
        if opt_level_shift:
            _opt_title += (f'\n[level-shifted {opt_level_shift:+.3f} '
                           'kWh/h onto the empirical mean]')
        _draw_shift_panel(
            ax_opt, u_centers, _bar_w, np.asarray(mean_opt_sm, dtype=float),
            (None if mean_opt_baseline is None
             else np.asarray(mean_opt_baseline, dtype=float)), _x_range,
            curve_color='#4B0082', curve_label='Optimal consumption',
            baseline_label='consumption 2021 baseline',
            ylabel='Mean consumption (kWh/h)',
            title=_opt_title,
            empirical_mean_kWh=empirical_mean_kWh, ylim=_opt_range, se=None,
        )

    # ── Empirical consumption vs UTCI (+ shift vs 2021 baseline) ──────────── #
    if _add_emp:
        _emp_title = 'Empirical consumption vs UTCI [daytime]'
        if emp_month_span:
            _emp_title = f'{_emp_title} — {emp_month_span}'
        _draw_shift_panel(
            ax_emp, u_centers, _bar_w, emp_mean, mean_emp_baseline, _x_range,
            curve_color='darkorange', curve_label='Empirical consumption',
            baseline_label='consumption 2021 baseline', ylabel='Mean consumption (kWh/h)',
            title=_emp_title, empirical_mean_kWh=empirical_mean_kWh,
            ylim=ylim_emp, se=emp_se,
        )

    # Single shared green=higher / red=lower legend along the figure bottom,
    # instead of repeating it in every panel.
    _has_shift = any(b is not None for b in
                     (mean_opt_baseline, mean_emp_baseline, utci_hist_baseline))
    plt.tight_layout(rect=[0, 0.035, 1, 1])
    if _has_shift:
        from matplotlib.patches import Patch as _Patch
        _yr = f'{demo_year} ' if demo_year else ''
        fig.legend(
            handles=[_Patch(facecolor='#7ba07b', alpha=0.55, label=f'{_yr}higher than 2021'),
                     _Patch(facecolor='#b06a78', alpha=0.55, label=f'{_yr}lower than 2021')],
            loc='lower center', ncol=2, frameon=False, fontsize=9,
            bbox_to_anchor=(0.5, 0.005),
        )
    plt.savefig(out_path, dpi=dpi)
    if also_pdf and out_path.lower().endswith(".png"):
        plt.savefig(out_path[:-4] + ".pdf")
        print(f"  Saved: {out_path[:-4] + '.pdf'}")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_empirical_utci_val(emp_mean, emp_se, bins_u,
                            title, out_path,
                            empirical_mean_kWh=None,
                            ylim_emp=None, mean_emp_diff=None,
                            demo_year=None, month_span=None, dpi=300,
                            mean_emp_baseline=None):
    """
    Purely empirical mean(<e>) vs UTCI line plot (no model in the path),
    with ±1.96 SE shading. When a 2021 baseline curve is supplied, the shift
    vs 2021 is overlaid on the absolute level: the grey baseline curve plus
    green/red bars spanning baseline→current (green = up vs 2021, red = down).

    Standalone diagnostic counterpart to the softmax-optimal panel produced
    by plot_reward_utci_val — same UTCI bin grid, different colour, so the
    two figures can be compared side-by-side year over year.
    """
    from matplotlib.gridspec import GridSpec as _GridSpec

    _add_base = mean_emp_baseline is not None

    _h_ratios, _fig_h = [1.0], 5.5

    fig = plt.figure(figsize=(9.0, _fig_h))
    _gs = _GridSpec(len(_h_ratios), 1, figure=fig,
                    height_ratios=_h_ratios, hspace=0.42)
    ax_main = fig.add_subplot(_gs[0, 0])

    u_centers = 0.5 * (bins_u[:-1] + bins_u[1:])

    _main_title = title
    if month_span:
        _main_title = f"{title} — {month_span}"

    _handles = []
    if _add_base:
        from matplotlib.patches import Patch as _Patch
        _bar_w  = bins_u[1] - bins_u[0]
        _diff   = emp_mean - mean_emp_baseline
        _colors = ['#b06a78' if d < 0 else '#7ba07b' for d in _diff]
        ax_main.bar(u_centers, _diff, bottom=mean_emp_baseline,
                    width=_bar_w * 0.85, color=_colors, alpha=0.55,
                    linewidth=0, zorder=1)
        ax_main.plot(u_centers, mean_emp_baseline, color='dimgray', lw=1.4,
                     zorder=2, label='<e> 2021 baseline')
        _yr_lbl  = str(demo_year) if demo_year else 'this year'
        _handles = [_Patch(facecolor='#7ba07b', alpha=0.55,
                           label=f'↑ vs 2021 ({_yr_lbl})'),
                    _Patch(facecolor='#b06a78', alpha=0.55,
                           label=f'↓ vs 2021 ({_yr_lbl})')]

    ax_main.plot(u_centers, emp_mean, color='darkorange', lw=2.5,
                 marker='o', ms=2.5, zorder=3, label='Empirical <e>')
    ax_main.fill_between(u_centers,
                         emp_mean - 1.96 * emp_se,
                         emp_mean + 1.96 * emp_se,
                         alpha=0.20, color='darkorange', linewidths=0, zorder=2)
    if empirical_mean_kWh is not None:
        ax_main.axhline(empirical_mean_kWh, color='grey', lw=0.8, ls='--',
                        label=f'Empirical mean {empirical_mean_kWh:.3f} kWh/h')
    ax_main.set_xlabel('UTCI (°C)')
    ax_main.set_ylabel('Mean <e> (kWh/h)')
    ax_main.set_title(_main_title, fontsize=9)
    ax_main.set_xlim(bins_u[0], bins_u[-1])
    if ylim_emp is not None:
        ax_main.set_ylim(ylim_emp)
    _existing = ax_main.get_legend_handles_labels()[0]
    ax_main.legend(handles=_existing + _handles, fontsize=7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()
    print(f"  Saved: {out_path}")


def process_state(s, var_1, var_2, result_stats, d_to_samp,
                  model, standardize, n_samples, has_context_encoder,
                  utci_shift=0.0):
    bound_1, bound_2 = s[0], s[1]
    # Denormalise d_to_samp columns back to original space so the comparison
    # with bound_1/bound_2 (always original-space values from original_bounds)
    # is direct and unambiguous.
    if standardize:
        d_var1 = d_to_samp[var_1] * result_stats[var_1]['std'] + result_stats[var_1]['mean']
        d_var2 = d_to_samp[var_2] * result_stats[var_2]['std'] + result_stats[var_2]['mean']
    else:
        d_var1 = d_to_samp[var_1] * (result_stats[var_1]['max'] - result_stats[var_1]['min']) + result_stats[var_1]['min']
        d_var2 = d_to_samp[var_2] * (result_stats[var_2]['max'] - result_stats[var_2]['min']) + result_stats[var_2]['min']
    mask_1  = d_var1.between(bound_1[0], bound_1[1], inclusive='both')
    mask_2  = d_var2.between(bound_2[0], bound_2[1], inclusive='both')
    mask    = mask_1 & mask_2
    indexes = np.where(mask)[0]
    if not getattr(process_state, '_dbg', False):
        process_state._dbg = True
        print(f"[DBG] standardize={standardize}")
        print(f"[DBG] d_to_samp['{var_1}'] raw  : {d_to_samp[var_1].min():.4f} .. {d_to_samp[var_1].max():.4f}")
        print(f"[DBG] d_var1 (denorm)            : {d_var1.min():.4f} .. {d_var1.max():.4f}")
        print(f"[DBG] bound_1 (first cell)        : {bound_1}")
        print(f"[DBG] result_stats['{var_1}']     : {result_stats[var_1]}")
        print(f"[DBG] d_to_samp['{var_2}'] raw  : {d_to_samp[var_2].min():.4f} .. {d_to_samp[var_2].max():.4f}")
        print(f"[DBG] d_var2 (denorm)            : {d_var2.min():.4f} .. {d_var2.max():.4f}")
        print(f"[DBG] bound_2 (first cell)        : {bound_2}")
        print(f"[DBG] result_stats['{var_2}']     : {result_stats[var_2]}")
        print(f"Non null indexes: {len(indexes)}")
    if len(indexes) > n_samples:
        indexes = np.random.choice(indexes, size=n_samples, replace=False)
    samp_accum = []
    if utci_shift != 0.0:
        _utci_col_idx = list(d_to_samp.columns).index('UTCI')
        if standardize:
            _utci_shift_norm = utci_shift / result_stats['UTCI']['std']
        else:
            _utci_shift_norm = utci_shift / (result_stats['UTCI']['max'] - result_stats['UTCI']['min'])
    for samp in d_to_samp.iloc[indexes].to_numpy():
        state_tensor  = torch.tensor(samp, dtype=torch.float32).view(1, -1)
        if utci_shift != 0.0:
            state_tensor = state_tensor.clone()
            state_tensor[0, _utci_col_idx] += _utci_shift_norm
        action_tensor = torch.tensor(0,    dtype=torch.float32).view(1, -1)
        done_tensor   = torch.tensor(False, dtype=torch.float32).view(1, 1)
        if has_context_encoder:
            n_dyn = model.n_dynamic_features
            obs_dyn = state_tensor[:, :n_dyn]
            obs_ctx = state_tensor[:, n_dyn:]
            z = model.context_encoder(obs_ctx)
            encoded_state = torch.cat([obs_dyn, z], dim=1)
            with torch.no_grad():
                rw = model.base.base(encoded_state, action_tensor, encoded_state, done_tensor).item()
        else:
            with torch.no_grad():
                rw = model.base(state_tensor, action_tensor, state_tensor, done_tensor).item()
        samp_accum.append(rw)
    if len(samp_accum) == 0:
        reward_val = np.nan
    else:
        reward_val = np.nanmean(samp_accum)
    return [float(reward_val), (bound_1[0] + bound_1[1]) / 2, (bound_2[0] + bound_2[1]) / 2]
