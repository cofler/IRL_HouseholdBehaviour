# -*- coding: utf-8 -*-
"""
Created on Tue May 27 15:30:38 2025

@author: utente
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_distances
from matplotlib.gridspec import GridSpec
from sklearn.decomposition import KernelPCA
from matplotlib.patches import Patch
import math


def detect_ac_ownership(t_merged, utci_col='UTCI', val_col='val', pod_col='pod',
                        time_col='time', spt_range=(10, 32), spt_step=1.0,
                        min_obs_per_side=10):
    """
    Classify pods as having AC via segmented linear regression on daily consumption vs UTCI.

    Methodology: Chen et al. (2019), Environ. Res. Lett. 14, 094004.
    A two-piece linear fit is found by minimising total RSS over candidate stationary
    point temperatures (SPT). AC classification requires:
      (1) slope_right > 0  (consumption rises above SPT)
      (2) slope_left + slope_right > 0  (cooling signal dominates over any heating effect)
      (3) mean(cons | SPT ≤ UTCI < SPT+5) > mean(cons | SPT-5 ≤ UTCI < SPT)
          (actual consumption is higher just above the SPT than just below it)

    In the Italian context, slope_left may be negative for households with electric heating
    (consumption rises as UTCI falls). Criterion (2) ensures the AC cooling signal clearly
    dominates any such heating effect, avoiding false positives. Criterion (3) adds a
    local bracket check so that a well-fitting regression that lacks a real consumption
    uptick around the SPT is rejected.

    Parameters
    ----------
    t_merged : pd.DataFrame
        4-hourly data; must contain pod_col, time_col, val_col, utci_col.
    spt_range : tuple of float
        (min, max) UTCI in degrees C to search for the stationary point.
    spt_step : float
        Grid step for SPT search in degrees C.
    min_obs_per_side : int
        Minimum daily observations required on each side of each SPT candidate.
        Pods without a valid SPT (insufficient data) receive has_ac = "false".

    Returns
    -------
    pd.DataFrame indexed by pod with columns:
        has_ac         : str   "true" / "false"
        ac_spt         : float SPT in degrees C UTCI (NaN if undetermined)
        ac_slope_right : float OLS slope above SPT (NaN if undetermined)
        ac_slope_left  : float OLS slope below SPT (NaN if undetermined)
    """
    import pandas as pd
    from scipy import stats

    df = t_merged.reset_index() if hasattr(t_merged.index, 'levels') else t_merged.copy()
    df['_date'] = pd.to_datetime(df[time_col]).dt.normalize()

    daily = (df.groupby([pod_col, '_date'])
               .agg(daily_cons=(val_col, 'sum'), daily_utci=(utci_col, 'mean'))
               .reset_index()
               .dropna(subset=['daily_cons', 'daily_utci']))

    candidates = np.arange(spt_range[0], spt_range[1] + spt_step / 2, spt_step)
    records = []

    for pod, grp in daily.groupby(pod_col):
        u = grp['daily_utci'].values
        c = grp['daily_cons'].values
        best_rss, best_spt, best_sl, best_sr = np.inf, np.nan, np.nan, np.nan

        for spt in candidates:
            left = u < spt
            right = ~left
            if left.sum() < min_obs_per_side or right.sum() < min_obs_per_side:
                continue
            sl, il, *_ = stats.linregress(u[left],  c[left])
            sr, ir, *_ = stats.linregress(u[right], c[right])
            rss = (np.sum((c[left]  - (il + sl * u[left]))  ** 2) +
                   np.sum((c[right] - (ir + sr * u[right])) ** 2))
            if rss < best_rss:
                best_rss, best_spt, best_sl, best_sr = rss, spt, sl, sr

        if np.isnan(best_spt):
            has_ac = "false"
        else:
            below = c[(u >= best_spt - 5) & (u < best_spt)]
            above = c[(u >= best_spt) & (u < best_spt + 5)]
            if len(below) >= 5 and len(above) >= 5:
                bracket_ok = above.mean() > below.mean()
            else:
                bracket_ok = True  # insufficient data near SPT — don't penalise
            has_ac = ("true" if (best_sr > 0) and (best_sl + best_sr > 0)
                      and bracket_ok else "false")

        records.append({pod_col: pod, 'has_ac': has_ac,
                        'ac_spt': best_spt, 'ac_slope_right': best_sr, 'ac_slope_left': best_sl})

    return pd.DataFrame(records).set_index(pod_col)


def discard_outlier_samples(mts_representations, cluster_labels, discard_percentage=0.1):
    """
    Discard a percentage of samples that are farthest from their cluster centers
    using cosine distance.
    
    Parameters:
    - mts_representations: your feature representations
    - cluster_labels: cluster assignments from fcluster
    - discard_percentage: percentage of samples to discard from each cluster (0.0 to 1.0)
    
    Returns:
    - keep_indices: indices of samples to keep
    - discard_indices: indices of samples to discard
    - cluster_centers: computed cluster centers
    """
    
    unique_clusters = np.unique(cluster_labels)
    
    # Calculate cluster centers (centroids)
    cluster_centers = {}
    for cluster_id in unique_clusters:
        cluster_mask = cluster_labels == cluster_id
        cluster_samples = mts_representations[cluster_mask]
        # Use mean as centroid for cosine distance
        cluster_centers[cluster_id] = np.mean(cluster_samples, axis=0)
    
    # Calculate distance from each sample to its cluster center for each cluster
    keep_indices = []
    discard_indices = []
    
    for cluster_id in unique_clusters:
        cluster_mask = cluster_labels == cluster_id
        cluster_sample_indices = np.where(cluster_mask)[0]
        cluster_samples = mts_representations[cluster_mask]
        center = cluster_centers[cluster_id]
        
        # Calculate distances for this cluster
        sample_distances = []
        for local_idx, global_idx in enumerate(cluster_sample_indices):
            sample = cluster_samples[local_idx]
            distance = cosine_distances([sample], [center])[0, 0]
            sample_distances.append((global_idx, distance))
        
        # Sort by distance (descending - farthest first)
        sample_distances.sort(key=lambda x: x[1], reverse=True)
        
        # Calculate how many to discard from this cluster
        n_cluster_samples = len(sample_distances)
        n_discard_cluster = int(n_cluster_samples * discard_percentage)
        
        # Get indices to discard and keep for this cluster
        cluster_discard_indices = [item[0] for item in sample_distances[:n_discard_cluster]]
        cluster_keep_indices = [item[0] for item in sample_distances[n_discard_cluster:]]
        
        discard_indices.extend(cluster_discard_indices)
        keep_indices.extend(cluster_keep_indices)
    
    return keep_indices, discard_indices, cluster_centers


def plot_distance_distribution(mts_representations, cluster_labels, cluster_centers, discard_percentage):
    """Plot histogram of distances to cluster centers"""
    distances = []
    for i, sample in enumerate(mts_representations):
        cluster_id = cluster_labels[i]
        center = cluster_centers[cluster_id]
        distance = cosine_distances([sample], [center])[0, 0]
        distances.append(distance)
    
    plt.figure(figsize=(10, 6))
    plt.hist(distances, bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(np.percentile(distances, (1-discard_percentage)*100), 
                color='red', linestyle='--', 
                label=f'{discard_percentage*100:.1f}% threshold')
    plt.xlabel('Cosine Distance to Cluster Center')
    plt.ylabel('Frequency')
    plt.title('Distribution of Distances to Cluster Centers')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("plots/cluster_centers_distance_distr.pdf", dpi=300, bbox_inches='tight')
    
    
def plot_clusters(filtered_t1, unique_clusters, clust, colors, args_period):
    import pandas as pd

    # ── Extract timestamps and build day-grouping ──────────────────────────────
    timestamps = pd.DatetimeIndex(filtered_t1.columns.get_level_values(1).unique())
    n_timesteps = len(timestamps)
    n_timesteps_2 = filtered_t1.shape[1] - n_timesteps  # electricity timesteps (may differ from UTCI)

    day_to_indices = {}
    for i, ts in enumerate(timestamps):
        day = ts.normalize()
        day_to_indices.setdefault(day, []).append(i)
    unique_dates = sorted(day_to_indices.keys())
    n_days = len(unique_dates)

    # Tick positions: every 7 days from start (no last-day label)
    tick_day_nums = list(range(0, n_days, 7))
    # Sub-daily x-axis: first index of each tick day
    tick_pos_sub   = [day_to_indices[unique_dates[d]][0] for d in tick_day_nums]
    # Daily x-axis: day indices directly
    tick_pos_daily = tick_day_nums
    tick_labels    = [unique_dates[d].strftime('%b %d') for d in tick_day_nums]

    # Day midpoints on sub-daily scale (for UTCI overlay on shared x-axis)
    day_midpoints = [float(np.mean(day_to_indices[d])) for d in unique_dates]

    # Time-of-day labels for average daily profile (slots from first day)
    first_day_slots = day_to_indices[unique_dates[0]]
    tod_labels = [timestamps[j].strftime('%H:%M') for j in first_day_slots]
    x_daily = np.arange(len(first_day_slots))

    n_clusters = len(unique_clusters)
    print(f"Visualizing {n_clusters} clusters")
    total_samples = len(clust)
    time_points_2 = np.arange(n_timesteps_2)

    # Pass 1: pre-compute per-cluster stats so we can derive global y-limits
    cluster_data = []
    for i, cluster_id in enumerate(unique_clusters):
        if math.prod(colors[i][0:3] == [0, 0, 0]) == 1:
            cluster_data.append(None)
            continue

        cluster_indices = np.where(clust == cluster_id)[0]
        cluster_size    = len(cluster_indices)
        percentage      = (cluster_size / total_samples) * 100

        cs  = filtered_t1.iloc[cluster_indices].to_numpy()
        cs1 = cs[:, :n_timesteps]
        cs2 = cs[:, n_timesteps:]

        mean1 = np.mean(cs1, axis=0);  std1 = np.std(cs1, axis=0)
        mean2 = np.mean(cs2, axis=0);  std2 = np.std(cs2, axis=0)

        utci_daily  = np.array([np.mean(mean1[day_to_indices[d]]) for d in unique_dates])
        mean_by_day = np.array([mean2[day_to_indices[d]] for d in unique_dates])

        cluster_data.append({
            'cluster_id': cluster_id, 'i': i,
            'cluster_indices': cluster_indices,
            'cluster_size': cluster_size, 'percentage': percentage,
            'magnitude': np.mean(mean1),
            'cs2': cs2,
            'mean1': mean1, 'std1': std1,
            'mean2': mean2, 'std2': std2,
            'utci_daily': utci_daily,
            'daily_mean': mean_by_day.mean(axis=0),
            'daily_std':  mean_by_day.std(axis=0),
        })

    # Global y-axis limits for consistent individual plots
    valid = [d for d in cluster_data if d is not None]
    g_utci_lo   = min(d['utci_daily'].min() for d in valid)
    g_utci_hi   = max(d['utci_daily'].max() for d in valid)
    g_val_hi    = max((d['mean2'] + d['std2']).max() for d in valid)
    utci_pad    = (g_utci_hi - g_utci_lo) * 0.10
    g_utci_ylim = (g_utci_lo - utci_pad, g_utci_hi + utci_pad)
    g_val_ylim  = (0, g_val_hi * 1.10)

    # Pass 2: plotting
    fig = plt.figure(figsize=(15, 4 * n_clusters))
    gs  = GridSpec(n_clusters, 1, figure=fig)

    all_mean_series     = []
    all_std_series      = []
    cluster_sizes       = []
    cluster_percentages = []
    cluster_info        = []

    for i, d in enumerate(cluster_data):
        if d is None:
            all_mean_series.append((None, None, None))
            all_std_series.append((None, None))
            cluster_sizes.append(0)
            cluster_percentages.append(0.0)
            continue

        cluster_id   = d['cluster_id']
        cluster_size = d['cluster_size']
        percentage   = d['percentage']
        mean1, std1  = d['mean1'], d['std1']
        mean2, std2  = d['mean2'], d['std2']
        utci_daily   = d['utci_daily']
        daily_mean   = d['daily_mean']
        daily_std    = d['daily_std']
        cs2          = d['cs2']

        cluster_sizes.append(cluster_size)
        cluster_percentages.append(percentage)
        all_mean_series.append((mean1, mean2, utci_daily))
        all_std_series.append((std1, std2))
        cluster_info.append({
            'cluster_id': cluster_id, 'cluster_size': cluster_size,
            'percentage': percentage, 'magnitude': d['magnitude'],
            'cluster_series': filtered_t1.iloc[d['cluster_indices']],
        })

        color2 = (0.545, 0, 0, 1) if math.prod(colors[i] == (1, 0, 0, 1)) == 1 else (0, 0, 0.545, 1)

        # Stacked figure subplot
        ax1 = fig.add_subplot(gs[i, 0])
        ax2 = ax1.twinx()

        for ts in cs2:
            ax2.plot(time_points_2, ts, color='lightcoral', alpha=0.15, linewidth=0.5)
        ax1.plot(day_midpoints, utci_daily, color='green', linewidth=2.5,
                 label='UTCI (Daily Mean)', zorder=10)
        ax2.plot(time_points_2, mean2, color=color2, linewidth=2.5,
                 label='Electricity consumption (Mean)', linestyle='--', zorder=10)
        ax2.fill_between(time_points_2, mean2 - std2, mean2 + std2,
                         color=color2, alpha=0.15, label='Electricity consumption (±1σ)')
        ax2.set_ylim(bottom=0)
        ax1.set_title(f'Cluster {cluster_id} (n={cluster_size}, {percentage:.1f}%)',
                      fontsize=14, fontweight='bold')
        ax1.set_xlabel('Time', fontsize=12)
        ax1.set_ylabel('UTCI', fontsize=12, color='green')
        ax2.set_ylabel('Electricity consumption', fontsize=12, color=color2)
        ax1.tick_params(axis='y', labelcolor='green')
        ax2.tick_params(axis='y', labelcolor=color2)
        ax1.set_xticks(tick_pos_sub)
        ax1.set_xticklabels(tick_labels, rotation=45, ha='right')
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
        ax1.grid(True, linestyle='--', alpha=0.4)

        # Individual figure: time-series (left) + avg daily profile (right)
        fig_ind = plt.figure(figsize=(18, 5))
        gs_ind  = GridSpec(1, 2, figure=fig_ind, width_ratios=[2, 1], wspace=0.35)
        ax1_ind = fig_ind.add_subplot(gs_ind[0, 0])
        ax2_ind = ax1_ind.twinx()
        ax_dp   = fig_ind.add_subplot(gs_ind[0, 1])

        # Time-series panel with global y-limits
        ax1_ind.plot(day_midpoints, utci_daily, color='green', linewidth=2.5,
                     label='UTCI (Daily Mean)', zorder=10)
        ax2_ind.plot(time_points_2, mean2, color=color2, linewidth=2.5,
                     label='Electricity consumption (Mean)', linestyle='--', zorder=10)
        ax2_ind.fill_between(time_points_2, mean2 - std2, mean2 + std2,
                             color=color2, alpha=0.15, label='Electricity consumption (±1σ)')
        ax1_ind.set_ylim(g_utci_ylim)
        ax2_ind.set_ylim(g_val_ylim)
        ax1_ind.set_title(f'Cluster {cluster_id} (n={cluster_size}, {percentage:.1f}%)',
                          fontsize=14, fontweight='bold')
        ax1_ind.set_xlabel('Time', fontsize=12)
        ax1_ind.set_ylabel('UTCI', fontsize=12, color='green')
        ax2_ind.set_ylabel('Electricity consumption', fontsize=12, color=color2)
        ax1_ind.tick_params(axis='y', labelcolor='green')
        ax2_ind.tick_params(axis='y', labelcolor=color2)
        ax1_ind.set_xticks(tick_pos_sub)
        ax1_ind.set_xticklabels(tick_labels, rotation=45, ha='right')
        lines1_ind, labels1_ind = ax1_ind.get_legend_handles_labels()
        lines2_ind, labels2_ind = ax2_ind.get_legend_handles_labels()
        ax1_ind.legend(lines1_ind + lines2_ind, labels1_ind + labels2_ind,
                       loc='upper left', fontsize=10)
        ax1_ind.grid(True, linestyle='--', alpha=0.4)

        # Average daily profile panel (same electricity scale)
        ax_dp.plot(x_daily, daily_mean, color=color2, linewidth=2.5,
                   label='Avg daily profile')
        ax_dp.fill_between(x_daily, daily_mean - daily_std, daily_mean + daily_std,
                           color=color2, alpha=0.20, label='±1σ across days')
        ax_dp.set_ylim(g_val_ylim)
        ax_dp.set_xticks(x_daily)
        ax_dp.set_xticklabels(tod_labels, rotation=45, ha='right', fontsize=9)
        ax_dp.set_title(f'Avg daily profile — Cluster {cluster_id}',
                        fontsize=14, fontweight='bold')
        ax_dp.set_xlabel('Time of day', fontsize=12)
        ax_dp.set_ylabel('Electricity consumption', fontsize=12, color=color2)
        ax_dp.tick_params(axis='y', labelcolor=color2)
        ax_dp.legend(loc='upper left', fontsize=10)
        ax_dp.grid(True, linestyle='--', alpha=0.4)

        plt.tight_layout()
        plt.savefig(f"plots/cluster_{cluster_id}_individual_{args_period}.pdf", dpi=300, bbox_inches='tight')
        plt.close(fig_ind)

    plt.tight_layout()
    plt.savefig(f"plots/cluster_visualization_individual_{args_period}.pdf", dpi=300, bbox_inches='tight')

    # ── Combined plot (all clusters, two subplots) ─────────────────────────────
    fig_combined, (ax1_comb, ax2_comb) = plt.subplots(2, 1, figsize=(15, 10))

    for idx, cluster_id in enumerate(unique_clusters):
        if math.prod(colors[idx][0:3] == [0, 0, 0]) == 1:
            continue

        mean_series_1, mean_series_2, utci_daily = all_mean_series[idx]
        std_series_1, std_series_2 = all_std_series[idx]
        if mean_series_1 is None:
            continue
        time_points = np.arange(len(mean_series_2))

        # UTCI: daily averages only
        ax1_comb.plot(list(range(n_days)), utci_daily, color=colors[idx], linewidth=2.5,
                      label=f'Cluster {cluster_id} ({cluster_percentages[idx]:.1f}%)')

        # Electricity consumption: mean ± std
        ax2_comb.plot(time_points, mean_series_2, color=colors[idx], linewidth=2.5,
                      label=f'Cluster {cluster_id} ({cluster_percentages[idx]:.1f}%)')
        ax2_comb.fill_between(time_points,
                              mean_series_2 - std_series_2,
                              mean_series_2 + std_series_2,
                              color=colors[idx], alpha=0.15)

    # Format UTCI plot
    ax1_comb.set_title('UTCI', fontsize=16, fontweight='bold')
    ax1_comb.set_xlabel('Time', fontsize=12)
    ax1_comb.set_ylabel('UTCI', fontsize=12)
    ax1_comb.set_xticks(tick_pos_daily)
    ax1_comb.set_xticklabels(tick_labels, rotation=45, ha='right')
    ax1_comb.set_xlim(0, n_days - 1)
    ax1_comb.grid(True, linestyle='--', alpha=0.4)

    # Format Electricity consumption plot
    # Compute tick positions proportional to the top (daily) plot so labels align
    tick_pos_sub_comb = [int(round(d * (n_timesteps_2 - 1) / max(n_days - 1, 1))) for d in tick_day_nums]
    ax2_comb.set_title('Electricity consumption', fontsize=16, fontweight='bold')
    ax2_comb.set_xlabel('Time', fontsize=12)
    ax2_comb.set_ylabel('Electricity consumption', fontsize=12)
    ax2_comb.set_xticks(tick_pos_sub_comb)
    ax2_comb.set_xticklabels(tick_labels, rotation=45, ha='right')
    ax2_comb.set_xlim(0, n_timesteps_2 - 1)
    ax2_comb.set_ylim(bottom=0)
    ax2_comb.grid(True, linestyle='--', alpha=0.4)

    # Single shared legend placed to the right of both subplots
    handles, labels = ax1_comb.get_legend_handles_labels()
    fig_combined.legend(handles, labels, loc='center right', fontsize=13,
                        bbox_to_anchor=(1.13, 0.5))

    plt.tight_layout()
    plt.savefig(f"plots/cluster_visualization_combined_{args_period}.pdf", dpi=300, bbox_inches='tight')

def plot_kpca_with_outliers(similarity_matrix, mts_representations, clust, color_list, above_threshold_color, 
                            discard_percentage=0.15, figsize=(10, 8), save_path=None):
    """
    Plot Kernel PCA embeddings with outlier identification.
    
    Parameters:
    -----------
    similarity_matrix : array-like
        Precomputed similarity matrix for Kernel PCA
    mts_representations : array-like
        Original data representations for outlier detection
    clust : array-like
        Cluster assignments for each sample
    dn : dict
        Dictionary containing dendrogram information with 'color_list'
    above_threshold_color : str
        Color for clusters above threshold
    discard_percentage : float, default=0.15
        Percentage of samples to discard as outliers (0.0 to 1.0)
    figsize : tuple, default=(10, 8)
        Figure size as (width, height)
    save_path : str, optional
        Path to save the plot. If None, plot is not saved.
    
    Returns:
    --------
    tuple
        (keep_indices, discard_indices, filtered_representations, filtered_clusters)
    """
    
    # Perform Kernel PCA
    kpca = KernelPCA(n_components=2, kernel='precomputed')
    embeddings_pca = kpca.fit_transform(similarity_matrix)

    # Get outlier information
    keep_indices, discard_indices, cluster_centers = discard_outlier_samples(mts_representations, clust, discard_percentage)

    # Print statistics
    print(f"Total samples: {len(mts_representations)}")
    print(f"Samples to discard: {len(discard_indices)} ({discard_percentage*100:.1f}%)")
    print(f"Samples to keep: {len(keep_indices)}")

    colors = []
    for cluster_id in clust:
        colors.append(color_list[cluster_id - 1])
        if cluster_id - 1 >= len(color_list) or cluster_id - 1 < 0:
            colors.append(above_threshold_color)
        elif math.prod(color_list[1][0:3] == above_threshold_color[0:3]) == 1:
            colors.append(above_threshold_color)
        else:
            colors.append(color_list[cluster_id - 1])
    # Create the scatter plot
    plt.figure(figsize=figsize)

    # Plot kept points with full opacity
    kept_embeddings = embeddings_pca[keep_indices]
    kept_colors = [colors[i] for i in keep_indices]
    plt.scatter(kept_embeddings[:,0], kept_embeddings[:,1], 
                                c=kept_colors, s=15, alpha=1.0, edgecolors='none')
    
    # Plot discarded points with reduced opacity
    if len(discard_indices) > 0:
        discarded_embeddings = embeddings_pca[discard_indices]
        discarded_colors = [colors[i] for i in discard_indices]
        plt.scatter(discarded_embeddings[:,0], discarded_embeddings[:,1], 
                                        c=discarded_colors, s=15, alpha=0.3, 
                                        edgecolors='black', linewidth=0.5)
    
    # Create cluster legend
    legend_elements_pca = []
    unique_clusters = np.unique(clust)
    for cl_n_i in unique_clusters:
        legend_elements_pca.append(Patch(facecolor=color_list[cl_n_i-1], label=f'Cluster {cl_n_i}'))

    # Create transparency legend
    from matplotlib.lines import Line2D
    transparency_legend = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=8, 
                alpha=1.0, label='Kept points'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=8, 
                alpha=0.3, markeredgecolor='black', markeredgewidth=0.5, label='Discarded outliers')
    ]

    # Add both legends
    first_legend = plt.legend(handles=legend_elements_pca, loc='upper right', 
                                fontsize=10, title='Clusters')
    plt.gca().add_artist(first_legend)
    plt.legend(handles=transparency_legend, loc='lower right', 
                fontsize=10, title='Point Status')

    # Formatting
    plt.title("Kernel PCA Embeddings with Outlier Identification", fontsize=14)
    plt.xlabel("First Principal Component", fontsize=12)
    plt.ylabel("Second Principal Component", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Save plot if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()

    # Print detailed outlier statistics
    print("\nOutliers per cluster:")
    for cluster_id in unique_clusters:
        cluster_indices = np.where(clust == cluster_id)[0]
        outliers_in_cluster = len([i for i in discard_indices if i in cluster_indices])
        total_in_cluster = len(cluster_indices)
        percentage = (outliers_in_cluster / total_in_cluster) * 100 if total_in_cluster > 0 else 0
        print(f"Cluster {cluster_id}: {outliers_in_cluster}/{total_in_cluster} outliers removed ({percentage:.1f}%)")

    return keep_indices, cluster_centers