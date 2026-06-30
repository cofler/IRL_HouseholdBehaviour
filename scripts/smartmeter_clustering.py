# -*- coding: utf-8 -*-
"""
Smart-meter preprocessing and clustering.

Reads monthly smart-meter consumption (from per-month preproc CSVs), merges
pricing and household context variables, computes UTCI thermal-comfort features,
and clusters household consumption dynamics with a reservoir-computing
representation followed by hierarchical clustering.

The period to process is selected with --period and may be a single month or an
inclusive month range, so one script covers the single-month, summer (3-month)
and annual (12-month) use cases:
    --period 202107            single month
    --period 202106_202108     summer window
    --period 202101_202112     full year

Cache strategy:
  - Reuses per-month preproc CSVs (data/preproc_YYYYMM.csv) when present.
  - The combined UTCI cache (data/UTCI_<period>_cache.pkl) is bootstrapped from
    per-month caches where available, loading netCDF only for uncached months.
  - All checkpoint and output files are keyed by the period string, so runs for
    different periods never overwrite each other.
"""

from clustering_utils import plot_clusters
import glob
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
import numpy as np
from reservoir_computing.modules import RC_model
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from tqdm import tqdm
import os
import pickle
import argparse
import gc
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler
from cluster_map import cluster_map, cluster_map_province
from context_variable_maps import plot_context_maps_from_pods
import sys
import holidays
sys.path.append('..')
from context_variables_preprocessing import context_variables_preprocessing


# ============================================================================
# CONFIGURATION
# ============================================================================

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('-p', '--period', type=str, default="202107",
                    help="month 'YYYYMM' (e.g. 202107) or inclusive range "
                         "'YYYYMM_YYYYMM' (e.g. 202106_202108 for summer, "
                         "202101_202112 for a full year)")
parser.add_argument('-c', '--clustering', help='run hierarchical clustering',
                    type=lambda x: x.lower() in ('true', '1', 'yes'), default=True, required=False)
parser.add_argument('-r', '--reference-period', help='reference period for cluster assignments '
                    '(e.g. 202206_202208); defaults to the current period',
                    type=str, default=None, required=False)
args = parser.parse_args()
print(args)

RELOAD_CLUST = False


def months_in_period(period):
    """Expand a period string into the inclusive list of 'YYYYMM' months.

    Accepts a single month ('202107') or a range ('202106_202108').
    """
    parts = period.split('_')
    start_y, start_m = int(parts[0][:4]), int(parts[0][4:6])
    end_y, end_m = int(parts[-1][:4]), int(parts[-1][4:6])
    months, y, m = [], start_y, start_m
    while (y, m) <= (end_y, end_m):
        months.append(f"{y}{m:02d}")
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return months


args_period      = args.period
MONTHS           = months_in_period(args_period)
DO_CLUSTERING    = args.clustering
REFERENCE_PERIOD = args.reference_period if args.reference_period else args_period
args_period_ac = args_period + "_ac"
REFERENCE_PERIOD_AC = REFERENCE_PERIOD + "_ac"

WIP_PRICES  = f"data/wip_with_prices_{args_period}.csv"
WIP_ALL_VAR = f"data/wip_with_all_var_{args_period}.csv"

print(f"Smart-meter clustering - period: {args_period}, months: {MONTHS}, "
      f"DO_CLUSTERING={DO_CLUSTERING}, REFERENCE_PERIOD={REFERENCE_PERIOD}")


# ============================================================================
# HELPERS
# ============================================================================

def raw_to_preproc(month_str):
    """
    Convert resampled_data_full_YYYYMM_YYYYMM.snappy.csv to data/preproc_YYYYMM.csv.
    Returns the output path.
    """
    raw_file   = f"resampled_data_full_{month_str}_{month_str}.snappy.csv"
    out_file   = f"data/preproc_{month_str}.csv"
    if os.path.exists(out_file):
        print(f"  Loading cached {out_file}...")
        df = pd.read_csv(out_file, index_col=[0, 1], header=[0], skipinitialspace=True)
        return df.reset_index()
    if not os.path.exists(raw_file):
        raise FileNotFoundError(
            f"Required data not found for {month_str}. "
            f"Looked for: {out_file} and {raw_file}"
        )
    print(f"  Processing {raw_file} in-memory (no disk write)...")
    t = pd.read_csv(raw_file, index_col=[0, 1], header=[0], skipinitialspace=True)
    t_reset = t.reset_index().rename(columns={'value': 'val'})
    t_melted = t_reset.melt(
        id_vars=['time', 'pod', 'x', 'y', 'pot_contr', 'ccontract'],
        value_vars=['val', 'value_24'],
        var_name='value_type',
        value_name='value'
    )
    t_pivoted = t_melted.pivot_table(
        index=['time', 'pod', 'x', 'y', 'ccontract'],
        columns='value_type',
        values='value'
    ).reset_index()
    del t, t_reset, t_melted
    gc.collect()
    return t_pivoted


def build_pod_context(t_merged, INCOME_YEAR):
    """
    Build pod_context, pod_locations, and pricing_cols_static from t_merged.
    Returns a dict with keys: pod_context, pod_locations, pricing_cols_static.
    """
    context_vars = context_variables_preprocessing(year=INCOME_YEAR)
    freq_cols = [
        f'freq_less_10k_{INCOME_YEAR}', f'freq_10k_15k_{INCOME_YEAR}',
        f'freq_15k_26k_{INCOME_YEAR}', f'freq_26k_55k_{INCOME_YEAR}',
        f'freq_55k_75k_{INCOME_YEAR}', f'freq_75k_120k_{INCOME_YEAR}',
        f'freq_more_120k_{INCOME_YEAR}',
    ]
    mean_cols = [
        'mean_less_10k', 'mean_10k_15k', 'mean_15k_26k', 'mean_26k_55k',
        'mean_55k_75k', 'mean_75k_120k', 'mean_more_120k',
    ]
    pod_context = context_vars[
        ['pod', 'lat', 'lon'] + freq_cols + ['total'] + mean_cols +
        ['GVI_mean', 'urbanization', 'vintage_mean', 'vintage_std']
    ].drop_duplicates('pod')

    # Static pricing features: consumption-weighted effective prices
    # (reflects actual billing — each kWh weighted by the price paid at that time)
    _w = t_merged['val'].clip(lower=1e-9) + 1e-9
    pricing_features = (
        t_merged.assign(_w=_w,
                        _pf=t_merged['price_fixed'] * _w,
                        _pv=t_merged['price_var_monthly'] * _w)
        .groupby('pod')
        .agg(_w_sum=('_w', 'sum'), _pf_sum=('_pf', 'sum'), _pv_sum=('_pv', 'sum'))
        .assign(price_fixed=lambda d: d['_pf_sum'] / d['_w_sum'],
                price_var_monthly=lambda d: d['_pv_sum'] / d['_w_sum'])
        [['price_fixed', 'price_var_monthly']]
        .reset_index()
    )

    price_type_cols = []
    if 'price_bins' in t_merged.columns:
        price_bins_df = t_merged[['pod', 'price_bins']].drop_duplicates('pod')
        pricing_features = pricing_features.merge(price_bins_df, on='pod', how='left')
        price_bins_dummies = pd.get_dummies(pricing_features['price_bins'], prefix='price_type')
        pricing_features = pd.concat([pricing_features, price_bins_dummies], axis=1)
        pricing_features.drop(columns=['price_bins'], inplace=True)
        price_type_cols = [c for c in pricing_features.columns if c.startswith('price_type_')]

    pricing_cols_static = ['price_fixed', 'price_var_monthly'] + price_type_cols

    pod_context['pod'] = pod_context['pod'].astype(str)
    pricing_features['pod'] = pricing_features['pod'].astype(str)
    pod_context = pod_context.merge(pricing_features, on='pod', how='left')
    pod_context[pricing_cols_static] = pod_context[pricing_cols_static].fillna(0)

    # Retain raw price_type (Fixed/Variable) and price_bins for cluster files and logging
    for _col in ['price_type', 'price_bins']:
        if _col in t_merged.columns:
            _raw = t_merged[['pod', _col]].drop_duplicates('pod')
            _raw['pod'] = _raw['pod'].astype(str)
            pod_context = pod_context.merge(_raw, on='pod', how='left')

    pod_locations_temp = t_merged[['pod']].drop_duplicates('pod')
    pod_locations_temp['pod'] = pod_locations_temp['pod'].astype(str)
    pod_locations = pod_locations_temp.merge(pod_context, on='pod', how='left').set_index('pod')

    return {
        'pod_context': pod_context,
        'pod_locations': pod_locations,
        'pricing_cols_static': pricing_cols_static,
        'price_type_cols': price_type_cols,
    }


# ============================================================================
# STAGE 1: LOAD ALL MONTHS IN THE PERIOD AND COMPUTE PRICING
# ============================================================================

if not os.path.exists(WIP_PRICES):
    # Load / create per-month preproc CSVs, then concatenate
    frames = []
    for month in MONTHS:
        print(f"Loading {month}...")
        frames.append(raw_to_preproc(month))
    t_merged = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()

    t_merged['time'] = pd.to_datetime(t_merged['time'])
    _initial_pods = pd.unique(t_merged['pod'])
    print(f"[POD TRACKER] Initial pods after loading {len(MONTHS)} months: {len(_initial_pods)}")
    print(f"Total rows: {t_merged.shape}")

    # -----------------------------------------------------------------------
    # PRICING AND COST CALCULATIONS
    # -----------------------------------------------------------------------

    dem_path = os.environ.get("IRL_SM_DEM_FILE", "data/electricity_history.dta")
    dem_pricing_cols = ['ccontract', 'p0_f0', 'p0_f1', 'p0_f23', 'pun0_f0', 'pun0_f1',
                        'pun0_f23', 'ef_igo_0', 'price_bins', 'price_type', 'bill']
    dem = pd.read_stata(dem_path, columns=dem_pricing_cols)
    dem = dem.drop_duplicates('ccontract')
    t_merged = t_merged.merge(dem, on='ccontract', how='left')
    n_total = len(t_merged)
    n_matched = t_merged['price_type'].notna().sum()
    n_dropped = n_total - n_matched
    print(f"Merged dem pricing data: {n_matched}/{n_total} rows matched ({n_dropped} rows dropped — no contract match)")
    t_merged = t_merged[t_merged['price_type'].notna()].copy()

    t_merged['bill'] = t_merged['bill'].fillna('Every 2 Months')
    t_merged['bill'] = t_merged['bill'].astype(str).str.extract(r'(\d+)').astype(int)

    dem_for_billing = dem.copy()
    del dem
    gc.collect()

    # Load all available PUN data files
    pun_files = glob.glob("data/*_PUN.csv")
    if not pun_files:
        raise FileNotFoundError("No PUN data files found in data/ directory")
    pun_frames = []
    for pf in pun_files:
        pf_df = pd.read_csv(pf)
        pf_df['Data'] = pd.to_datetime(pf_df['Data'], format='%d/%m/%Y')
        pf_df['€/MWh'] = pf_df['€/MWh'].astype(str).str.replace(',', '.').astype(float)
        pun_frames.append(pf_df)
    pun = pd.concat(pun_frames, ignore_index=True).drop_duplicates(subset=['Data', 'Ora'])
    pun['YearMonth'] = pun['Data'].dt.to_period('M')
    pun_monthly = pun.groupby('YearMonth')['€/MWh'].mean().reset_index()
    pun_monthly.columns = ['YearMonth', 'pun_month_avg']
    pun_monthly['pun_month_avg'] = pun_monthly['pun_month_avg'] / 1000
    print(f"Loaded PUN data covering months: {sorted(pun['YearMonth'].unique())}")

    pun['pun_value'] = pun['€/MWh'] / 1000
    pun['pun_datetime'] = pun['Data'] + pd.to_timedelta(pun['Ora'] - 1, unit='h')
    pun_4h = pun.set_index('pun_datetime')[['pun_value']].resample('4h').mean()
    pun_4h = pun_4h.rename(columns={'pun_value': 'pun_hourly'})

    t_merged['obs_month'] = t_merged['time'].dt.to_period('M')

    def get_billing_month(row):
        obs_date = row['obs_month'].to_timestamp()
        billing_date = obs_date - pd.DateOffset(months=int(row['bill']))
        return billing_date.to_period('M')

    t_merged['billing_month'] = t_merged.apply(get_billing_month, axis=1)

    def calculate_billing_period_start(billing_month, bill_period):
        billing_date = billing_month.to_timestamp()
        if bill_period == 2:
            month = billing_date.month
            period_start_month = ((month - 1) // 2) * 2 + 1
            return pd.Period(f"{billing_date.year}-{period_start_month:02d}", freq='M')
        return billing_month

    t_merged['billing_period_start'] = t_merged.apply(
        lambda row: calculate_billing_period_start(row['billing_month'], row['bill']),
        axis=1
    )

    # Determine which billing-period months fall outside t_merged
    billing_period_months_needed = set()
    for _, row in t_merged[['billing_period_start', 'bill']].drop_duplicates().iterrows():
        bp_start = row['billing_period_start']
        for m_offset in range(int(row['bill'])):
            month = bp_start.to_timestamp() + pd.DateOffset(months=m_offset)
            billing_period_months_needed.add(month.to_period('M'))

    months_in_t_merged = set(t_merged['obs_month'].unique())
    extra_months_needed = sorted([m for m in billing_period_months_needed
                                   if m not in months_in_t_merged])

    print(f"Months in t_merged: {sorted(months_in_t_merged)}")
    print(f"Billing period months needed: {sorted(billing_period_months_needed)}")
    print(f"Extra months to load: {extra_months_needed}")

    pun_months_available = set(pun['YearMonth'].unique())
    missing_pun_months = billing_period_months_needed - pun_months_available
    if missing_pun_months:
        print(f"WARNING: PUN data missing for billing months: {sorted(missing_pun_months)}")
        print(f"  Available PUN months: {sorted(pun_months_available)}")
        print(f"  Billing cost calculations for these months will have incomplete pricing")

    # Load any extra months that fall outside the 3-month window
    extra_data_frames = {}
    current_pods = set(t_merged['pod'].unique())

    for extra_month in extra_months_needed:
        extra_period_str = extra_month.strftime('%Y%m')
        print(f"Loading extra month data: {extra_period_str}")
        extra_df = raw_to_preproc(extra_period_str)
        extra_df['time'] = pd.to_datetime(extra_df['time'])

        extra_pods = set(extra_df['pod'].unique())
        missing_pods = current_pods - extra_pods
        if missing_pods:
            print(
                f"Pod consistency warning: {len(missing_pods)} pods missing in {extra_month} "
                f"({len(missing_pods)/len(current_pods)*100:.1f}%). Excluding them."
            )
            t_merged = t_merged[~t_merged['pod'].isin(missing_pods)]
            current_pods -= missing_pods
        extra_df = extra_df[extra_df['pod'].isin(current_pods)]
        print(f"  Pods remaining after {extra_month} check: {len(current_pods)}")
        extra_data_frames[extra_month] = extra_df

    # Merge PUN data
    t_merged = t_merged.merge(pun_monthly, left_on='billing_month', right_on='YearMonth', how='left')
    t_merged = t_merged.merge(pun_4h, left_on='time', right_index=True, how='left')

    # Pricing calculations
    _it_holidays = holidays.country_holidays('IT')

    def _g(row, key):
        v = row.get(key, 0)
        return 0 if pd.isna(v) else v

    def calculate_fixed_price(row):
        if row.get('price_bins') == 'One tariff':
            return _g(row, 'p0_f0')
        else:  # Two tariffs: use actual F1/F23 bracket for this time slot
            if row.get('is_f1', False):
                return _g(row, 'p0_f1')
            else:
                return _g(row, 'p0_f23')

    def calculate_var_monthly_price(row):
        if row.get('price_bins') == 'One tariff':
            return (_g(row, 'p0_f0') +
                    (_g(row, 'pun_month_avg') - _g(row, 'pun0_f0')) +
                    _g(row, 'ef_igo_0'))
        elif row.get('price_bins') == 'Hourly':
            return (_g(row, 'p0_f0') +
                    (_g(row, 'pun_hourly') - _g(row, 'pun0_f0')) +
                    _g(row, 'ef_igo_0'))
        else:  # Two tariffs: bracket-specific price + bracket-specific PUN reference
            if row.get('is_f1', False):
                return (_g(row, 'p0_f1') +
                        (_g(row, 'pun_month_avg') - _g(row, 'pun0_f1')) +
                        _g(row, 'ef_igo_0'))
            else:
                return (_g(row, 'p0_f23') +
                        (_g(row, 'pun_month_avg') - _g(row, 'pun0_f23')) +
                        _g(row, 'ef_igo_0'))

    if all(col in t_merged.columns for col in ['price_type', 'price_bins']):
        # Classify each 4-hourly slot as F1 (Mon-Fri 8:00-19:00, excl. holidays) or F23
        t_merged['is_f1'] = (
            (t_merged['time'].dt.weekday < 5) &
            (t_merged['time'].dt.hour >= 8) &
            (t_merged['time'].dt.hour < 19) &
            (~t_merged['time'].dt.date.map(_it_holidays.__contains__))
        )
        t_merged['price_fixed']       = t_merged.apply(calculate_fixed_price, axis=1)
        t_merged['price_var_monthly'] = t_merged.apply(calculate_var_monthly_price, axis=1)
        t_merged['final_price'] = np.where(
            t_merged['price_type'] == 'Fixed',
            t_merged['price_fixed'],
            t_merged['price_var_monthly']
        )
        t_merged['price_fixed'] = t_merged['price_fixed'].clip(lower=1e-9)
        t_merged['price_var_monthly'] = t_merged['price_var_monthly'].clip(lower=1e-9)
        t_merged['final_price'] = t_merged['final_price'].clip(lower=1e-9)

        pod_info = t_merged.groupby('pod').agg(
            price_type=('price_type', 'first'),
            price_fixed=('price_fixed', 'mean'),
            price_var_monthly=('price_var_monthly', 'mean')
        )
        valid_pods = pod_info[
            ((pod_info['price_type'] == 'Fixed') & (pod_info['price_fixed'] >= 0.0001)) |
            ((pod_info['price_type'] != 'Fixed') & (pod_info['price_var_monthly'] >= 0.0001))
        ].index
        n_before = t_merged['pod'].nunique()
        t_merged = t_merged[t_merged['pod'].isin(valid_pods)].copy()
        n_after = t_merged['pod'].nunique()
        print(f"Dropped {n_before - n_after} PODs with anomalous pricing (relevant price < 0.0001), {n_after} remain")

        print("Calculated pricing columns")
    else:
        print("Warning: pricing columns not found, using 0")
        t_merged['final_price']       = 0
        t_merged['price_fixed']       = 0
        t_merged['price_var_monthly'] = 0

    # Billing cost aggregation
    billing_cols = ['pod', 'billing_period_start', 'bill',
                    'instant_cost', 'val', 'final_price',
                    'price_fixed', 'price_var_monthly', 'pun_month_avg']
    billing_period_data_frames = []

    months_from_t_merged = billing_period_months_needed & months_in_t_merged
    if months_from_t_merged:
        tm_billing = t_merged[t_merged['obs_month'].isin(months_from_t_merged)].copy()
        tm_billing['instant_cost'] = tm_billing['val'] * 4 * tm_billing['final_price']
        tm_billing['billing_period_start'] = tm_billing.apply(
            lambda row: calculate_billing_period_start(row['obs_month'], row['bill']), axis=1
        )
        billing_period_data_frames.append(tm_billing[billing_cols])
        print(f"  Used t_merged data for billing months: {sorted(months_from_t_merged)}")

    for extra_month in extra_months_needed:
        extra_df = extra_data_frames[extra_month].copy()
        extra_df = extra_df[extra_df['pod'].isin(current_pods)]
        extra_df = extra_df.merge(dem_for_billing, on='ccontract', how='left')
        extra_df['bill'] = extra_df['bill'].fillna('Every 2 Months')
        extra_df['bill'] = extra_df['bill'].astype(str).str.extract(r'(\d+)').astype(int)
        extra_df['obs_month'] = extra_df['time'].dt.to_period('M')
        extra_df = extra_df.merge(pun_monthly, left_on='obs_month', right_on='YearMonth', how='left')
        extra_df = extra_df.merge(pun_4h, left_on='time', right_index=True, how='left')
        extra_df['is_f1'] = (
            (extra_df['time'].dt.weekday < 5) &
            (extra_df['time'].dt.hour >= 8) &
            (extra_df['time'].dt.hour < 19) &
            (~extra_df['time'].dt.date.map(_it_holidays.__contains__))
        )
        extra_df['price_fixed']       = extra_df.apply(calculate_fixed_price, axis=1)
        extra_df['price_var_monthly'] = extra_df.apply(calculate_var_monthly_price, axis=1)
        extra_df['final_price'] = np.where(
            extra_df['price_type'] == 'Fixed',
            extra_df['price_fixed'],
            extra_df['price_var_monthly']
        )
        extra_df['price_fixed'] = extra_df['price_fixed'].clip(lower=1e-9)
        extra_df['price_var_monthly'] = extra_df['price_var_monthly'].clip(lower=1e-9)
        extra_df['final_price'] = extra_df['final_price'].clip(lower=1e-9)
        extra_df['instant_cost'] = extra_df['val'] * 4 * extra_df['final_price']
        extra_df['billing_period_start'] = extra_df.apply(
            lambda row: calculate_billing_period_start(row['obs_month'], row['bill']), axis=1
        )
        billing_period_data_frames.append(extra_df[billing_cols])

    if billing_period_data_frames:
        billing_period_data = pd.concat(billing_period_data_frames, ignore_index=True)
        billing_costs = billing_period_data.groupby(['pod', 'billing_period_start']).agg({
            'instant_cost':       'sum',
            'val':                'sum',
            'final_price':        'mean',
            'price_fixed':        'mean',
            'price_var_monthly':  'mean',
            'pun_month_avg':      'mean',
            'bill':               'first',
        }).reset_index()
        billing_costs.rename(columns={'instant_cost': 'total_bill_cost'}, inplace=True)

        def get_bill_date(row):
            period_end = row['billing_period_start'].to_timestamp() + pd.DateOffset(months=int(row['bill']))
            return period_end + pd.DateOffset(days=15)

        billing_costs['bill_date'] = billing_costs.apply(get_bill_date, axis=1)
        t_merged = t_merged.merge(
            billing_costs[['pod', 'billing_period_start', 'total_bill_cost', 'bill_date']],
            on=['pod', 'billing_period_start'],
            how='left'
        )
        print(f"Calculated billing costs for {len(billing_costs)} billing periods")
        print(f"Average bill cost: €{billing_costs['total_bill_cost'].mean():.2f}")
    else:
        t_merged['total_bill_cost'] = 0
        t_merged['bill_date']       = pd.NaT
        print("Warning: no billing period data for cost calculation")

    del extra_data_frames, dem_for_billing
    gc.collect()

    t_merged.to_csv(WIP_PRICES)
    print(f"Saved: {WIP_PRICES}")

elif not os.path.exists(WIP_ALL_VAR):
    t_merged = pd.read_csv(WIP_PRICES)
    t_merged['time'] = pd.to_datetime(t_merged['time'], format='mixed')
    t_merged['pod']  = t_merged['pod'].astype(str)
    _initial_pods    = pd.unique(t_merged['pod'])

# ============================================================================
# STAGE 2: CONTEXT VARIABLES + UTCI
# ============================================================================

if not os.path.exists(WIP_ALL_VAR):
    unique_years = sorted(t_merged['time'].dt.year.unique())
    print(f"Years in data: {unique_years}")

    all_context_vars, income_years_loaded = [], []
    for year in unique_years:
        try:
            ctx = context_variables_preprocessing(year=year)
            all_context_vars.append(ctx)
            income_years_loaded.append(year)
            print(f"  Loaded {len(ctx)} PODs for year {year}")
        except Exception as e:
            print(f"  Skipping year {year}: {e}")

    if not all_context_vars:
        raise ValueError(f"No income data found for years {unique_years}")

    INCOME_YEAR = income_years_loaded[-1]
    print(f"Using income data from {INCOME_YEAR}")

    ctx_out = build_pod_context(t_merged, INCOME_YEAR)
    pod_context       = ctx_out['pod_context']
    pod_locations     = ctx_out['pod_locations']
    pricing_cols_static = ctx_out['pricing_cols_static']
    price_type_cols   = ctx_out['price_type_cols']
    print(f"Loaded context variables for {len(pod_context)} PODs")
    print(f"Static pricing features: {pricing_cols_static}")

    t_merged['month'] = t_merged['time'].dt.to_period('M')
    monthly_estimates = t_merged.groupby(['pod', 'month'])['val'].transform('sum')
    t_merged['monthEstimate'] = monthly_estimates * 4
    _pods_before = len(pd.unique(t_merged['pod']))
    t_merged = t_merged.drop(t_merged[t_merged.monthEstimate < 10].index)
    t_merged = t_merged.drop(t_merged[t_merged.monthEstimate > 1500].index)
    print(f"[POD TRACKER] After monthEstimate filter: {len(pd.unique(t_merged['pod']))} pods "
          f"(lost {_pods_before - len(pd.unique(t_merged['pod']))} from {_pods_before})")

    # UTCI: use corrected lat/lon from context variables
    pod_latlon = pod_context[['pod', 'lat', 'lon']].copy()
    pod_latlon['a_lat'] = (pod_latlon['lat'] * 10).round() / 10
    pod_latlon['a_lon'] = (pod_latlon['lon'] * 10).round() / 10
    t_merged['pod'] = t_merged['pod'].astype(str)
    t_merged = t_merged.merge(pod_latlon[['pod', 'a_lat', 'a_lon']], on='pod', how='left')

    t_utci = (t_merged[['time', 'pod', 'a_lat', 'a_lon']]
              .dropna(subset=['a_lat', 'a_lon'])
              .drop_duplicates(['time', 'pod']))

    # Build combined UTCI cache — bootstrap from per-month caches where available
    utci_cache_path = f"data/UTCI_{args_period}_cache.pkl"
    if os.path.exists(utci_cache_path):
        print(f"Loading combined UTCI cache: {utci_cache_path}")
        with open(utci_cache_path, 'rb') as f:
            utci_lookup = pickle.load(f)
    else:
        utci_lookup = {}
        cached_months = set()
        for month in MONTHS:
            month_cache = f"data/UTCI_{month}_cache.pkl"
            if os.path.exists(month_cache):
                print(f"  Merging per-month UTCI cache: {month_cache}")
                with open(month_cache, 'rb') as f:
                    utci_lookup.update(pickle.load(f))
                cached_months.add(month)

        # Find which months still need netCDF loading
        def _month_of_key(k):
            # key is (datetime, lat, lon); extract YYYYMM string
            return pd.Timestamp(k[0]).strftime('%Y%m')

        already_covered = set(_month_of_key(k) for k in utci_lookup)
        months_to_load  = [m for m in MONTHS if m not in already_covered]

        if months_to_load:
            print(f"Loading UTCI netCDF for months: {months_to_load}")
            for month in months_to_load:
                utci_files = glob.glob(os.path.join(
                    os.environ.get("IRL_SM_UTCI_DIR", "data/UTCI"), f"UTCI_{month}*.nc"))
                if not utci_files:
                    print(f"  WARNING: No UTCI netCDF found for {month}, skipping")
                    continue
                utci_ds = xr.open_mfdataset(utci_files, combine='by_coords')
                utci_4h = utci_ds.resample(time='4H').mean()
                # Only look up timestamps belonging to this month
                mask = t_utci['time'].dt.strftime('%Y%m') == month
                unique_lookups = t_utci.loc[mask, ['time', 'a_lat', 'a_lon']].drop_duplicates()
                for _, row in tqdm(unique_lookups.iterrows(),
                                   total=len(unique_lookups),
                                   desc=f"UTCI {month}"):
                    key = (row['time'], row['a_lat'], row['a_lon'])
                    utci_lookup[key] = utci_4h.sel(
                        latitude=row['a_lat'],
                        longitude=row['a_lon'],
                        time=row['time'],
                        method='nearest'
                    )['UTCI'].values.item()
                utci_ds.close()
                del utci_ds, utci_4h
                gc.collect()

        with open(utci_cache_path, 'wb') as f:
            pickle.dump(utci_lookup, f)
        print(f"Combined UTCI cache saved: {utci_cache_path}")

    t_utci['UTCI'] = t_utci.apply(
        lambda r: utci_lookup.get((r['time'], r['a_lat'], r['a_lon'])), axis=1
    )
    t_merged = t_merged.merge(t_utci[['time', 'pod', 'UTCI']], on=['time', 'pod'], how='left')
    t_merged.drop(columns=['a_lat', 'a_lon'], inplace=True)
    print(f"UTCI merged: {t_merged['UTCI'].notna().sum()}/{len(t_merged)} rows with valid UTCI")

    utci_pods = pd.unique(t_merged[t_merged.UTCI < 100].pod)
    print(f"Pods with valid UTCI: {len(utci_pods)}/{len(pd.unique(t_merged.pod))}")
    _pods_before = len(pd.unique(t_merged['pod']))
    t_merged = t_merged[t_merged.pod.isin(utci_pods)]
    print(f"[POD TRACKER] After UTCI filter: {len(pd.unique(t_merged['pod']))} pods "
          f"(lost {_pods_before - len(pd.unique(t_merged['pod']))} from {_pods_before})")

    t_merged = t_merged.rename(columns={"x": "lon", "y": "lat"})

    t_merged.to_csv(WIP_ALL_VAR)
    print(f"Saved: {WIP_ALL_VAR}")

    t_merged = t_merged.drop(columns=['monthEstimate', 'month', 'lon', 'lat'])
    t_merged = t_merged.set_index(['time', 'pod'])

else:
    t_merged = pd.read_csv(WIP_ALL_VAR)
    t_merged['time'] = pd.to_datetime(t_merged['time'], format='mixed')
    t_merged['pod']  = t_merged['pod'].astype(str)
    INCOME_YEAR = int(t_merged['time'].dt.year.max())

    ctx_out = build_pod_context(t_merged, INCOME_YEAR)
    pod_context         = ctx_out['pod_context']
    pod_locations       = ctx_out['pod_locations']
    pricing_cols_static = ctx_out['pricing_cols_static']
    price_type_cols     = ctx_out['price_type_cols']


# ============================================================================
# STAGE 3: PIVOT + RCM FEATURES
# ============================================================================

if isinstance(t_merged.index, pd.MultiIndex):
    t_merged = t_merged.reset_index()
t_merged['pod'] = t_merged['pod'].astype(str)

pivot_df = t_merged.pivot_table(index='pod', columns='time', values=['val', 'UTCI'])

# Bill cost timeseries feature
bill_cost_ts = t_merged[['time', 'pod', 'total_bill_cost']].drop_duplicates()
bill_cost_pivot = bill_cost_ts.pivot_table(
    index='pod', columns='time', values='total_bill_cost'
).reindex(index=pivot_df.index, columns=pivot_df.columns.get_level_values(1).unique())
bill_cost_pivot = bill_cost_pivot.ffill(axis=1).fillna(0)
print(f"Bill cost timeseries shape: {bill_cost_pivot.shape}")

INCOME_YEAR_str = str(INCOME_YEAR)
context_cols = (
    [f'freq_less_10k_{INCOME_YEAR}', f'freq_10k_15k_{INCOME_YEAR}',
     f'freq_15k_26k_{INCOME_YEAR}', f'freq_26k_55k_{INCOME_YEAR}',
     f'freq_55k_75k_{INCOME_YEAR}', f'freq_75k_120k_{INCOME_YEAR}',
     f'freq_more_120k_{INCOME_YEAR}',
     'mean_less_10k', 'mean_10k_15k', 'mean_15k_26k', 'mean_26k_55k',
     'mean_55k_75k', 'mean_75k_120k', 'mean_more_120k',
     'GVI_mean', 'urbanization', 'vintage_mean', 'vintage_std'] +
    pricing_cols_static
)

context_df = (pod_context[['pod'] + context_cols]
              .drop_duplicates('pod')
              .set_index('pod')[context_cols])
income_cols = context_df.filter(like="mean_").columns
context_df[income_cols] = context_df[income_cols].fillna(0)

# Add mean bill cost as a static context feature
pod_mean_bill_cost = bill_cost_pivot.mean(axis=1).rename('mean_bill_cost')
context_df = context_df.join(pod_mean_bill_cost).fillna({'mean_bill_cost': 0})
context_cols = list(context_cols) + ['mean_bill_cost']

# AC ownership loaded from pre-computed 2021 summer reference (compute_ac_ownership.py)
ac_df = pd.read_csv('data/ac_ownership_2021.csv', index_col=0)
ac_df.index = ac_df.index.astype(str)
ac_df['has_ac'] = ac_df['has_ac'].astype(str).str.lower()

if DO_CLUSTERING:
    context_df['AC_ownership'] = (ac_df['has_ac'].reindex(context_df.index) == 'true').fillna(False)
    context_df = context_df.join(ac_df[['ac_spt', 'ac_slope_right', 'ac_slope_left']], how='left')
    context_cols = context_cols + ['AC_ownership', 'ac_spt', 'ac_slope_right', 'ac_slope_left']
    print(f"AC_ownership (2021 summer ref): {context_df['AC_ownership'].sum()} / {len(context_df)} pods")
# else: AC_ownership (boolean) loaded from reference cluster files in STAGE 5

common_pods = pivot_df.index.intersection(context_df.index)
pivot_with_context = context_df.loc[common_pods]
print(f"[POD TRACKER] After inner join with context vars: {len(pivot_with_context.index)} pods "
      f"(lost {len(pivot_df.index) - len(pivot_with_context.index)} from {len(pivot_df.index)})")

timeseries_val_utci = (pivot_df.loc[pivot_with_context.index]
                       .to_numpy()
                       .reshape(len(pivot_with_context.index),
                                len(pivot_df.columns) // 2, 2))

n_pods, n_steps, n_feat = timeseries_val_utci.shape
flat = timeseries_val_utci.reshape(-1, n_feat)
flat_scaled = StandardScaler().fit_transform(flat)
clust_array = flat_scaled.reshape(n_pods, n_steps, n_feat)

pivot_df = pivot_df.loc[pivot_with_context.index]

if np.isnan(clust_array).any():
    _pods_before = len(pivot_df.index)
    mask = ~np.isnan(clust_array).any(axis=(1, 2))
    clust_array = clust_array[mask]
    pivot_df    = pivot_df[mask]
    print(f"[POD TRACKER] After NaN removal: {len(pivot_df.index)} pods "
          f"(lost {_pods_before - len(pivot_df.index)} from {_pods_before})")

print(f"Clustering array shape: {clust_array.shape}  (pods × timesteps × features)")


# ============================================================================
# STAGE 4: RESERVOIR COMPUTING
# ============================================================================

if DO_CLUSTERING:
    config = dict(
        n_internal_units=100,
        spectral_radius=0.9,
        leak=None,
        connectivity=0.25,
        input_scaling=0.1,
        noise_level=0.01,
        n_drop=5,
        bidir=False,
        circle=False,
        dimred_method='tenpca',
        n_dim=20,
        mts_rep='reservoir',
        w_ridge_embedding=5.0,
        readout_type=None,
    )
    rcm_cache_path = f"data/rcm_repr_{args_period}.pkl"
    if os.path.exists(rcm_cache_path):
        print(f"Loading RCM representations from cache: {rcm_cache_path}")
        with open(rcm_cache_path, 'rb') as f:
            rcm_cache = pickle.load(f)
        mts_representations = rcm_cache['mts_representations']
        pivot_df = pivot_df.loc[rcm_cache['pod_order']]
        print(f"Loaded {mts_representations.shape[0]} representations from cache")
    else:
        rcm = RC_model(**config)
        rcm.fit(clust_array)
        mts_representations = rcm.input_repr
        with open(rcm_cache_path, 'wb') as f:
            pickle.dump({'mts_representations': mts_representations,
                         'pod_order': pivot_df.index.tolist()}, f)
        print(f"RCM representations cached: {rcm_cache_path}")
else:
    print(f"Skipping clustering — loading assignments from {REFERENCE_PERIOD}")
    mts_representations = None


# ============================================================================
# STAGE 5: HIERARCHICAL CLUSTERING
# ============================================================================

if DO_CLUSTERING:
    linkage_cache_path = f"data/linkage_{args_period_ac}.pkl"
    if os.path.exists(linkage_cache_path) and RELOAD_CLUST:
        print(f"Loading linkage from cache: {linkage_cache_path}")
        with open(linkage_cache_path, 'rb') as f:
            lc = pickle.load(f)
        Z, clust, threshold, linkage_method = (
            lc['Z'], lc['clust'], lc['threshold'], lc['linkage_method']
        )
        print(f"Loaded linkage with {len(np.unique(clust))} initial clusters (threshold={threshold})")
    else:
        print(f"Computing distances for {mts_representations.shape[0]} samples...")

        # Encode AC_ownership (boolean) as numeric dummy for clustering
        context_df['AC_ownership_num'] = context_df['AC_ownership'].astype(float)

        _ctx_groups = {
            'freq':         [c for c in context_df.columns if c.startswith('freq_')],
            'mean_income':  [c for c in context_df.columns if c.startswith('mean_')],
            'urbanization': ['urbanization'],
            'vintage':      ['vintage_mean', 'vintage_std'],
            'gvi':          ['GVI_mean'],
            'pricing':      [c for c in context_df.columns if c in pricing_cols_static],
            'bill_cost':    ['mean_bill_cost'],
            'ac_ownership': ['AC_ownership_num'],
        }
        _ctx_groups = {k: v for k, v in _ctx_groups.items() if v}

        _ctx_parts = []
        for _grp_name, _grp_cols in _ctx_groups.items():
            _grp = context_df.reindex(pivot_df.index)[_grp_cols].to_numpy()
            _grp_scaled = StandardScaler().fit_transform(_grp) / np.sqrt(len(_grp_cols))
            n_nan = np.isnan(_grp_scaled).sum()
            if n_nan > 0:
                raise ValueError(f"NaN values in context group '{_grp_name}'")
            _ctx_parts.append(_grp_scaled)
            print(f"  Context group '{_grp_name}': {len(_grp_cols)} cols → 1 unit variance")

        ctx_matrix   = np.hstack(_ctx_parts)
        n_ctx_groups = len(_ctx_groups)

        rcm_std      = StandardScaler().fit_transform(mts_representations)
        rcm_balanced = rcm_std * np.sqrt(n_ctx_groups / mts_representations.shape[1])

        combined  = np.hstack([rcm_balanced, ctx_matrix])
        distArray = pdist(combined, metric='euclidean')
        print(f"Combined space: {rcm_balanced.shape[1]} RCM dims + {ctx_matrix.shape[1]} ctx dims "
              f"({n_ctx_groups} groups)")
        print(f"Variance balance — RCM: {n_ctx_groups:.1f}, context: {n_ctx_groups:.1f} (50/50)")

        linkage_method = 'ward'

        print("Computing linkage...")
        Z = linkage(distArray, linkage_method)

        last_merges = Z[-10:, 2]
        gaps = np.diff(last_merges)
        best_gap_idx = np.argmax(gaps)
        threshold = last_merges[best_gap_idx]

        print("\n[LARGEST-GAP CUT] Last 10 merge distances and gaps:")
        print(f"  {'Step':>5}  {'Merge dist':>12}  {'Gap to next':>12}  {'Selected':>8}")
        print(f"  {'-'*5}  {'-'*12}  {'-'*12}  {'-'*8}")
        for i, d in enumerate(last_merges):
            gap_str = f"{gaps[i]:.4f}" if i < len(gaps) else "      —"
            selected = "<-- CUT" if i == best_gap_idx else ""
            print(f"  {len(Z)-9+i:>5}  {d:>12.4f}  {gap_str:>12}  {selected}")
        print(f"  Largest gap: {gaps[best_gap_idx]:.4f} (between steps "
              f"{len(Z)-9+best_gap_idx} and {len(Z)-9+best_gap_idx+1})")
        print(f"  Threshold set to: {threshold:.4f}")

        print("\n[LARGEST-GAP CUT] Sensitivity — clusters at each candidate threshold:")
        for i, d in enumerate(last_merges[:-1]):
            n_cl = len(np.unique(fcluster(Z, t=d, criterion="distance")))
            marker = " <-- chosen" if i == best_gap_idx else ""
            print(f"  cut @ {d:.4f}  →  {n_cl} clusters{marker}")

        clust = fcluster(Z, t=threshold, criterion='distance')
        n_initial = len(np.unique(clust))
        print(f"\n[LARGEST-GAP CUT] Initial result: {n_initial} clusters from {len(clust)} pods")
        _init_sizes = pd.Series(clust).value_counts().sort_values(ascending=False)
        print(f"  Size range: {_init_sizes.min()} – {_init_sizes.max()} pods  "
              f"| median: {_init_sizes.median():.0f}  | mean: {_init_sizes.mean():.0f}")
        print(f"  Distribution (pods %): "
              + "  ".join(f"C{cl}:{sz}({sz/len(clust)*100:.1f}%)"
                          for cl, sz in _init_sizes.items()))

        with open(linkage_cache_path, 'wb') as f:
            pickle.dump({'Z': Z, 'clust': clust,
                         'threshold': threshold, 'linkage_method': linkage_method}, f)
        print(f"Linkage cached: {linkage_cache_path}")

    # Merge small / split large clusters
    min_pct, max_pct = 0.03, 0.40
    total_pods       = len(clust)
    min_cluster_size = int(min_pct * total_pods)
    clust            = clust.copy()
    next_label       = int(clust.max()) + 1
    print(f"Enforcing cluster size bounds: min {min_pct*100:.0f}% ({min_cluster_size}), "
          f"max {max_pct*100:.0f}% ({int(max_pct*total_pods)})")
    iteration = 0
    while True:
        iteration += 1
        sizes = pd.Series(clust).value_counts()

        small_clusters = sizes[sizes < min_cluster_size]
        if not small_clusters.empty:
            smallest_cl = small_clusters.idxmin()
            all_labels  = np.unique(clust)
            centroids   = {cl: mts_representations[clust == cl].mean(axis=0) for cl in all_labels}
            nearest_cl  = min(
                [cl for cl in all_labels if cl != smallest_cl],
                key=lambda cl: np.linalg.norm(centroids[cl] - centroids[smallest_cl])
            )
            print(f"  [iter {iteration}] Merging cluster {smallest_cl} ({sizes[smallest_cl]}) "
                  f"→ {nearest_cl} ({sizes[nearest_cl]})")
            clust[clust == smallest_cl] = nearest_cl
            continue

        large_clusters = sizes[sizes / total_pods > max_pct]
        if not large_clusters.empty:
            cl_id    = large_clusters.idxmax()
            mask     = clust == cl_id
            sub_repr = mts_representations[mask]
            sub_var  = sub_repr.var(axis=0)
            ranked   = np.argsort(sub_var)

            def _try_thresholds(repr_matrix):
                _Z = linkage(pdist(repr_matrix, metric='euclidean'), linkage_method)
                for t in np.unique(_Z[:, 2])[::-1]:
                    sc = fcluster(_Z, t=t, criterion='distance')
                    ss = pd.Series(sc).value_counts()
                    if ss.max() / total_pods <= max_pct and ss.min() >= min_cluster_size:
                        return sc, _Z, t
                return None, _Z, None

            best_sub_clust, _, best_t = _try_thresholds(sub_repr)
            if best_sub_clust is None:
                for k in [15, 10, 5]:
                    top_dims = ranked[-k:]
                    best_sub_clust, _, best_t = _try_thresholds(sub_repr[:, top_dims])
                    if best_sub_clust is not None:
                        print(f"  [iter {iteration}] Split at t={best_t:.4f} using top-{k} dims")
                        break
            if best_sub_clust is None:
                print(f"  [iter {iteration}] WARNING: cluster {cl_id} cannot be split — leaving as-is")
                break

            indices = np.where(mask)[0]
            for sub_id in np.unique(best_sub_clust)[1:]:
                clust[indices[best_sub_clust == sub_id]] = next_label
                print(f"    Sub-cluster {next_label}: {(best_sub_clust == sub_id).sum()} pods")
                next_label += 1
            continue

        break  # stable

    final_sizes = pd.Series(clust).value_counts().sort_values(ascending=False)
    print(f"\n[CLUSTER CONSTRAINTS] After merge/split stabilization ({iteration} iterations):")
    print(f"  Largest-gap cut gave {n_initial} clusters → constraints gave {len(final_sizes)} clusters"
          f"  (Δ = {len(final_sizes) - n_initial:+d})")
    print(f"  Bounds applied: min {min_pct*100:.0f}% ({min_cluster_size} pods), "
          f"max {max_pct*100:.0f}% ({int(max_pct*total_pods)} pods)")
    print(f"  Final size range: {final_sizes.min()} – {final_sizes.max()} pods  "
          f"| median: {final_sizes.median():.0f}  | mean: {final_sizes.mean():.0f}")
    print(f"\n  {'Cluster':>10}  {'Pods':>8}  {'%':>6}  {'Status':>12}")
    print("  " + "-" * 42)
    for cl_id, count in final_sizes.items():
        pct = count / total_pods * 100
        status = ("TOO SMALL" if count < min_cluster_size
                  else "TOO LARGE" if pct > max_pct * 100
                  else "ok")
        print(f"  {cl_id:>10}  {count:>8}  {pct:>5.1f}%  {status:>12}")

    # Dendrogram
    os.makedirs("clusters", exist_ok=True)
    fig, ax = plt.subplots(figsize=(20, 8))
    dendrogram(Z, ax=ax, truncate_mode='lastp', p=50, leaf_rotation=90.,
               leaf_font_size=10., color_threshold=threshold,
               above_threshold_color='k')
    ax.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold = {threshold}')
    ax.set_title(f'Hierarchical Clustering ({linkage_method}) — {len(np.unique(clust))} clusters — {args_period}')
    ax.set_xlabel('PODs')
    ax.set_ylabel('Distance')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"clusters/dendrogram_{args_period_ac}.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Dendrogram saved: clusters/dendrogram_{args_period_ac}.png")

    pod_cluster_map = pd.DataFrame({'pod': pivot_df.index.values, 'cluster': clust})
    pod_cluster_map.to_csv(f"clusters/pod_cluster_mapping_{args_period_ac}_context.csv", index=False)

else:
    # Load POD cluster assignments from reference period cluster files
    print(f"Loading POD cluster assignments from reference period {REFERENCE_PERIOD_AC}")

    # Files are saved as data/cluster_X_PERIOD_ctx_ac.csv
    cluster_files = glob.glob(f"data/cluster_*_{REFERENCE_PERIOD_AC}_ctx.csv")
    if not cluster_files:
        raise FileNotFoundError(
            f"No cluster files found for reference period {REFERENCE_PERIOD_AC} in data/ folder. "
            f"Expected files matching: data/cluster_*_{REFERENCE_PERIOD_AC}_ctx.csv"
        )
    print(f"Found {len(cluster_files)} cluster files for reference period {REFERENCE_PERIOD_AC}")

    # Build pod → cluster mapping.
    # Cluster files have a 2-level MultiIndex column header, so header=[0,1] is required.
    # Pod IDs are normalised to plain strings (handles int, float "xxx.0", or str variants).
    # Define _norm_pod early so it can be used in the loop below
    def _norm_pod(p):
        s = str(p).strip()
        return s[:-2] if s.endswith('.0') else s

    pod_to_cluster = {}
    pod_to_ac_ownership = {}
    for cf in cluster_files:
        cluster_num = int(os.path.basename(cf).split('_')[1])
        cdf = pd.read_csv(cf, index_col=0, header=[0, 1])

        # Load AC_ownership from reference cluster file
        ac_mask = cdf.columns.get_level_values(0) == 'AC_ownership'
        if ac_mask.any():
            ac_col = cdf.loc[:, ac_mask].iloc[:, 0]
            for pod, val in zip(cdf.index.values, ac_col.values):
                pod_str = _norm_pod(pod)
                if pod_str not in ('nan', 'pod', ''):
                    pod_to_ac_ownership[pod_str] = bool(val)

        for pod in cdf.index.values:
            pod_str = _norm_pod(pod)
            if pod_str in ('nan', 'pod', ''):
                continue  # skip header artefact rows
            pod_to_cluster[pod_str] = cluster_num

    print(f"Loaded mappings for {len(pod_to_cluster)} PODs from reference period {REFERENCE_PERIOD}")

    current_pods = pivot_df.index.values
    n_current = len(current_pods)
    clust = np.array([pod_to_cluster.get(_norm_pod(pod), -1) for pod in current_pods])

    # Warn about pods from the current period not found in reference clusters
    n_missing = (clust == -1).sum()
    if n_missing > 0:
        missing_pods = [_norm_pod(pod) for pod, c in zip(current_pods, clust) if c == -1]
        print(
            f"WARNING: {n_missing}/{n_current} pods ({n_missing/n_current*100:.1f}%) from "
            f"{args_period} were NOT found in reference period {REFERENCE_PERIOD} clusters. "
            f"These pods will be dropped."
        )
        print(f"  First 20 missing pods: {missing_pods[:20]}")
    else:
        print(f"All {n_current} pods found in reference period {REFERENCE_PERIOD}")

    valid_mask = clust != -1
    pivot_df = pivot_df[valid_mask]
    clust    = clust[valid_mask]
    print(f"[POD TRACKER] After reference cluster mapping: {len(clust)} pods retained "
          f"(lost {n_current - len(clust)} from {n_current})")
    print(f"Found {len(np.unique(clust))} clusters from reference period")

    # Reassign AC_ownership from reference period (constant across years)
    ac_ownership_vals = pd.Series(
        [pod_to_ac_ownership.get(_norm_pod(pod), False) for pod in pivot_df.index.values],
        index=pivot_df.index
    )
    context_df['AC_ownership'] = ac_ownership_vals
    context_df['AC_ownership'] = context_df['AC_ownership'].fillna(False)
    context_cols = context_cols + ['AC_ownership']
    print(f"AC_ownership (from reference, boolean): {context_df['AC_ownership'].reindex(pivot_df.index).sum()} pods with AC")

    threshold      = 2
    linkage_method = 'ward'
    Z = None


gc.collect()


# ============================================================================
# STAGE 6: VISUALISATION & LOGGING
# ============================================================================

n_clusters     = len(np.unique(clust))
colors         = plt.cm.tab20(np.linspace(0, 1, n_clusters))
filtered_t1    = pivot_df
filtered_clusters = clust
pod_cluster_series = pd.Series(filtered_clusters, index=filtered_t1.index)

cluster_df  = pd.DataFrame({'pod': filtered_t1.index.values, 'cluster': filtered_clusters})
cluster_loc = cluster_df.merge(pod_locations, left_on='pod', right_index=True)
cluster_map(cluster_loc, filtered_clusters, aggregation_factor=1, pie_size_scale=0.1)
cluster_map_province(cluster_loc, filtered_clusters)
plot_context_maps_from_pods(cluster_loc, year=INCOME_YEAR)
unique_clusters = np.unique(filtered_clusters)
print(f"[DIAG] pivot_df shape: {filtered_t1.shape}")
print(f"[DIAG] UTCI cols: {filtered_t1['UTCI'].shape[1]}")
print(f"[DIAG] val cols:  {filtered_t1['val'].shape[1]}")
_utci_ts = pd.DatetimeIndex(filtered_t1['UTCI'].columns)
_val_ts  = pd.DatetimeIndex(filtered_t1['val'].columns)
_missing_from_val = _utci_ts.difference(_val_ts)
print(f"[DIAG] Timestamps in UTCI but missing from val: {len(_missing_from_val)}")
if len(_missing_from_val) > 0:
    print(f"[DIAG]   range: {_missing_from_val[0]} → {_missing_from_val[-1]}")
    print(f"[DIAG]   months affected: {_missing_from_val.to_period('M').unique().tolist()}")
plot_clusters(filtered_t1, unique_clusters, clust, colors, args_period_ac)

# Logging
cluster_df_log = pd.DataFrame({'pod': filtered_t1.index.values, 'cluster': filtered_clusters})
pod_context    = pod_context.merge(cluster_df_log, on='pod', how='left')

timeseries_vars = ['val', 'UTCI', 'total_bill_cost']
os.makedirs("logs", exist_ok=True)
_excl_cols = {'pod', 'cluster', 'lat', 'lon', 'total', 'price_type', 'price_bins'}
all_static_cols = [c for c in pod_context.columns if c not in _excl_cols]
bool_cols = [c for c in all_static_cols if pod_context[c].dropna().isin([0, 1]).all()]
num_cols  = [c for c in all_static_cols if c not in bool_cols]

price_cols = ['price_fixed', 'price_var_monthly', 'final_price']
_pod_ctx_idx = pod_context.drop_duplicates('pod').set_index('pod')

with open(f"logs/context_variables_per_cluster_{args_period}.txt", 'w') as f:
    f.write("=== Summary Statistics for Context Variables per Cluster ===\n\n")

    f.write("--- Global Price NaN counts in t_merged ---\n")
    for col in price_cols:
        if col in t_merged.columns:
            nan_count = t_merged[col].isna().sum()
            total = len(t_merged)
            f.write(f"  {col}: {nan_count} NaNs / {total} rows ({100*nan_count/total:.1f}%)\n")

    for cl in np.unique(filtered_clusters):
        n_pods = sum(pod_context['cluster'] == cl)
        f.write(f"\n{'='*60}\nCluster {cl} ({n_pods} PODs)\n{'='*60}\n")
        cluster_context = pod_context[pod_context['cluster'] == cl][all_static_cols].dropna()
        cluster_pods = pod_context[pod_context['cluster'] == cl]['pod']

        f.write("  [Static - Numerical]\n")
        for col in num_cols:
            if col in cluster_context.columns:
                f.write(f"    {col}: Mean={cluster_context[col].mean():.4f}, Std={cluster_context[col].std():.4f}\n")

        f.write("  [Static - Boolean]\n")
        for col in bool_cols:
            if col in cluster_context.columns:
                f.write(f"    {col}: {cluster_context[col].mean()*100:.1f}%\n")

        if 'pod' in t_merged.index.names:
            ct = t_merged[t_merged.index.get_level_values('pod').isin(cluster_pods)]
        else:
            ct = t_merged[t_merged['pod'].isin(cluster_pods)]
        f.write("  [Timeseries]\n")
        for var in timeseries_vars:
            if var in ct.columns:
                f.write(f"    {var}: Mean={ct[var].mean():.4f}, Std={ct[var].std():.4f}\n")

        f.write("  [Pricing]\n")
        for col in price_cols:
            if col in ct.columns:
                f.write(f"    {col}: Mean={ct[col].mean():.4f}, Median={ct[col].median():.4f}, "
                        f"Q25={ct[col].quantile(0.25):.4f}, Q75={ct[col].quantile(0.75):.4f}, "
                        f"Min={ct[col].min():.4f}, Max={ct[col].max():.4f}, NaNs={ct[col].isna().sum()}\n")

        f.write("  [Contract Type]\n")
        if 'price_type' in _pod_ctx_idx.columns:
            pt_vals = _pod_ctx_idx.loc[_pod_ctx_idx.index.isin(cluster_pods), 'price_type']
            for pt, cnt in pt_vals.value_counts().items():
                f.write(f"    {pt}: {cnt} PODs ({100*cnt/n_pods:.1f}%)\n")
                if 'price_bins' in _pod_ctx_idx.columns:
                    pb_vals = _pod_ctx_idx.loc[
                        _pod_ctx_idx.index.isin(cluster_pods) & (_pod_ctx_idx['price_type'] == pt),
                        'price_bins'
                    ]
                    for pb, pb_cnt in pb_vals.value_counts().items():
                        f.write(f"      {pb}: {pb_cnt} PODs ({100*pb_cnt/cnt:.1f}%)\n")


# ============================================================================
# STAGE 7: ENRICH CLUSTER PROFILES AND SAVE
# ============================================================================

_ts = filtered_t1.columns.get_level_values(1).unique()
_ctx_df = context_df.reindex(filtered_t1.index)

_ctx_frames = [
    pd.DataFrame(
        np.tile(_ctx_df[col].values.reshape(-1, 1), (1, len(_ts))),
        index=filtered_t1.index,
        columns=pd.MultiIndex.from_tuples([(col, t) for t in _ts])
    )
    for col in context_cols
]

_bill_mi = pd.DataFrame(
    bill_cost_pivot.reindex(index=filtered_t1.index, columns=_ts).values,
    index=filtered_t1.index,
    columns=pd.MultiIndex.from_tuples([('total_bill_cost', t) for t in _ts])
)

# Add raw price_type and price_bins as static columns in cluster files
_pod_ctx_save_idx = pod_context.drop_duplicates('pod').set_index('pod')
_price_cat_frames = []
for _col in ['price_type', 'price_bins']:
    if _col in _pod_ctx_save_idx.columns:
        _vals = _pod_ctx_save_idx[_col].reindex(filtered_t1.index)
        _price_cat_frames.append(
            pd.DataFrame(
                np.tile(_vals.values.reshape(-1, 1), (1, len(_ts))),
                index=filtered_t1.index,
                columns=pd.MultiIndex.from_tuples([(_col, t) for t in _ts])
            )
        )

filtered_t1_full = pd.concat([filtered_t1] + _ctx_frames + [_bill_mi] + _price_cat_frames, axis=1)

# Remove stale cluster files from any previous run with different cluster IDs
stale = glob.glob(f"data/cluster_*_{args_period_ac}_ctx.csv")
for sf in stale:
    os.remove(sf)
    print(f"Removed stale file: {sf}")

for cl in unique_clusters:
    cluster_n_profile = filtered_t1_full[filtered_clusters == cl]
    cluster_n_profile.to_csv(f"data/cluster_{cl}_{args_period_ac}_ctx.csv")
    print(f"Saved data/cluster_{cl}_{args_period_ac}_ctx.csv ({len(cluster_n_profile)} pods)")

print("Done.")
