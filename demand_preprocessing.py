from itertools import cycle, islice
import os
import time
import holidays
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import filter_no_overlaps as fno
from pathlib import Path
from tqdm import tqdm
from glob import glob
from datetime import datetime
import gc  # Added garbage collection
import argparse
import multiprocessing as mp

def _log_mem(label=""):
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    kb = int(line.split()[1])
                    print(f"[MEM] {label}: {kb / 1024 / 1024:.2f} GB RSS")
                    return
    except Exception:
        pass

N_WORKERS = 4  # Number of parallel workers for rolling average

# Set before forking so workers inherit df_corr via copy-on-write.
# The parent clears this reference immediately after Pool() forks.
_worker_df_corr = None

def _rolling_chunk_worker(pod_list):
    """
    Vectorized 24h rolling average for a subset of PODs.
    Reads _worker_df_corr from forked parent memory (CoW — no serialization overhead).
    """
    global _worker_df_corr
    chunk = _worker_df_corr[_worker_df_corr['pod'].isin(pod_list)].copy()
    chunk = chunk.sort_values(['pod', 'time']).set_index('time')
    rolling_vals = (
        chunk.groupby('pod', sort=True)['value']
        .rolling(window='24h', min_periods=1, closed='right')
        .mean()
    )
    chunk['value_24'] = rolling_vals.values  # positional: safe — chunk is sorted
    return chunk.reset_index()

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('-p', '--period', help='period', type=str, required=True)
args = parser.parse_args()

start_time = time.time()

path = os.environ.get("IRL_SM_RAW_DIR", "data/raw")
entries = [args.period]

# Load mappings once
pod_cc_f = "data/aux/unique_pod_ccontract.csv"
pod_cc_map = pd.read_csv(pod_cc_f)

# Load demographics data once
dem = pd.read_stata(os.environ.get("IRL_SM_DEM_FILE", "data/electricity_history.dta"))
print(f"Demographics data loaded: {len(dem)} records")
print(f"dem shape: {dem.shape}, columns: {dem.columns.tolist()}")
_log_mem("after dem load")

# Keep only the columns actually used downstream (join key + pod + pot_contr + coords).
# 'pod' is dropped from df_rest before the merge, so it must come from dem.
_dem_keep = ['ccontract', 'pod', 'pot_contr', 'x', 'y']
_dem_keep = [c for c in _dem_keep if c in dem.columns]
dem = dem[_dem_keep]
print(f"dem subsetted to columns: {_dem_keep}")
_log_mem("after dem subset")

# Pre-load all POD correction files to avoid repeated I/O
pod_corrections = {}
columns_to_remove = ['bp', 'date_end', 'flag', 'ccontract_y']

print("Loading POD correction files...")
for x in range(0, 19):
    st_x = str(x)
    pod = pd.read_csv(f"data/aux/pod_correction_{st_x}.csv")
    pod['date_end'] = pd.to_datetime(pod['date_end'], format='%d %b %Y', errors='coerce')
    max_date = pd.Timestamp('2262-04-11')
    pod['date_end'] = pod['date_end'].fillna(max_date)
    pod['date_end'] = pod['date_end'].dt.date
    pod['ccontract'] = pod['ccontract'].astype('int64')
    pod['pod'] = pod['pod'].astype('object')
    pod_corrections[x] = pod

_log_mem("after pod_corrections loaded")

def process_chunk_efficiently(df_chunk, pod_corrections, dem, pod_cc_map):
    """Full processing for resampling and CSV export."""
    # df_chunk = df_month
    # Merge with POD-contract mapping
    df_chunk = df_chunk.rename(columns={"cContract": "ccontract"})
    df_chunk = pd.merge(df_chunk, pod_cc_map, on='ccontract', how='left')

    print(f"Initial chunk - pods: {len(df_chunk['pod'].unique())}, contracts: {len(df_chunk['ccontract'].unique())}")

    # Process POD corrections efficiently
    current_df = df_chunk.copy()
    del df_chunk
    gc.collect()

    valid_records = []

    for x in range(0, 19):
        if len(current_df) == 0:
            break
            
        pod_data = pod_corrections[x]
        relevant_pods = set(current_df['pod'].unique()) & set(pod_data['pod'].unique())
        if not relevant_pods:
            continue
            
        pod_subset = pod_data[pod_data['pod'].isin(relevant_pods)]
        merged_df = pd.merge(current_df, pod_subset, on='pod', how='left', suffixes=('', '_y'))
        merged_df['flag'] = merged_df['dVal'] <= merged_df['date_end']
        
        # Split valid and invalid records
        valid_mask = merged_df['flag'] == True
        if valid_mask.any():
            valid_records.append(merged_df[valid_mask])  # view — not mutated later

        # Extract invalid portion as a view, then free merged_df BEFORE materialising current_df
        next_df = merged_df.loc[~valid_mask]
        del merged_df, pod_subset
        gc.collect()

        # Now safe to materialise current_df — merged_df already freed
        current_df = next_df.reset_index(drop=True)
        del next_df
        if len(current_df) > 0:
            current_df.drop(columns=columns_to_remove, inplace=True, errors='ignore')

    # Combine valid records efficiently
    if not valid_records:
        return pd.DataFrame()
    
    df_correct = pd.concat(valid_records, axis=0, ignore_index=True)
    del valid_records, current_df
    gc.collect()
    _log_mem("after POD correction concat")

    # Process the corrected data
    df_rest = df_correct.rename(columns={"dVal": "time"})
    df_rest['time'] = pd.to_datetime(df_rest['time'], errors="coerce")

    # Drop unnecessary columns immediately
    columns_to_drop = ["bp", "pod", "date_end", "flag", "ccontract", "cTimeID"]
    df_rest.drop(columns=[col for col in columns_to_drop if col in df_rest.columns], inplace=True)
    df_rest = df_rest.rename(columns={"ccontract_y": "ccontract", "eValueNoLoss": "value"})

    del df_correct
    gc.collect()
    _log_mem("before dem merge")

    # Merge with demographics - keep all columns from dem
    df_full = pd.merge(df_rest, dem, on=['ccontract'], how='inner')
    del df_rest
    gc.collect()
    _log_mem("after dem merge")

    # Filter contracts with pot_contr > 2kW
    if 'pot_contr' in df_full.columns:
        initial_contracts = len(df_full['ccontract'].unique())
        df_full = df_full[df_full['pot_contr'] > 2]
        final_contracts = len(df_full['ccontract'].unique())
        print(f"Filtered contracts with pot_contr > 2kW: {final_contracts} remaining (from {initial_contracts})")

    if len(df_full) == 0:
        return pd.DataFrame()
    
    print(f"Processed chunk - final records: {len(df_full)}")
    return df_full

def process_full_month_pods_efficiently(df_full, preExportData):
    """Full processing with resampling."""
    
    print(f"Input data shape: {df_full.shape}")
    
    # Calculate expected hours per month
    df_full['time'] = pd.to_datetime(df_full['time'])
    min_date = df_full['time'].min()
    max_date = df_full['time'].max()
    expected_hours = pd.date_range(start=min_date, end=max_date, freq='h')
    expected_count = len(expected_hours)

    print(f"Expected hours per POD: {expected_count}")

    # Count records per POD
    pod_counts = df_full['pod'].value_counts()
    tolerance = max(1, int(expected_count * 0.02))
    complete_pods = pod_counts[pod_counts >= (expected_count - tolerance)].index

    print(f"PODs with complete data: {len(complete_pods)} out of {len(pod_counts)}")
    
    if len(complete_pods) == 0:
        return pd.DataFrame(), pd.DataFrame()

    # Filter to complete PODs
    df_corr = df_full[df_full['pod'].isin(complete_pods)].copy()
    del df_full
    gc.collect()

    # Ensure correct column names
    if 'eValueNoLoss' in df_corr.columns:
        df_corr = df_corr.rename(columns={"eValueNoLoss": "value"})

    # Sort for rolling calculations
    df_corr = df_corr.sort_values(['pod', 'time']).reset_index(drop=True)

    # Parallel vectorized 24h rolling average
    print(f"Computing 24h rolling average ({N_WORKERS} workers, {len(df_corr['pod'].unique())} PODs)...")
    global _worker_df_corr
    _worker_df_corr = df_corr          # expose to workers via fork CoW

    pod_groups = [list(x) for x in np.array_split(df_corr['pod'].unique(), N_WORKERS)]

    ctx = mp.get_context('fork')
    with ctx.Pool(N_WORKERS) as pool:
        # Workers are forked here — they inherit _worker_df_corr via CoW.
        # Drop parent's references immediately so parent RSS shrinks while workers run.
        _worker_df_corr = None
        del df_corr
        gc.collect()
        results = pool.map(_rolling_chunk_worker, pod_groups)

    df_corr = pd.concat(results, ignore_index=True)
    del results
    gc.collect()
    _log_mem("after rolling average")

    # Resample to 4h average
    print("Resampling to 4h average...")
    df_corr = df_corr.set_index('time')
    
    df_resampled_to_exp = (df_corr.groupby('pod')
                        .resample('4h')
                        .agg({
                            'value': 'mean',
                            'value_24': 'mean',
                            'x': 'first',
                            'y': 'first',
                            'pot_contr': 'first',
                            'ccontract': 'first',
                        }))
    
    # Save resampled data
    print(f"Saving resampled data to {preExportData}")
    df_resampled_to_exp.to_csv(preExportData)
    
    # Create df_resampled for further processing
    df_resampled = df_corr.reset_index()
    df_resampled['hour'] = df_resampled['time'].dt.hour
    
    return df_resampled, df_resampled_to_exp

print("=== FULL MODE: Complete processing with resampling ===")

# Check for existing CSVs (original logic)
expanded_entries = []
for entry in entries:
    if len(entry) == 4 and entry.isdigit():
        year_months = [f"{entry}{month:02d}" for month in range(1, 13)]
        expanded_entries.extend(year_months)
    else:
        expanded_entries.append(entry)

# Check existing CSVs logic (keeping original)
expected_csv_patterns = []
for entry in expanded_entries:
    expected_csv_patterns.append(f"resampled_data_full_{entry}_*.csv")

existing_csvs = []
for pattern in expected_csv_patterns:
    matching_files = glob(pattern)
    existing_csvs.extend(matching_files)

existing_csvs = sorted(list(set(existing_csvs)))

# ... (keep the rest of the CSV checking logic from original code)

# Initialize result storage
result_chunks = []

# Process each entry with full processing
for entry in entries:
    print(f"\nProcessing entry: {entry}")
    entry_files = sorted(Path(path).glob(f'{entry}*'))
    
    for month_file in entry_files:
        print(f"Processing file: {month_file}")
        
        try:
            processed_data = process_chunk_efficiently(
                pd.read_parquet(month_file), pod_corrections, dem, pod_cc_map
            )
            
            if len(processed_data) > 0:
                preExportData = f"resampled_data_full_{entry}_{month_file.stem}.csv"
                df_resampled, df_resampled_to_exp = process_full_month_pods_efficiently(
                    processed_data, preExportData
                )
                
                if len(df_resampled) > 0:
                    result_chunks.append(df_resampled)
                
                del df_resampled, df_resampled_to_exp
            
            del processed_data
            gc.collect()
            
        except Exception as e:
            print(f"Error processing {month_file}: {e}")
            continue

# Combine results and continue with original analysis
if result_chunks:
    points_full = pd.concat(result_chunks, axis=0, ignore_index=True)
    del result_chunks
    gc.collect()

    print(f"Final combined dataset: {len(points_full)} records")

    # Continue with original analysis logic...
    df = points_full
    df['time'] = pd.to_datetime(df['time'])
    df_filtered = df[(df['time'].dt.year >= 2020) & (df['time'].dt.year <= 2024)].copy()
    
    # ... (rest of original analysis)

print(f"\nTotal execution time: {time.time() - start_time:.2f} seconds")
