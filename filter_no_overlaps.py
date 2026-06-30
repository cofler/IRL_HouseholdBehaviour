
import pandas as pd
import numpy as np
from pathlib import Path
from os import listdir, environ
from os.path import isfile, join
import re

def filter_no_overlaps_vectorized(group):
    """
    Vectorized version of filter_no_overlaps with additional optimizations
    """
    if len(group) <= 1:
        return expand_dates_vectorized(group.iloc[0])
    
    # Sort by date_start once for the entire group
    group = group.sort_values('date_start').reset_index(drop=True)
    
    # Fixed vectorized overlap check using numpy arrays
    start_dates = group['date_start'].values[1:]
    end_dates = group['date_end'].values[:-1]
    if np.any(start_dates < end_dates):
        return None
    
    # Pre-calculate all date ranges at once
    all_start_dates = group['date_start'].values
    all_end_dates = group['date_end'].values
    
    # Pre-allocate arrays for better memory efficiency
    expanded_times = []
    expanded_data = {
        'ccontract': [],
        'pod': [],
        'x': [],
        'y': []
    }
    
    # Expand dates more efficiently
    for i in range(len(group)):
        dates = pd.date_range(all_start_dates[i], all_end_dates[i], freq='h')
        expanded_times.extend(dates)
        n_dates = len(dates)
        
        # Extend other columns efficiently
        expanded_data['ccontract'].extend([group.iloc[i]['ccontract']] * n_dates)
        expanded_data['pod'].extend([group.iloc[i]['pod']] * n_dates)
        expanded_data['x'].extend([group.iloc[i]['x']] * n_dates)
        expanded_data['y'].extend([group.iloc[i]['y']] * n_dates)
    
    # Create DataFrame once at the end
    expanded_data['time'] = expanded_times
    return pd.DataFrame(expanded_data)

def expand_dates_vectorized(row):
    """Vectorized helper function for single row expansion"""
    dates = pd.date_range(row['date_start'], row['date_end'], freq='h')
    n_dates = len(dates)
    return pd.DataFrame({
        'time': dates,
        'ccontract': [row['ccontract']] * n_dates,
        'pod': [row['pod']] * n_dates,
        'x': [row['x']] * n_dates,
        'y': [row['y']] * n_dates
    })

# Alternative version without parallel processing if needed
def filter_no_overlaps(dem_rest, i, period):
    """
    Simple version without parallel processing
    """
    
    dem_rest = dem_rest.sort_values(['pod', 'date_start'])
    output_path = Path(environ.get("IRL_SM_DEM_PROCESSING_DIR", "data/dem_processing"))
    unique_pods = dem_rest['pod'].unique()
    
    size = 10
    batch_n = 0 
    if listdir(output_path) is not None:
        batchfiles = [f for f in listdir(output_path) if isfile(join(output_path, f))]
        regex = re.compile(r'\d+')
        if batchfiles:
            batch_n = int(max([regex.search(f).group(0) for f in batchfiles]))
    batch_n += int(i)
    print(f"batch_n {batch_n}")
    
    # Get unique groups
    pod_batches = np.array_split(unique_pods, size)
    batch = pod_batches[batch_n]
   
    # Filter DataFrame for current batch of pods
    batch_df = dem_rest[dem_rest['pod'].isin(batch)]
    
    # Process this batch
    batch_result = batch_df.groupby('pod').apply(
        filter_no_overlaps_vectorized
    )

    batch_result['pod'] = batch_result['pod'].copy().astype(str)
    print(f"batch {i} file {period} number of pods {len(batch_result['pod'].unique())}")
    
    # Save batch result to csv file
    if not batch_result.empty:
        batch_file = output_path / f'batch_{str(batch_n)}_{period}.csv'
        batch_result.to_csv(batch_file)
        
   