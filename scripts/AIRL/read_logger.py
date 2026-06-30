# -*- coding: utf-8 -*-
"""
Created on Fri Jan 17 18:52:04 2025

@author: utente
"""

import pandas as pd
import re

def parse_training_logs(log_lines):
    """
    Parse training log lines and convert only mean reports to a DataFrame.
    Ignores raw reports and other output.
    
    Parameters:
    -----------
    log_lines : str or list
        Either a single string with newlines or a list of log lines
    
    Returns:
    --------
    pandas.DataFrame
        DataFrame with metrics from mean reports, each row representing one mean report
    """
    if isinstance(log_lines, str):
        log_lines = log_lines.split('\n')
    
    all_metrics = []
    current_metrics = None
    
    # Regular expression to match the metric lines
    metric_pattern = r'\|\s*([\w/]+)\s*\|\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*\|'
    mean_pattern = r'\|\s*mean/\s*\|'
    
    for line in log_lines:
        line = line.strip()
        
        # Check if this is the start of a mean report
        if re.match(mean_pattern, line):
            if current_metrics:  # Save previous mean report if exists
                all_metrics.append(current_metrics)
            current_metrics = {}
            continue
            
        # If we're in a mean report, process the metrics
        if current_metrics is not None:
            match = re.match(metric_pattern, line)
            if match:
                metric_name = match.group(1).strip()
                value = match.group(2).strip()
                
                # Convert value to float, handling scientific notation
                try:
                    value = float(value)
                    current_metrics[metric_name] = value
                except ValueError:
                    continue
            elif line.strip() == '' or all(c in '-' for c in line):
                # End of the current report
                if current_metrics:
                    all_metrics.append(current_metrics)
                current_metrics = None
    
    # Add the last metrics if exists
    if current_metrics:
        all_metrics.append(current_metrics)
    
    # Convert to DataFrame
    df = pd.DataFrame(all_metrics)
    
    # Add a report index column
    df.insert(0, 'report_index', range(len(df)))
    
    # Organize columns by category
    categories = ['disc', 'gen']
    column_order = ['report_index']
    for category in categories:
        column_order.extend([col for col in df.columns if col.startswith(category)])
    
    return df[column_order]

def process_realtime_logs(input_stream):
    """
    Process logs in real-time from an input stream (e.g., sys.stdin).
    
    Parameters:
    -----------
    input_stream : file object
        Input stream to read from (e.g., sys.stdin)
    
    Returns:
    --------
    pandas.DataFrame
        DataFrame with metrics from all mean reports
    """
    buffer = []
    for line in input_stream:
        buffer.append(line)
        
        # If we see a sequence of dashes, we might have completed a report
        if all(c in '-' for c in line.strip()):
            df = parse_training_logs(buffer)
            if not df.empty:
                yield df
            buffer = []