import pandas as pd
import numpy as np
import holidays
import cyclic_encoding


def _load_and_pivot(filename, excluded_context_vars=None):
    """Load a cluster CSV and return (result_pivot, time_rows) WITHOUT normalization."""
    demonstrations = pd.read_csv(filename, index_col=[0], header=[0, 1], skipinitialspace=True)
    demonstrations = demonstrations.iloc[:, 0:len(demonstrations.T)-1]

    _n_ts = int((demonstrations.columns.get_level_values(0) == 'val').sum())
    time_rows = demonstrations.iloc[0, :].T.reset_index().T.reset_index(drop=True)
    time_rows = pd.to_datetime(time_rows.iloc[1, 0:_n_ts])
    time_rows = pd.concat((time_rows, time_rows.T.apply(lambda x: pd.Series(cyclic_encoding.cyclic_encode(x.hour)))), axis=1)
    time_rows = pd.concat((time_rows, time_rows.iloc[:,0].apply(lambda x: x.date())), axis=1)
    italian_holidays = holidays.country_holidays('IT')
    time_rows = pd.concat((time_rows, time_rows.iloc[:,0].apply(lambda date: 0 if date.weekday() > 5 or date in italian_holidays else 1)), axis=1)
    time_rows = time_rows.iloc[:,1:].reset_index(drop=True)
    time_rows.iloc[:,2] = pd.to_datetime(time_rows.iloc[:,2]).dt.dayofyear
    time_rows = pd.concat((time_rows, np.sin(2 * np.pi * pd.to_numeric(time_rows.iloc[:,2], errors='coerce') / 365),
                                        np.cos(2 * np.pi * pd.to_numeric(time_rows.iloc[:,2], errors='coerce') / 365)), axis=1)
    time_rows.columns = ["h_enc1", "h_enc2", "d", "d_type", "d_enc1", "d_enc2"]
    time_rows = time_rows.drop("d", axis=1)

    df = demonstrations.iloc[2:].copy()
    df = df.rename(columns={df.columns[0]: 'pod'})
    df = df.reset_index()

    _excl = excluded_context_vars or set()
    context_cols = [col for col in df.columns if not col[0].startswith(('UTCI', 'val')) and col[0] != 'pod'
                    and col[0] not in _excl]

    utci_cols = [col[1] for col in df.columns if col[0].startswith('UTCI')]
    val_cols  = [col[1] for col in df.columns if col[0].startswith('val')]

    utci_data = df.loc[:, df.columns.get_level_values(0) == 'UTCI']
    utci_df = pd.concat([df[('pod', '')], utci_data], axis=1)
    utci_df.columns = ['pod'] + list(utci_cols)
    utci_long = utci_df.melt(id_vars='pod', var_name='time', value_name='value')
    utci_long['variable'] = 'UTCI'

    val_data = df.loc[:, df.columns.get_level_values(0) == 'val']
    val_df = pd.concat([df[('pod', '')], val_data], axis=1)
    val_df.columns = ['pod'] + list(val_cols)
    val_long = val_df.melt(id_vars='pod', var_name='time', value_name='value')
    val_long['variable'] = 'val'

    unique_ctx_var_names = list(dict.fromkeys(col[0] for col in context_cols))
    _ctx_parts = []
    for _ctx_var in unique_ctx_var_names:
        _ctx_data = df.loc[:, df.columns.get_level_values(0) == _ctx_var]
        _ctx_df = pd.concat([df[('pod', '')], _ctx_data], axis=1)
        _ctx_df.columns = ['pod'] + [col[1] for col in df.columns if col[0] == _ctx_var]
        _ctx_part = _ctx_df.melt(id_vars='pod', var_name='time', value_name='value')
        _ctx_part['variable'] = _ctx_var
        _non_null_vals = _ctx_part['value'].dropna()
        if pd.to_numeric(_non_null_vals, errors='coerce').isna().any():
            continue
        _ctx_parts.append(_ctx_part)
    context_long = pd.concat(_ctx_parts, ignore_index=True) if _ctx_parts else pd.DataFrame(columns=['pod', 'time', 'value', 'variable'])

    result = pd.concat([utci_long, val_long, context_long], ignore_index=True)
    result['time'] = pd.to_datetime(result['time'])
    result['value'] = pd.to_numeric(result['value'])
    result = result[['pod', 'time', 'variable', 'value']].sort_values(['pod', 'time', 'variable']).reset_index(drop=True)

    _utci_mask = result['variable'] == 'UTCI'
    _utci_rolling = (result[_utci_mask]
                     .groupby('pod')['value']
                     .transform(lambda x: x.rolling(window=6, min_periods=1).mean()))
    result['value_24h_mean'] = result['value']
    result.loc[_utci_mask, 'value_24h_mean'] = _utci_rolling

    result_utci24 = result[_utci_mask].copy()
    result_utci24['variable'] = 'UTCI24'
    result_utci24['value'] = result_utci24['value_24h_mean']
    result_utci24 = result_utci24.drop('value_24h_mean', axis=1)
    result = result.drop('value_24h_mean', axis=1)

    _val_mask = result['variable'] == 'val'
    val_lag_parts = []
    for _lag in range(1, 5):
        _lag_data = result[_val_mask].copy()
        _lag_data['variable'] = f'val_lag{_lag}'
        _lag_data['value'] = (_lag_data.sort_values(['pod', 'time'])
                              .groupby('pod')['value']
                              .shift(_lag)
                              .fillna(0))
        val_lag_parts.append(_lag_data)

    result = pd.concat([result, result_utci24] + val_lag_parts, ignore_index=True)
    result = result.sort_values(['pod', 'time', 'variable']).reset_index(drop=True)
    result = result.pivot_table(index=["pod", "variable"], columns="time", values="value")

    return result, time_rows


def demonstrations_to_airl(filename_or_list, standardize, reference=None, pun_data=None,
                           excluded_context_vars=None):
    """
    filename_or_list: a single CSV path (str) or list of CSV paths.

    When a list is given, normalization stats are computed from all periods combined,
    then applied uniformly to each period's data. This ensures consistent observation
    scaling across periods for the AIRL discriminator.

    Returns a list of 6 elements (backward-compatible: indices 0-4 unchanged):
      [0] result           – primary period, normalized with combined stats
      [1] time_rows        – primary period
      [2] time_rows_stats  – combined across all periods
      [3] result_stats     – combined across all periods
      [4] original_bounds  – combined across all periods
      [5] extra_periods    – list of (result, time_rows) for periods 1+ (empty for single file)
    """
    filenames = [filename_or_list] if isinstance(filename_or_list, str) else list(filename_or_list)

    # --- Load all periods (un-normalized) ---
    all_pivots = [_load_and_pivot(fn, excluded_context_vars) for fn in filenames]

    # --- Optionally replace total_bill_cost with daily PUN price (€/kWh) ---
    if pun_data is not None:
        _new_pivots = []
        for pivot, tr in all_pivots:
            _bill_mask = pivot.index.get_level_values('variable') == 'total_bill_cost'
            if _bill_mask.any():
                timestamps = pivot.columns
                _daily_ts = pd.to_datetime(timestamps).normalize()
                _pun_aligned = pun_data.reindex(_daily_ts).ffill().bfill().values
                pivot = pivot.copy()
                pivot.loc[_bill_mask] = np.tile(_pun_aligned, (_bill_mask.sum(), 1))
            _new_pivots.append((pivot, tr))
        all_pivots = _new_pivots

    # --- Combined original_bounds and result_stats ---
    all_var_values: dict[str, list] = {}
    for pivot, _ in all_pivots:
        for var_name, group in pivot.groupby(level="variable"):
            flat = group.values.flatten()
            all_var_values.setdefault(var_name, []).append(flat[~np.isnan(flat)])

    original_bounds = {}
    result_stats = {}
    for var_name, arrays in all_var_values.items():
        combined = np.concatenate(arrays)
        original_bounds[var_name] = {'min': float(combined.min()), 'max': float(combined.max())}
        if standardize:
            result_stats[var_name] = {'mean': float(combined.mean()), 'std': float(combined.std())}
        else:
            result_stats[var_name] = {'min': float(combined.min()), 'max': float(combined.max())}

    # --- Combined time_rows_stats ---
    all_time_rows_combined = pd.concat([tr for _, tr in all_pivots], ignore_index=True)
    time_rows_stats = {}
    if standardize:
        for col in all_time_rows_combined.columns:
            time_rows_stats[col] = {
                'mean': float(all_time_rows_combined[col].mean()),
                'std':  float(all_time_rows_combined[col].std()),
            }
    else:
        for col in all_time_rows_combined.columns:
            time_rows_stats[col] = {
                'min': float(all_time_rows_combined[col].min()),
                'max': float(all_time_rows_combined[col].max()),
            }

    # --- Apply combined stats to each period ---
    _var_order = {'val': 0, 'val_lag1': 1, 'val_lag2': 2, 'val_lag3': 3, 'val_lag4': 4,
                  'UTCI': 5, 'UTCI24': 6}

    def _apply_stats(pivot, time_rows_raw):
        tr = time_rows_raw.copy()
        if standardize:
            for col in tr.columns:
                s = time_rows_stats[col]
                tr[col] = (tr[col] - s['mean']) / s['std']
        else:
            for col in tr.columns:
                s = time_rows_stats[col]
                tr[col] = (tr[col] - s['min']) / (s['max'] - s['min'])

        res = pivot.copy()
        if standardize:
            for var_name, s in result_stats.items():
                mask = res.index.get_level_values('variable') == var_name
                res.loc[mask] = (res.loc[mask] - s['mean']) / s['std']
        else:
            for var_name, s in result_stats.items():
                mask = res.index.get_level_values('variable') == var_name
                res.loc[mask] = (res.loc[mask] - s['min']) / (s['max'] - s['min'])

        res = res.sort_values(
            by=['pod', 'variable'],
            key=lambda col: col.map(lambda x: (_var_order.get(x, 7), x))
                            if col.name == 'variable' else col,
        ).fillna(0)

        return res, tr

    normalized = [_apply_stats(pivot, tr) for pivot, tr in all_pivots]

    primary_result, primary_time_rows = normalized[0]
    extra_periods = normalized[1:]

    return [primary_result, primary_time_rows, time_rows_stats, result_stats, original_bounds, extra_periods]
