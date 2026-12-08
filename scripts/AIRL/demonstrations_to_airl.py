import pandas as pd
import numpy as np
import holidays
import cyclic_encoding


# Physical window (in hours) of the rolling mean that produces UTCI24.
_UTCI24_WINDOW_HOURS = 24
# Physical history horizon (in hours) preserved by the val_lag* features.
# At 4-hour resolution this yields 4 lags (the historical default); at hourly
# resolution it yields 16 lags, keeping the same 16 h of consumption history.
_LAG_HISTORY_HOURS = 16
# Hold-out split: candidate stratified draws scored for balance, and the rounding
# applied to the stratification statistic so the split is reproducible from either
# demonstrations_to_airl or the cheap pod_mean_val_from_file path.
_SPLIT_CANDIDATES = 200
_STRATA_DECIMALS = 6


def _infer_steps_per_day(timestamps, default=6):
    """Infer the number of sampling steps per day from a DatetimeIndex.

    Returns `default` if the index has fewer than two evenly-spaced entries or
    if the inferred step does not evenly divide a day.
    """
    ts = pd.DatetimeIndex(timestamps)
    if len(ts) >= 2:
        median_delta = pd.Series(ts).diff().dropna().median()
        if pd.notna(median_delta) and median_delta > pd.Timedelta(0):
            steps = int(round(pd.Timedelta(days=1) / median_delta))
            if steps >= 1 and abs(pd.Timedelta(hours=24) / steps - median_delta) < pd.Timedelta(minutes=1):
                return steps
    return default


def _load_and_pivot(filename, excluded_context_vars=None):
    """Load a cluster CSV and return (base_pivot, time_rows, steps_per_day).

    base_pivot contains only the raw CSV variables (val, UTCI, context). UTCI24
    and val_lag* are derived later in demonstrations_to_airl so that the lag
    count can be chosen consistently across combined periods.
    """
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

    pivot = result.pivot_table(index=["pod", "variable"], columns="time", values="value")
    steps_per_day = _infer_steps_per_day(pivot.columns)

    return pivot, time_rows, steps_per_day


def _as_variable_block(block, var_name):
    """Re-tag a (pod x time) block with a new 'variable' index level."""
    out = block.copy()
    out.index = pd.MultiIndex.from_product([block.index, [var_name]], names=['pod', 'variable'])
    return out


def _time_axis_runs(columns, steps_per_day):
    """Describe the contiguity of a pivot's time axis.

    Returns (run, segments):
      run[j]   number of consecutive expected-length steps immediately preceding
               column j, so val_lag<k> at column j is physically meaningful only
               where run[j] >= k.
      segments list of slices covering maximal runs of contiguous columns.

    UTCI24 and val_lag* are computed by positional rolling/shift, which cannot see
    holes in the time axis: without this, the first steps after a gap would inherit
    a "history" from before it. For a gap-free axis run[j] == j and there is a
    single segment, so the outputs are unchanged.
    """
    ts = pd.DatetimeIndex(columns)
    expected = (pd.Timedelta(hours=24) / steps_per_day).to_timedelta64()
    contiguous = np.zeros(len(ts), dtype=bool)
    if len(ts) > 1:
        contiguous[1:] = np.diff(ts.to_numpy()) == expected

    run = np.zeros(len(ts), dtype=np.int64)
    for j in range(1, len(ts)):
        run[j] = run[j - 1] + 1 if contiguous[j] else 0

    breaks = [0] + list(np.flatnonzero(~contiguous[1:]) + 1) + [len(ts)]
    segments = [slice(a, b) for a, b in zip(breaks[:-1], breaks[1:]) if b > a]
    return run, segments


def _add_derived_variables(pivot, steps_per_day, n_lags):
    """Add UTCI24 (rolling mean over steps_per_day) and val_lag1..val_lagN rows.

    Computed in wide (pod x time) format: at hourly resolution this avoids
    materialising n_lags full-length melted copies of the val series, which is
    a significant memory saving when n_lags grows (e.g. 16 lags hourly).

    Both derived families respect holes in the time axis (see :func:`_time_axis_runs`):
    the rolling UTCI24 mean restarts at each hole, and a val_lag is zeroed wherever
    the step it would reach back to lies on the far side of one. A gap-free file —
    every period produced by the current smartmeter_clustering.py* scripts — is
    unaffected.
    """
    variables = set(pivot.index.get_level_values('variable'))
    blocks = []
    run, segments = _time_axis_runs(pivot.columns, steps_per_day)
    if len(segments) > 1:
        print(f"[demonstrations_to_airl] time axis has {len(segments) - 1} gap(s); "
              f"UTCI24 restarts at each and val_lag* is zeroed across them.")

    if 'UTCI' in variables:
        utci = pivot.xs('UTCI', level='variable')
        window = max(1, int(round(_UTCI24_WINDOW_HOURS * steps_per_day / 24.0)))
        # Roll over the time axis via transpose, avoiding the deprecated axis= kwarg.
        if len(segments) == 1:
            utci24 = utci.T.rolling(window=window, min_periods=1).mean().T
        else:
            utci24 = pd.concat(
                [utci.iloc[:, sl].T.rolling(window=window, min_periods=1).mean().T
                 for sl in segments], axis=1)
        blocks.append(_as_variable_block(utci24, 'UTCI24'))

    if 'val' in variables:
        val = pivot.xs('val', level='variable')
        for lag in range(1, n_lags + 1):
            lagged = val.T.shift(lag).fillna(0).T
            stale = np.flatnonzero(run < lag)
            if stale.size:
                lagged.iloc[:, stale] = 0.0
            blocks.append(_as_variable_block(lagged, f'val_lag{lag}'))

    if not blocks:
        return pivot
    return pd.concat([pivot] + blocks)


def normalize_pod_id(pod):
    """Canonical string form of a pod id (drops a trailing ``.0`` float suffix)."""
    s = str(pod).strip()
    return s[:-2] if s.endswith(".0") else s


def _data_start_row(filename, col0=None):
    """Raw CSV line index of the first pod row as :func:`_load_and_pivot` sees it.

    pandas swallows the two header rows (and the index-name row, when present)
    when the file is read with header=[0, 1]; the extra +2 mirrors
    ``demonstrations.iloc[2:]`` in :func:`_load_and_pivot`, which drops two more
    rows. Probing with nrows=1 keeps this exact without parsing the file.
    """
    if col0 is None:
        col0 = pd.read_csv(filename, header=None, usecols=[0], dtype=str,
                           keep_default_na=False).iloc[:, 0].tolist()
    probe = pd.read_csv(filename, index_col=[0], header=[0, 1],
                        skipinitialspace=True, nrows=1)
    first = str(probe.index[0])
    try:
        return col0.index(first) + 2, col0
    except ValueError:
        raise ValueError(f"[_data_start_row] could not locate the first data row of {filename}")


def pod_ids_from_file(filename):
    """Pod ids of a cluster CSV, exactly as :func:`_load_and_pivot` sees them.

    Reads only the first CSV column instead of parsing the whole (variable, time)
    block, so deriving a hold-out split from a large hourly cluster file costs a
    few MB rather than a full melt/pivot.
    """
    start, col0 = _data_start_row(filename)
    return [normalize_pod_id(p) for p in col0[start:]]


def pod_mean_val_from_file(filename):
    """{pod id -> mean raw consumption} for a cluster CSV, reading only the val block.

    Used to reproduce the consumption-stratified hold-out split (see
    :func:`split_pods`) outside demonstrations_to_airl without paying for a full
    melt/pivot. usecols is legal here because the file is re-read with a flat
    header after the level-0 row has been inspected separately.
    """
    level0 = pd.read_csv(filename, header=None, nrows=1, dtype=str,
                         keep_default_na=False).iloc[0].tolist()
    val_cols = [i for i, c in enumerate(level0) if c == 'val']
    if not val_cols:
        raise ValueError(f"[pod_mean_val_from_file] no 'val' columns in {filename}")
    start, col0 = _data_start_row(filename)
    block = pd.read_csv(filename, header=None, skiprows=start, usecols=[0] + val_cols,
                        dtype={0: str}, keep_default_na=True)
    pods = [normalize_pod_id(p) for p in block.iloc[:, 0]]
    means = pd.to_numeric(block.iloc[:, 1:].stack(), errors='coerce').unstack().mean(axis=1)
    return dict(zip(pods, means.to_numpy(dtype=float)))


def split_pods(pod_ids, frac=0.10, seed=42, strata_values=None):
    """Deterministically split pod ids into (train_pods, holdout_pods).

    Pod ids are compared as strings so the split is identical regardless of
    whether the CSV stored them as ints or strings. The held-out set always
    contains at least one pod and never the whole population.

    strata_values: optional {pod id -> float} (mean consumption) used to balance
        the two groups. When given, the split is a stratified systematic sample
        rather than a simple random one: pods are ranked by the statistic, the
        ranking is cut into n_holdout contiguous bins of equal size, and exactly
        one pod is drawn at random from each bin. The held-out set therefore
        spans the whole consumption distribution by construction, instead of
        being balanced only in expectation - which matters at frac=0.10, where a
        simple random draw can easily land a holdout several percent off the
        training mean and confound a model comparison.

        Note this makes the hold-out a systematic rather than simple random
        sample of households: it lowers the variance of the train-vs-holdout
        comparison, but the spread of scores across held-out households slightly
        understates what a fresh random sample of households would show.

        Pods with a missing or non-finite statistic are ranked last, in id order,
        so the split stays deterministic.
    """
    pods = sorted({normalize_pod_id(p) for p in pod_ids})
    n = len(pods)
    if n < 2 or frac <= 0:
        return set(pods), set()
    n_holdout = int(round(frac * n))
    n_holdout = max(1, min(n_holdout, n - 1))
    rng = np.random.default_rng(seed)

    if strata_values:
        # Rounded so the ranking cannot be flipped by float-summation noise between
        # the loader's pivot-based mean and pod_mean_val_from_file's row mean.
        sv = {normalize_pod_id(k): (round(float(v), _STRATA_DECIMALS)
                                    if v is not None and np.isfinite(v) else np.nan)
              for k, v in strata_values.items()}

        def _rank_key(p):
            v = sv.get(p, np.nan)
            if not np.isfinite(v):
                return (1, 0.0, p)      # unknown consumption -> ranked last
            return (0, v, p)            # id breaks ties deterministically

        ordered = sorted(pods, key=_rank_key)
        vals   = np.array([sv.get(p, np.nan) for p in ordered], dtype=float)
        finite = np.isfinite(vals)
        scale  = float(np.std(vals[finite])) if finite.any() else 0.0
        bins   = np.array_split(np.arange(n), n_holdout)

        # One pod per bin guarantees the hold-out spans the whole distribution, but
        # with a heavy right tail the *mean* can still swing on which pod the top bin
        # gives up. Draw several candidate splits and keep the best-balanced one
        # (rerandomisation); deterministic, since every draw comes from the seeded rng.
        best, best_score = None, np.inf
        for _ in range(_SPLIT_CANDIDATES if scale > 0 else 1):
            pick = np.array([b[rng.integers(0, len(b))] for b in bins])
            if scale <= 0:
                best = pick
                break
            mask = np.zeros(n, dtype=bool)
            mask[pick] = True
            h, t = vals[mask & finite], vals[~mask & finite]
            if h.size == 0 or t.size == 0:
                continue
            score = (abs(h.mean() - t.mean()) + abs(np.median(h) - np.median(t))) / scale
            if score < best_score:
                best_score, best = score, pick
        if best is None:                       # every candidate degenerate
            best = np.array([b[0] for b in bins])
        holdout = {ordered[int(i)] for i in best}
    else:
        perm = rng.permutation(n)
        holdout = {pods[i] for i in perm[:n_holdout]}

    train = set(pods) - holdout
    return train, holdout


def describe_split_balance(train_pods, holdout_pods, strata_values):
    """Compare the two groups on the per-pod statistic used to stratify.

    Returns a dict of summary numbers (means, medians, and the relative gap in
    means) so callers can print it and log it alongside the run.
    """
    if not strata_values:
        return {}
    sv = {normalize_pod_id(k): v for k, v in strata_values.items()}

    def _vals(group):
        a = np.array([sv[normalize_pod_id(p)] for p in group
                      if normalize_pod_id(p) in sv], dtype=float)
        return a[np.isfinite(a)]

    t, h = _vals(train_pods), _vals(holdout_pods)
    if t.size == 0 or h.size == 0:
        return {}
    rel = abs(float(h.mean()) - float(t.mean())) / abs(float(t.mean())) if t.mean() else float('nan')
    return {'train_mean_val': float(t.mean()), 'holdout_mean_val': float(h.mean()),
            'train_median_val': float(np.median(t)), 'holdout_median_val': float(np.median(h)),
            'mean_val_rel_gap': rel}


def filter_pivot_pods(pivot, keep_pods=None, exclude_pods=None):
    """Restrict a (pod, variable) pivot to, or away from, the given pod ids.

    Pod ids are normalised to strings, matching :func:`split_pods`.
    """
    if not keep_pods and not exclude_pods:
        return pivot
    pods = pd.Index([normalize_pod_id(p) for p in pivot.index.get_level_values('pod')])
    mask = np.ones(len(pods), dtype=bool)
    if keep_pods:
        mask &= pods.isin({normalize_pod_id(p) for p in keep_pods})
    if exclude_pods:
        mask &= ~pods.isin({normalize_pod_id(p) for p in exclude_pods})
    return pivot[mask]


def demonstrations_to_airl(filename_or_list, standardize, reference=None, pun_data=None,
                           excluded_context_vars=None, n_lags=None,
                           keep_pods=None, exclude_pods=None,
                           holdout_frac=None, holdout_seed=42, holdout_role=None,
                           only_primary=False):
    """
    filename_or_list: a single CSV path (str) or list of CSV paths.

    When a list is given, normalization stats are computed from all periods combined,
    then applied uniformly to each period's data. This ensures consistent observation
    scaling across periods for the AIRL discriminator.

    n_lags: number of val history lags to expose as val_lag1..val_lagN. When None
        (default) it is inferred from the data resolution so as to preserve a 16 h
        history horizon (4 lags at 4-hour resolution, 16 lags at hourly resolution).

    Pod hold-out: keep_pods restricts every period to the given pod ids, while
        exclude_pods removes them. When holdout_frac is given, the split is derived
        from the union of pods across all loaded periods via :func:`split_pods`, and
        holdout_role selects which side is kept ('train' excludes the held-out pods,
        'holdout' keeps only them).

        IMPORTANT: normalization statistics are always computed from the FULL pod
        population of the loaded file(s); the pod filter is applied afterwards. The
        scaler is therefore a property of the data files alone, so the expert
        demonstrations, the EnerConsHouse environment and a frozen reward net all
        share one observation scaling no matter which pod subset each of them uses.
        Making the stats depend on the subset silently de-synchronises the AIRL
        discriminator (expert obs scaled one way, policy obs another).

    only_primary: still reads every listed file and still derives the combined
        normalization stats from all of them, but returns an empty extra_periods and
        skips normalizing periods 1+. Use it when only the first period's data is
        needed (e.g. EnerConsHouse), to avoid holding one normalized copy per period.

    Returns a list of 7 elements (indices 0-5 unchanged for backward compatibility):
      [0] result           – primary period, normalized with combined stats
      [1] time_rows        – primary period
      [2] time_rows_stats  – combined across all periods
      [3] result_stats     – combined across all periods
      [4] original_bounds  – combined across all periods
      [5] extra_periods    – list of (result, time_rows) for periods 1+ (empty for single file)
      [6] meta             – {'steps_per_day': int, 'n_lags': int,
                              'train_pods': set|None, 'holdout_pods': set|None,
                              'holdout_frac': float|None, 'holdout_seed': int,
                              'split_balance': dict}
    """
    filenames = [filename_or_list] if isinstance(filename_or_list, str) else list(filename_or_list)

    # --- Load all periods (un-normalized base variables) ---
    all_base = [_load_and_pivot(fn, excluded_context_vars) for fn in filenames]

    # --- Optional deterministic pod hold-out ---
    # Only the pod *selection* is decided here; the filter itself is applied further
    # down, after the normalization stats have been computed on all pods (see the
    # docstring).
    train_pods = holdout_pods = None
    split_balance = {}
    if holdout_frac is not None and holdout_frac > 0:
        _all_pods = set()
        # Mean raw consumption per pod, pooled over periods, used to balance the two
        # groups. all_base is still un-normalized here, so this is kWh/h, not z-scores.
        _val_sum = _val_cnt = None
        for _pivot, _, _ in all_base:
            _all_pods.update(_pivot.index.get_level_values('pod').unique())
            if 'val' in set(_pivot.index.get_level_values('variable')):
                _v = _pivot.xs('val', level='variable')
                _s, _c = _v.sum(axis=1), _v.notna().sum(axis=1)
                _val_sum = _s if _val_sum is None else _val_sum.add(_s, fill_value=0)
                _val_cnt = _c if _val_cnt is None else _val_cnt.add(_c, fill_value=0)
        _strata = None
        if _val_sum is not None:
            _strata = (_val_sum / _val_cnt.replace(0, np.nan)).to_dict()

        train_pods, holdout_pods = split_pods(_all_pods, frac=holdout_frac, seed=holdout_seed,
                                              strata_values=_strata)
        if holdout_role == 'train':
            exclude_pods = set(holdout_pods)
        elif holdout_role == 'holdout':
            keep_pods = set(holdout_pods)
        print(f"[demonstrations_to_airl] pod hold-out: {len(holdout_pods)}/{len(train_pods)+len(holdout_pods)} "
              f"held out (frac={holdout_frac}, seed={holdout_seed}, role={holdout_role}, "
              f"{'stratified by mean consumption' if _strata else 'unstratified - no val column'})")
        split_balance = describe_split_balance(train_pods, holdout_pods, _strata)
        if split_balance:
            print(f"[demonstrations_to_airl]   mean val  train={split_balance['train_mean_val']:.4f}  "
                  f"holdout={split_balance['holdout_mean_val']:.4f}  "
                  f"(gap {split_balance['mean_val_rel_gap']:.2%});  median "
                  f"train={split_balance['train_median_val']:.4f}  "
                  f"holdout={split_balance['holdout_median_val']:.4f}")
    elif keep_pods is not None:
        holdout_pods = {normalize_pod_id(p) for p in keep_pods}

    # --- Resolve resolution and lag count (shared across all periods) ---
    steps_per_day = all_base[0][2]
    for _, _, _spd in all_base[1:]:
        if _spd != steps_per_day:
            print(f"[demonstrations_to_airl] WARNING: inconsistent steps_per_day across periods "
                  f"({steps_per_day} vs {_spd}); using {steps_per_day}.")
    if n_lags is None:
        n_lags = max(1, int(round(_LAG_HISTORY_HOURS * steps_per_day / 24.0)))
    n_lags = int(n_lags)
    print(f"[demonstrations_to_airl] steps_per_day={steps_per_day}, n_lags={n_lags}")

    # --- Derive UTCI24 / val_lag* and optionally replace bill cost with daily PUN ---
    all_pivots = []
    for _pivot, _tr, _spd in all_base:
        if pun_data is not None:
            _bill_mask = _pivot.index.get_level_values('variable') == 'total_bill_cost'
            if _bill_mask.any():
                timestamps = _pivot.columns
                _daily_ts = pd.to_datetime(timestamps).normalize()
                _pun_aligned = pun_data.reindex(_daily_ts).ffill().bfill().values
                _pivot = _pivot.copy()
                _pivot.loc[_bill_mask] = np.tile(_pun_aligned, (_bill_mask.sum(), 1))
        all_pivots.append((_add_derived_variables(_pivot, steps_per_day, n_lags), _tr))
    # _add_derived_variables concatenates into a fresh frame, so the base pivots are now
    # a duplicate copy of the data; drop them before the stats pass.
    del all_base, _pivot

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

    # --- Pod filter (AFTER the stats, so the scaler does not depend on the subset) ---
    if keep_pods is not None or exclude_pods is not None:
        all_pivots = [(filter_pivot_pods(_p, keep_pods, exclude_pods), _tr)
                      for _p, _tr in all_pivots]
        _kept = sum(_p.index.get_level_values('pod').nunique() for _p, _ in all_pivots)
        print(f"[demonstrations_to_airl] pods after filter: {_kept}")
        if _kept == 0:
            raise ValueError(
                "[demonstrations_to_airl] pod filter removed every pod; check that the "
                "held-out pod ids exist in the requested file(s)."
            )

    # --- Apply combined stats to each period ---
    _var_order = {'val': 0}
    for _lag in range(1, n_lags + 1):
        _var_order[f'val_lag{_lag}'] = _lag
    _var_order['UTCI'] = n_lags + 1
    _var_order['UTCI24'] = n_lags + 2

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
            key=lambda col: col.map(lambda x: (_var_order.get(x, n_lags + 3), x))
                            if col.name == 'variable' else col,
        ).fillna(0)

        return res, tr

    if only_primary:
        # Stats are already combined across every period; drop the extra periods before
        # the (memory-hungry) normalized copies are built.
        all_pivots = all_pivots[:1]

    normalized = [_apply_stats(pivot, tr) for pivot, tr in all_pivots]

    primary_result, primary_time_rows = normalized[0]
    extra_periods = normalized[1:]

    return [primary_result, primary_time_rows, time_rows_stats, result_stats, original_bounds, extra_periods,
            {'steps_per_day': steps_per_day, 'n_lags': n_lags,
             'train_pods': train_pods, 'holdout_pods': holdout_pods,
             'holdout_frac': holdout_frac, 'holdout_seed': holdout_seed,
             'split_balance': split_balance}]


def dynamic_prefix_length(var_order):
    """Number of leading observation features that are time-varying dynamics.

    The canonical EnerConsHouse observation layout is
    [val, val_lag1..N, UTCI?, UTCI24?, time_features(5), context...].
    """
    length = 0
    for v in var_order:
        if v == 'val' or str(v).startswith('val_lag') or v in ('UTCI', 'UTCI24'):
            length += 1
        else:
            break
    return length


def build_trajectories_from_result(result, time_rows, excluded_vars=None, legacy_obs_order=False,
                                   skip_first_pod=True):
    """Build AIRL Trajectory objects from a single demonstrations_to_airl result.

    The default observation layout matches EnerConsHouse:
        [val, val_lag1..N, UTCI?, UTCI24?, time_features(5), context...]

    legacy_obs_order=True reproduces the historical layout, in which the five
    time features were inserted before UTCI24 (i.e. not matching the environment).

    skip_first_pod=True drops the first pod block (historical behaviour of
    train_airl.py / validate_period.py).
    """
    from imitation_loc.src.imitation.data.types import Trajectory

    if excluded_vars:
        mask = ~result.index.get_level_values('variable').isin(excluded_vars)
        result = result[mask]

    var_order = list(dict.fromkeys(result.index.get_level_values('variable')))

    if legacy_obs_order:
        n_lags = sum(1 for v in var_order if str(v).startswith('val_lag'))
        split = min(n_lags + 2, len(var_order))
    else:
        split = dynamic_prefix_length(var_order)

    trajectories = []
    col_indexes = range(0, len(result.iloc[0]))
    demo_len = result.index.get_level_values('variable').nunique()
    for i in range(1 if skip_first_pod else 0, int(len(result) / demo_len)):
        demo = result.iloc[i*demo_len:(i+1)*demo_len, :].reset_index(drop=True)
        demo.columns = col_indexes
        demo = pd.concat([demo.iloc[:split], time_rows.T, demo.iloc[split:]])
        actions = demo.iloc[0].diff().iloc[1:].to_numpy()
        actions = actions.reshape((len(actions), 1))
        demo = np.array(demo.to_numpy(), dtype=float)
        actions = np.array(actions, dtype=float)
        trajectories.append(Trajectory(obs=demo.T, acts=actions,
                            infos=actions.flatten(), terminal=True))
    return trajectories
