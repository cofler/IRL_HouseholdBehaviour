"""
Standalone out-of-sample validation script.

Loads a saved policy and evaluates it against a validation cluster file
(e.g. April data that was not used during training), computing the same
metrics as evaluate_hyperparams: Wasserstein distance, consumption error,
KS D-statistic, 4-hour and daily temporal correlation, and combined score.

When --training-cluster is given, it also runs a second, in-distribution pass:
the same policy evaluated on the held-out pods of --training-cluster itself
(the period it was trained on). This gives a same-period baseline to read the
--input (e.g. OOD) combined score against, with no retraining either way. The
two passes are independent — if one is skipped (missing file, no held-out pods
in that period, obs-dim mismatch, ...) the other still runs.

A validation period whose cluster file lacks the AC-detection features
(ac_slope_left / ac_slope_right / ac_spt — smartmeter_clustering.py only adds
them on its clustering pass) is completed from --training-cluster with each pod's
own value, so a policy trained with those features can still be validated there.
--no-ac-pad turns that off.

Usage:
    python validate_period.py -i <cluster_file_under_data/> --policy <path/to/best_xxx.zip>
                              [--standardize true]
                              [--training-cluster <training_cluster_under_data/>]

Multiple validation files can be combined with space-separated paths or
multiple -i flags (treated identically to train_airl.py's -i argument).
"""

import os
import re
import json
import numpy as np
import pandas as pd
import argparse

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from imitation_loc.src.imitation.util.util import make_vec_env
from imitation_loc.src.imitation.data.wrappers import RolloutInfoWrapper
from imitation_loc.src.imitation.data.types import Trajectory
from stable_baselines3_loc.stable_baselines3 import PPO
from demonstrations_to_airl import (demonstrations_to_airl, build_trajectories_from_result,
                                    dynamic_prefix_length, pod_ids_from_file, split_pods,
                                    normalize_pod_id, pod_mean_val_from_file)
from hyperparameter_evaluation import evaluate_hyperparams
from environment import EnerConsHouse
import environment as environment_module
import gymnasium as gym


# AC-detection features joined from data/ac_ownership_2021.csv. smartmeter_clustering.py
# adds them only on its DO_CLUSTERING pass, i.e. only to the cluster file it clusters on;
# every other period's file is rebuilt from that reference and carries AC_ownership alone.
# A policy trained on a cluster that has them therefore cannot be fed a validation period
# that does not, unless they are completed here.
_AC_SUMMER_VARS = ('ac_slope_left', 'ac_slope_right', 'ac_spt')


parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('-i', '--input',
    help='validation cluster file(s) under data/ (e.g. april_cluster.csv)',
    type=str, required=True, nargs='+')
parser.add_argument('--policy',
    help='path to saved policy zip (e.g. policies/best_xxx.zip)',
    type=str, required=True)
parser.add_argument('--standardize',
    help='standardize flag used during training (true/false)',
    type=lambda x: x.lower() in ('true', '1', 'yes'),
    default=True)
parser.add_argument('--training-cluster',
    help='training cluster file under data/ — used to identify which variables are missing '
         'in the validation cluster when obs dimensions do not match, and as the period for '
         'the in-distribution held-out validation',
    type=str, default=None)
parser.add_argument('--n_lags', type=int, default=None,
    help='Number of val history lags (val_lag1..N). Default None infers from the data '
         'resolution to preserve a 16h history horizon (4 at 4h, 16 at hourly).')
parser.add_argument('--legacy_obs_order', action='store_true',
    help='Use the historical trajectory obs layout (time features before UTCI24). Required '
         'when validating reward nets/policies trained before the obs-order fix.')
parser.add_argument('--env-bounds',
    help='path to the training run output/env_bounds_<run_id>.json. Default: derived '
         'from --policy. Pins the observation/action space the policy was trained in.',
    dest='env_bounds_file', type=str, default=None)
parser.add_argument('--legacy_bounds', action='store_true',
    help='Ignore any saved bounds and use the historical +/-3 sigma consumption clip '
         'and +/-3.6 action bound. Only for bit-compatible reruns of old experiments.')
parser.add_argument('--holdout-file',
    help='JSON file saved by train_airl.py listing the held-out pod ids. Defaults to '
         'output/holdout_pods_<run_id>.json, with run_id derived from --policy.',
    type=str, default=None)
parser.add_argument('--holdout_frac', type=float, default=0.10,
    help='Fraction used to derive the hold-out when no saved file is found '
         '(needs --training-cluster). Set 0 to validate on the whole cluster.')
parser.add_argument('--holdout_seed', type=int, default=42,
    help='RNG seed used to derive the hold-out when no saved file is found.')
parser.add_argument('--skip-indist', action='store_true',
    help='Skip the in-distribution (--training-cluster held-out) pass even if '
         '--training-cluster is given.')
parser.add_argument('--skip-ood', action='store_true',
    help='Skip the out-of-distribution pass on --input and run only the in-distribution '
         'one. For runs whose validation months have no cluster file; --input is then '
         'ignored (pass the training cluster).')
parser.add_argument('--no-ac-pad', action='store_true',
    help='Do not complete a validation cluster that lacks the AC-detection features '
         '(ac_slope_left/ac_slope_right/ac_spt) with the per-pod values from '
         '--training-cluster; skip the pass on the resulting obs-dim mismatch instead.')
args = parser.parse_args()

standardize = args.standardize


def _run_id_from_policy(policy_path):
    """Extract the run id from a policies/best[_1h]_<run_id>.zip path.

    train_airl keeps two checkpoints per run - best_<id> for combined_score and
    best_1h_<id> for combined_score_1h - and both belong to the same run, so the
    "_1h" marker has to come off before the id is used to find that run's
    output/holdout_pods_<id>.json and output/env_bounds_<id>.json.
    """
    stem = os.path.splitext(os.path.basename(policy_path))[0]
    for prefix in ("best_1h_", "best_"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def _resolve_holdout_pods(args, standardize):
    """Return the held-out pod ids for this run, or None to use the whole cluster.

    Priority: explicit/saved per-run JSON -> derived from --training-cluster -> whole cluster.
    """
    if args.holdout_frac is not None and args.holdout_frac <= 0:
        print("[holdout] Disabled (--holdout_frac 0): validating on the whole cluster.")
        return None

    candidates = []
    if args.holdout_file:
        candidates.append(args.holdout_file)
    else:
        run_id = _run_id_from_policy(args.policy)
        candidates.append(f"output/holdout_pods_{run_id}.json")
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "output", f"holdout_pods_{run_id}.json"))
    for path in candidates:
        if os.path.isfile(path):
            try:
                with open(path) as fh:
                    data = json.load(fh)
                pods = {str(p) for p in data.get("holdout_pods", [])}
            except (OSError, ValueError) as e:
                print(f"[holdout] Could not read {path}: {e}")
                continue
            if pods:
                print(f"[holdout] Loaded {len(pods)} held-out pods from {path}")
                return pods

    if args.training_cluster:
        print(f"[holdout] No saved hold-out file found; deriving the {args.holdout_frac:.0%} "
              f"split from --training-cluster {args.training_cluster}.")
        print("[holdout] NOTE: this reproduces train_airl.py's split only if that run was "
              "trained on exactly this one cluster file with the same --holdout_seed. "
              "Prefer the per-run output/holdout_pods_<run_id>.json.")
        _tc = "data/" + args.training_cluster
        try:
            # Only the pod id column and the val block are read, so this stays cheap on
            # hourly cluster files. The consumption statistic is required: the split is
            # stratified on it, so omitting it would silently yield a DIFFERENT hold-out.
            _strata = pod_mean_val_from_file(_tc)
            _, pods = split_pods(pod_ids_from_file(_tc), frac=args.holdout_frac,
                                 seed=args.holdout_seed, strata_values=_strata)
        except (OSError, ValueError) as e:
            print(f"[holdout] Could not derive the split from {args.training_cluster}: {e}")
            return None
        return pods or None

    print(f"[holdout] WARNING: no saved hold-out file and no --training-cluster; "
          f"validating on the whole cluster.")
    return None



def _resolve_env_bounds(args):
    """Observation/action bounds of the run that produced --policy, or None.

    EnerConsHouse derives its bounds from the expert distribution of whatever file it
    loads, so a policy evaluated on a different period would otherwise be scored in a
    different action space than it was trained in. train_airl writes the training run's
    bounds to output/env_bounds_<run_id>.json; this finds them the same way the
    hold-out file is found. None means "let the env derive its own", which is correct
    when --input is the training period itself.
    """
    if getattr(args, "legacy_bounds", False):
        print("[bounds] --legacy_bounds: pinning the historical +/-3 / +/-3.6 constants.")
        return None
    candidates = []
    if getattr(args, "env_bounds_file", None):
        candidates.append(args.env_bounds_file)
    else:
        run_id = _run_id_from_policy(args.policy)
        candidates.append(f"output/env_bounds_{run_id}.json")
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "output", f"env_bounds_{run_id}.json"))
    for path in candidates:
        if os.path.isfile(path):
            try:
                with open(path) as fh:
                    b = json.load(fh)
                bounds = (b["consumption_low"], b["consumption_high"],
                          b["action_low"], b["action_high"])
                print(f"[bounds] Using the training run's env bounds from {path}: "
                      f"consumption [{bounds[0]:.3f}, {bounds[1]:.3f}], "
                      f"action [{bounds[2]:.3f}, {bounds[3]:.3f}]")
                return bounds
            except (OSError, KeyError, ValueError) as e:
                print(f"[bounds] WARNING: could not read {path}: {e}")
    print("[bounds] No saved env bounds for this run; the environment will derive its "
          "own from --input. That is correct only if --input is the period the policy "
          "was trained on.")
    return None

def _holdout_pods_in_inputs(holdout_pods, input_files):
    """Held-out pods that exist in the cluster file(s) being validating.

    The hold-out is drawn from the TRAINING period; another period may cover a
    different pod population. Returns None when nothing overlaps, so the caller can
    stop with a clear message instead of a bare ValueError from the loader.
    """
    if not holdout_pods:
        return None
    available = set()
    for f in input_files:
        try:
            available.update(pod_ids_from_file("data/" + f))
        except (OSError, ValueError) as e:
            print(f"[holdout] WARNING: could not read pod ids from data/{f}: {e}")
            return set(holdout_pods)   # let the loader decide
    usable = {normalize_pod_id(p) for p in holdout_pods} & available
    if usable and len(usable) < len(holdout_pods):
        print(f"[holdout] {len(usable)}/{len(holdout_pods)} held-out pods are present in "
              f"{', '.join(input_files)}.")
    return usable or None


def _ac_summer_reference(training_cluster_file):
    """Per-pod AC-detection features, read from the training cluster's own CSV.

    Returns {var: {'per_pod': Series(pod -> raw value), 'mean': float, 'std': float}}.
    These are static per household and are not derived from the period they sit in
    (they come from one 2021-summer fit), so carrying a pod's own value over to
    another period is exact rather than an approximation. mean/std are taken over
    the same population the training run standardized with, so a padded value lands
    on the scale the policy was trained to read.
    """
    raw = pd.read_csv("data/" + training_cluster_file, index_col=[0], header=[0, 1],
                      skipinitialspace=True)
    raw = raw.iloc[:, :len(raw.T) - 1]
    df  = raw.iloc[2:]          # rows 0-1 are the header block, the rest are pods
    ref = {}
    for var in _AC_SUMMER_VARS:
        cols = [c for c in df.columns if c[0] == var]
        if not cols:
            continue
        # Static per pod, so every time column repeats the value; the row mean
        # collapses them and tolerates a stray NaN.
        per_pod = df[cols].apply(pd.to_numeric, errors='coerce').mean(axis=1)
        per_pod.index = [normalize_pod_id(p) for p in per_pod.index]
        per_pod = per_pod.groupby(level=0).first()
        finite = per_pod.to_numpy(dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            continue
        # ddof=0 and the NaN drop match how demonstrations_to_airl builds result_stats.
        ref[var] = {'per_pod': per_pod, 'mean': float(finite.mean()),
                    'std': float(finite.std()) or 1.0}
    return ref


_AC_REF_CACHE = {}


def _ac_reference():
    """The AC-detection reference, read from --training-cluster at most once.

    Deferred because the read only pays off on the rare period whose cluster file
    predates / skips those columns.
    """
    if args.no_ac_pad or not args.training_cluster:
        return None
    if 'ref' not in _AC_REF_CACHE:
        try:
            _AC_REF_CACHE['ref'] = _ac_summer_reference(args.training_cluster)
        except (OSError, ValueError, KeyError) as e:
            print(f"[AC PAD] Could not read the AC features from {args.training_cluster}: {e}")
            _AC_REF_CACHE['ref'] = {}
        if not _AC_REF_CACHE['ref']:
            print(f"[AC PAD] No usable {', '.join(_AC_SUMMER_VARS)} columns in "
                  f"{args.training_cluster}; cannot complete the validation cluster.")
    return _AC_REF_CACHE['ref'] or None


def _standardized_pad_values(ref_entry, pods):
    """Each pod's value for one variable, on the training run's standardized scale.

    A pod with no AC reference gets 0.0 — the population mean in standardized units,
    which is exactly what the loader's post-scaling fillna(0) does with a missing
    context value.
    """
    per_pod, mean, std = ref_entry['per_pod'], ref_entry['mean'], ref_entry['std']
    out = {}
    for p in pods:
        v = per_pod.get(p, np.nan)
        out[p] = (float(v) - mean) / std if np.isfinite(v) else 0.0
    return out


def _pad_result_with_ac_vars(result, ref):
    """Complete a standardized pivot with the AC-detection variables it lacks.

    Each padded row is the pod's own value broadcast across the time axis (the
    feature is constant in time), and the variable order demonstrations_to_airl
    produces is restored afterwards so the observation layout still matches the
    one the policy was trained on.
    """
    variables = set(result.index.get_level_values('variable'))
    missing = [v for v in _AC_SUMMER_VARS if v not in variables and v in ref]
    if not missing:
        return result

    pods = list(result.index.get_level_values('pod').unique())
    blocks = []
    for var in missing:
        vals = _standardized_pad_values(ref[var], pods)
        column = np.array([vals[p] for p in pods], dtype=float)[:, None]
        blocks.append(pd.DataFrame(
            np.repeat(column, len(result.columns), axis=1),
            index=pd.MultiIndex.from_arrays([pods, [var] * len(pods)],
                                            names=['pod', 'variable']),
            columns=result.columns))

    padded = pd.concat([result] + blocks)
    n_lags = sum(1 for v in variables if re.fullmatch(r'val_lag\d+', str(v)))
    order = {'val': 0, 'UTCI': n_lags + 1, 'UTCI24': n_lags + 2}
    order.update({f'val_lag{i}': i for i in range(1, n_lags + 1)})
    return padded.sort_values(
        by=['pod', 'variable'],
        key=lambda col: col.map(lambda x: (order.get(x, n_lags + 3), x))
                        if col.name == 'variable' else col,
    )


def _header_context_vars(path):
    """Context-variable names of a cluster CSV, from its first header row only.

    Reads one line, so it is cheap even on large hourly files. val/UTCI blocks are
    dropped; the remaining level-0 names are what _load_and_pivot treats as context.
    """
    level0 = pd.read_csv(path, header=None, nrows=1, dtype=str,
                         keep_default_na=False).iloc[0].tolist()[1:]
    return {str(c).strip() for c in level0
            if c and not str(c).strip().startswith(('UTCI', 'val'))}


def _extra_context_vars(input_files):
    """Context variables in input_files that --training-cluster does not have.

    A validation period can carry a category the training period never saw (e.g. a
    one-hot price_type_Hourly column when no training pod was on an hourly tariff).
    The policy was never fed that input, so it is dropped rather than letting the
    observation grow by one and the pass be skipped on the dim mismatch.
    """
    if not args.training_cluster:
        return []
    try:
        train_vars = _header_context_vars("data/" + args.training_cluster)
        val_vars = set()
        for f in input_files:
            val_vars |= _header_context_vars("data/" + f)
    except (OSError, ValueError, IndexError) as e:
        print(f"[EXTRA VARS] Could not compare headers with {args.training_cluster}: {e}")
        return []
    return sorted(val_vars - train_vars)


def _obs_feature_names(result, time_rows):
    """Return the ordered list of feature names that make up one observation."""
    var_names  = list(result.index.get_level_values('variable').unique())
    time_names = list(time_rows.columns)
    split      = dynamic_prefix_length(var_names)
    return var_names[:split] + time_names + var_names[split:]


def _build_trajectories_from_result(result, time_rows):
    return build_trajectories_from_result(result, time_rows,
                                          legacy_obs_order=args.legacy_obs_order,
                                          skip_first_pod=False)


def _resolve_local_holdout(holdout_pods, input_files, label):
    """Restrict a hold-out set to the pods actually present in input_files.

    Returns (keep_pods, ok). ok=False means this validation pass should be
    skipped entirely (a hold-out was requested but none of it overlaps
    input_files) rather than silently falling back to the whole cluster.
    keep_pods=None with ok=True means "no hold-out filtering — use the whole
    cluster", which is the correct behaviour when hold-out is disabled.
    """
    if not holdout_pods:
        return None, True
    resolved = _holdout_pods_in_inputs(holdout_pods, input_files)
    if not resolved:
        print(f"[holdout] None of the {len(holdout_pods)} held-out pods appear in "
              f"{', '.join(input_files)} — nothing to evaluate out-of-sample here for "
              f"the {label} pass. Skipping {label}.")
        return None, False
    return resolved, True


def _run_validation(label, title, input_files, keep_pods, learner, policy_obs_dim,
                    env_bounds):
    """Load input_files, evaluate `learner` on it (optionally restricted to
    keep_pods), and print a metrics summary. Never raises/exits on a data
    problem — prints a [SKIP]/[INFO] message and returns instead, so a failure
    here never prevents the other validation pass from running.
    """
    for _f in input_files:
        if not os.path.isfile("data/" + _f):
            print(f"[{label}] Cluster file not found, skipping: data/{_f}")
            return

    extra_vars = _extra_context_vars(input_files)
    if extra_vars:
        print(f"[{label}] [EXTRA VARS] Dropping context variables absent from "
              f"{args.training_cluster}: {', '.join(extra_vars)}")

    try:
        result_list = demonstrations_to_airl(["data/" + p for p in input_files], standardize,
                                             n_lags=args.n_lags, keep_pods=keep_pods,
                                             excluded_context_vars=set(extra_vars))
    except ValueError as e:
        print(f"[{label}] [INFO] {e}")
        return
    result    = result_list[0]
    time_rows = result_list[1]

    if result.empty:
        print(f"[{label}] [INFO] Cluster {input_files} contains no PODs — skipping.")
        return

    # Complete the cluster with the AC-detection features it lacks, if that is what
    # stands between it and the policy's observation layout.
    ac_padded    = []
    ac_reference = None
    if len(_obs_feature_names(result, time_rows)) != policy_obs_dim:
        ac_reference = _ac_reference()
    if ac_reference:
        _present = set(result.index.get_level_values('variable'))
        ac_padded = [v for v in _AC_SUMMER_VARS if v not in _present and v in ac_reference]
    if ac_padded:
        result         = _pad_result_with_ac_vars(result, ac_reference)
        result_list[0] = result
        result_list[5] = [(_pad_result_with_ac_vars(_r, ac_reference), _tr)
                          for _r, _tr in result_list[5]]
        print(f"[{label}] [AC PAD] Completed the cluster with per-pod "
              f"{', '.join(ac_padded)} from {args.training_cluster}.")

    trajectories = _build_trajectories_from_result(result, time_rows)
    for _extra_result, _extra_time_rows in result_list[5]:
        trajectories.extend(_build_trajectories_from_result(_extra_result, _extra_time_rows))
    print(f"[{label}] Loaded {len(trajectories)} trajectories from {input_files}")

    env_id = f"gymnasium_env/EnerConsHouse-standalone-{label.lower()}-v0"
    gym.register(
        id=env_id,
        entry_point=EnerConsHouse,
        nondeterministic=True,
        max_episode_steps=time_rows.shape[0],
        kwargs={"demonstrationsPath": ["data/" + p for p in input_files], "standardize": standardize,
                "n_lags": args.n_lags, "keep_pods": keep_pods,
                "excluded_context_vars": extra_vars,
                "legacy_bounds": args.legacy_bounds, "bounds_override": env_bounds},
    )
    # EnerConsHouse re-reads the cluster itself, so the same completion has to reach
    # its copy or the env would hand the policy a shorter observation than the
    # trajectories above. Padding is a no-op on a file that already has the variables.
    _orig_loader = environment_module.demonstrations_to_airl
    if ac_padded:
        def _loader_with_ac_pad(*fn_args, **fn_kwargs):
            out = list(_orig_loader(*fn_args, **fn_kwargs))
            out[0] = _pad_result_with_ac_vars(out[0], ac_reference)
            return out
        environment_module.demonstrations_to_airl = _loader_with_ac_pad
    try:
        val_venv = make_vec_env(
            env_id,
            rng=np.random.default_rng(42),
            n_envs=1,
            post_wrappers=[lambda env, _: RolloutInfoWrapper(env)],
        )
    finally:
        environment_module.demonstrations_to_airl = _orig_loader

    env_obs_dim = val_venv.observation_space.shape[0]
    if env_obs_dim != policy_obs_dim:
        val_features = _obs_feature_names(result, time_rows)
        print(f"\n[{label}] [SKIP] Observation dimension mismatch: "
              f"validation env={env_obs_dim}, policy expects={policy_obs_dim}")
        print(f"Validation cluster features ({len(val_features)}): {val_features}")

        if args.training_cluster:
            train_rl = demonstrations_to_airl(["data/" + args.training_cluster], standardize,
                                              n_lags=args.n_lags)
            train_features = _obs_feature_names(train_rl[0], train_rl[1])
            missing = [f for f in train_features if f not in val_features]
            extra   = [f for f in val_features   if f not in train_features]
            print(f"Training cluster features ({len(train_features)}): {train_features}")
            print(f"Missing in validation : {missing}")
            if extra:
                print(f"Extra in validation   : {extra}")
        else:
            print("Pass --training-cluster <file> to identify which features are missing.")

        if args.no_ac_pad:
            print("Drop --no-ac-pad to complete the AC-detection features from "
                  "--training-cluster instead of skipping.")

        val_venv.close()
        return

    combined_score, metrics = evaluate_hyperparams(
        learner, trajectories, result_list, standardize, eval_env=val_venv
    )
    val_venv.close()

    print("\n" + "=" * 60)
    print(title)
    print(f"  Input files : {', '.join(input_files)}")
    print(f"  Policy      : {args.policy}")
    print(f"  Standardize : {standardize}")
    print(f"  Held-out pods: {len(keep_pods) if keep_pods else 'all (hold-out disabled)'}")
    if ac_padded:
        print(f"  AC features : completed per pod from {args.training_cluster} "
              f"({', '.join(ac_padded)})")
    print("=" * 60)
    print(f"  Combined score           : {combined_score:.4f}")
    print(f"  Wasserstein distance     : {metrics['wasserstein_distance']:.4f}")
    print(f"  Consumption error (kWh)  : {metrics['consumption_error']:.2f}")
    print(f"  KS D-statistic (actions) : {metrics['kg_actions_norm']:.4f}")
    print(f"  Temporal corr 4h         : {metrics['temporal_correlation_4h']:.4f}")
    print(f"  Temporal corr daily      : {metrics['temporal_correlation_daily']:.4f}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Resolve hold-out and load the policy once, shared by both validation passes
# ---------------------------------------------------------------------------
holdout_pods = _resolve_holdout_pods(args, standardize)

learner = PPO.load(args.policy, device='cpu')
learner.policy.set_training_mode(False)
print(f"Loaded policy from {args.policy}")
policy_obs_dim = learner.observation_space.shape[0]

env_bounds = _resolve_env_bounds(args)

# ---------------------------------------------------------------------------
# Pass 1: out-of-distribution validation on --input, held-out pods only
# ---------------------------------------------------------------------------
if args.skip_ood:
    print("\n[OOD] --skip-ood: skipping out-of-distribution validation.")
    ood_ok = False
else:
    ood_keep_pods, ood_ok = _resolve_local_holdout(holdout_pods, args.input, "OOD")
if ood_ok:
    _run_validation("OOD", "VALIDATION METRICS SUMMARY", args.input, ood_keep_pods,
                    learner, policy_obs_dim, env_bounds)

# ---------------------------------------------------------------------------
# Pass 2: in-distribution validation on --training-cluster, held-out pods only.
# Independent of pass 1 — runs (or is skipped) on its own merits.
# ---------------------------------------------------------------------------
if args.skip_indist:
    print("\n[INDIST] --skip-indist: skipping in-distribution validation.")
elif not args.training_cluster:
    print("\n[INDIST] --training-cluster not given; skipping in-distribution validation.")
else:
    print(f"\nRunning in-distribution validation on the training period "
          f"({args.training_cluster}) held-out pods ...")
    if not holdout_pods:
        print("[INDIST] Hold-out disabled (--holdout_frac 0); skipping in-distribution "
              "validation (it would just re-score the training data).")
    else:
        indist_keep_pods, indist_ok = _resolve_local_holdout(
            holdout_pods, [args.training_cluster], "INDIST")
        if indist_ok:
            _run_validation("INDIST", "IN-DISTRIBUTION VALIDATION METRICS SUMMARY (same-period holdout)",
                            [args.training_cluster], indist_keep_pods,
                            learner, policy_obs_dim, env_bounds)
