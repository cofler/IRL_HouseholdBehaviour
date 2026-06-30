"""
Stability / ablation analysis for AIRL training.

Phase 1 — sweep:  generate bash commands that run a short WandB sweep per ablation
                  condition (one feature group removed at a time).

Phase 2 — seeds:  after all sweeps finish, run with --analyze to fetch the best
                  hyperparameters per condition from WandB, create a fixed-HP sweep,
                  and generate seed-run commands.

Phase 3 — compare: --analyze also prints a score comparison table across conditions.

Phase 4 — seeds:  --analyze_seeds fetches the fixed-HP seed groups, prints a
                  seed-to-seed stability table, runs a non-parametric significance
                  test (Mann-Whitney U of each condition vs baseline, Holm-Bonferroni
                  corrected), and saves a mean+/-std comparison bar chart
                  (ablation_seed_stability_<metric>.png).

All generated commands are written to --output_script (default: ablation_jobs.sh).
Run the generated script from the project root on the HPC cluster.
"""

# python stability_ablation.py --analyze_seeds --input cluster_2_202105_202107_ac_ctx.csv

import argparse
import os
import sys
import textwrap

# ---------------------------------------------------------------------------
# Ablation group definitions
# ---------------------------------------------------------------------------

_income_brackets = ['less_10k', '10k_15k', '15k_26k', '26k_55k', '55k_75k', '75k_120k', 'more_120k']
_income_years    = ['2020', '2021', '2022', '2023']

ABLATION_GROUPS: dict[str, list[str]] = {
    'utci': [
        'UTCI', 'UTCI24',
    ],
    'income': (
        [f'freq_{b}_{y}' for b in _income_brackets for y in _income_years] +
        [f'mean_{b}'     for b in _income_brackets]
    ),
    'bill': [
        'mean_bill', 'pun',   # only one will be active depending on --price_mode
    ],
    'gvi': [
        'GVI_mean',
    ],
    'ac_ownership': [
        'AC_ownership',   # estimated AC ownership (boolean, from compute_ac_ownership.py)
    ],
    'urbanization': [
        'GHS_mean', 'GHS_min', 'GHS_max',
    ],
    'vintage': [
        'vintage_mean', 'vintage_std',
    ]
}

ALL_GROUPS = list(ABLATION_GROUPS.keys())

# Human-readable labels for plot x-axis ticks (condition key -> display name).
CONDITION_LABELS: dict[str, str] = {
    'baseline':     'Baseline',
    'utci':         'UTCI',
    'income':       'Income distribution',
    'bill':         'Billed energy cost',
    'gvi':          'GVI',
    'ac_ownership': 'Estimated AC ownership',
    'urbanization': 'Urbanization',
    'vintage':      'Building vintage',
}

# Selection metric (logged by train_airl.py, minimized). Phase 2 builds one seed
# script, truncating each seed run to the round that earned the best score so the
# seed run's final model is the best model.
SELECT_METRICS = ['best_combined_score']

# ---------------------------------------------------------------------------
# Seed-sweep batches (Phase 4, --analyze_seeds)
# ---------------------------------------------------------------------------
# Each ablation condition ran a 50-seed grid sweep, but crashes left every sweep
# short of 50 scored seeds. A second 50-seed sweep was launched per condition to
# top up coverage. --analyze_seeds merges them: it walks the PRIMARY batch first,
# then fills the seeds the primary failed to produce from the SECONDARY batch,
# until TARGET_SEEDS distinct seeds are covered. Sweep -> condition is resolved at
# runtime from each run's `group` tag, so only the flat sweep-id sets are hardcoded.
PRIMARY_SEED_SWEEPS = {
    'cglndvir', 'alv6rqyt', 'vt1ke83m', '5z9h2cty',
    '4f8f7h64', '9yvg26fg', 'zezgm1g7', 'mruekizo',
}
SECONDARY_SEED_SWEEPS = {
    'ep92nb3k', 'ych9abi2', '8svalhi4', 'vsdjwknt',
    'hudajdzw', 'pdw4j1ka', 'chp6i3br', 'c5k237iv',
}
TARGET_SEEDS = 50


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    formatter_class=argparse.RawDescriptionHelpFormatter,
    description=__doc__,
)
parser.add_argument('-sid', '--sweep_id', type=str, default=None,
    help='WandB sweep ID to use for all ablation conditions (Phase 1). '
         'If omitted, a new sweep is created from --sweep_config.')
parser.add_argument('--sweep_config', type=str, default='config.yaml',
    help='Path to WandB sweep YAML config used when creating a new sweep (default: config.yaml)')
parser.add_argument('-i', '--input', nargs='+',
    help='Input cluster file(s) under data/ (passed to train_airl.py)')
parser.add_argument('-val', '--validation', nargs='+', default=None,
    help='Validation cluster file(s) under data/ (passed to train_airl.py)')
parser.add_argument('--price_mode', choices=['mean_bill', 'pun'], default='mean_bill',
    help='Price context variable (passed to train_airl.py)')
parser.add_argument('--n_trials', type=int, default=10,
    help='Number of sweep trials per ablation condition (Phase 1)')
parser.add_argument('--n_seeds', type=int, default=5,
    help='Number of fixed-HP seed runs per condition after Phase 1 (Phase 2)')
parser.add_argument('--groups', nargs='+', default=ALL_GROUPS,
    choices=ALL_GROUPS, metavar='GROUP',
    help=f'Ablation groups to run (default: all). Choices: {ALL_GROUPS}')
parser.add_argument('--project', type=str, default='AIRL_1',
    help='WandB project name')
parser.add_argument('--entity', type=str, default="enricocofler-politecnico-di-milano",
    help='WandB entity (username or team). Required for --analyze.')
parser.add_argument('--ablation_tag', type=str, default='ablation',
    help='Prefix for WandB group names (e.g. "ablation" → group "ablation_utci")')
parser.add_argument('--output_script', type=str, default='ablation_jobs.sh',
    help='Output bash script path (default: ablation_jobs.sh)')
parser.add_argument('--analyze', action='store_true',
    help='Fetch results from WandB, print comparison table, and generate seed commands')
parser.add_argument('--analyze_seeds', action='store_true',
    help='Phase 4: fetch the fixed-HP seed groups, print a seed-to-seed stability '
         'table per condition, run a non-parametric significance test '
         '(Mann-Whitney U vs baseline, Holm-corrected), and save a mean+/-std '
         'comparison bar chart PNG. '
         'Read-only re: WandB; no sweeps created, no scripts written.')
parser.add_argument('--resume', action='store_true',
    help='Query WandB for existing runs per condition and only submit the remaining trials')
parser.add_argument('--bsub', action='store_true',
    help='Wrap each job in a bsub submission (for HPC clusters using LSF)')
parser.add_argument('--bsub_queue', type=str, default='p_gams',
    help='LSF queue name (default: p_gams)')
parser.add_argument('--bsub_project', type=str, default='R000',
    help='LSF project name (default: R000)')
parser.add_argument('--bsub_cores', type=int, default=4,
    help='Number of cores per job (default: 4)')
parser.add_argument('--bsub_mem', type=str, default='200GB',
    help='Memory per job (default: 200GB)')
parser.add_argument('--conda_init', type=str,
    default=os.environ.get('CONDA_INIT_SCRIPT', ''),
    help='Path to conda initialize script sourced at the top of the generated script '
         '(or set the CONDA_INIT_SCRIPT environment variable)')
parser.add_argument('--conda_env', type=str, default='AIRL',
    help='Conda environment to activate (default: AIRL)')
parser.add_argument('--n_train_envs', type=int, default=4,
    help='Training env count (n_envs in train_airl.py make_vec_env, default 4). Used to '
         'convert best_combined_score_step (rounds) to training_steps (transitions): '
         'training_steps = step * n_train_envs * n_steps. Must match train_airl.py.')
args = parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_excluded(vars_list: list[str]) -> str:
    """Format --excluded_vars argument."""
    return ' '.join(vars_list)


def _bsub_wrap(cmd: str, log_file: str) -> str:
    """Wrap a command in a bsub submission line."""
    bsub = (f'bsub -q {args.bsub_queue} -P {args.bsub_project}'
            f' -n {args.bsub_cores} -M {args.bsub_mem}'
            f' -oo {log_file}')
    return f'{bsub} {cmd}'


def _env_setup_lines() -> list[str]:
    """Return bash lines to activate the conda environment."""
    return [
        f'source {args.conda_init}',
        f'conda activate {args.conda_env}',
        'export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH',
        '',
    ]


def _fetch_run_counts(conditions: list[str]) -> dict[str, int]:
    """Query WandB for finished+running run counts per condition group."""
    try:
        import wandb
    except ImportError:
        print("ERROR: wandb is not installed.", file=sys.stderr)
        sys.exit(1)

    api = wandb.Api()
    entity = args.entity or api.default_entity
    counts: dict[str, int] = {}
    for cond in conditions:
        tag = f'{args.ablation_tag}_{cond}'
        all_runs = list(api.runs(
            f'{entity}/{args.project}',
            filters={'group': tag},
        ))
        # Filter states in Python — avoids WandB API $in inconsistencies
        done = [r for r in all_runs if r.state in ('finished', 'running')]
        counts[cond] = len(done)
        if all_runs:
            state_summary = {}
            for r in all_runs:
                state_summary[r.state] = state_summary.get(r.state, 0) + 1
            print(f"  {cond}: {len(done)} done ({len(all_runs)} total — {state_summary})")
        else:
            print(f"  {cond}: 0 existing runs")
    return counts


def _sweep_command(sweep_id: str, excluded_vars: list[str], group_tag: str,
                   input_files: list[str], val_files: list[str] | None,
                   price_mode: str, n_trials: int) -> str:
    """Build one train_airl.py command for the sweep phase."""
    parts = [
        'python  train_airl.py',
        f'-sid {sweep_id}',
    ]
    for f in input_files:
        parts.append(f'-i {f}')
    if val_files:
        for f in val_files:
            parts.append(f'-val {f}')
    parts.append(f'--price_mode {price_mode}')
    parts.append(f'--sweep_count {n_trials}')
    parts.append(f'--wandb_group {group_tag}')
    if excluded_vars:
        parts.append(f'--excluded_vars {_fmt_excluded(excluded_vars)}')
    return ' \\\n    '.join(parts)


def _seed_command(sweep_id: str, excluded_vars: list[str], group_tag: str,
                  input_files: list[str], val_files: list[str] | None,
                  price_mode: str, sweep_count: int) -> str:
    """Build one train_airl.py command running `sweep_count` seed grid points.

    A single WandB agent walks the seed grid sequentially, so one job runs all
    `sweep_count` seeds one after another (no parallel jobs).
    """
    parts = [
        'python  train_airl.py',
        f'-sid {sweep_id}',
    ]
    for f in input_files:
        parts.append(f'-i {f}')
    if val_files:
        for f in val_files:
            parts.append(f'-val {f}')
    parts.append(f'--price_mode {price_mode}')
    parts.append(f'--sweep_count {sweep_count}')
    parts.append(f'--wandb_group {group_tag}')
    if excluded_vars:
        parts.append(f'--excluded_vars {_fmt_excluded(excluded_vars)}')
    return ' \\\n    '.join(parts)


# ---------------------------------------------------------------------------
# Sweep creation
# ---------------------------------------------------------------------------

def create_sweep() -> str:
    """Create a new WandB sweep from --sweep_config and return its ID."""
    try:
        import wandb
        import yaml
    except ImportError as e:
        print(f"ERROR: {e}. Run: pip install wandb pyyaml", file=sys.stderr)
        sys.exit(1)

    with open(args.sweep_config) as fh:
        config = yaml.safe_load(fh)

    entity = args.entity or wandb.Api().default_entity
    sweep_id = wandb.sweep(config, project=args.project, entity=entity)
    print(f"Created sweep: {sweep_id}")
    return sweep_id


# ---------------------------------------------------------------------------
# Phase 1: generate sweep commands
# ---------------------------------------------------------------------------

def generate_sweep_commands() -> list[str]:
    """Return bash lines for the sweep phase (one short sweep per condition)."""
    if not args.sweep_id:
        print("ERROR: --sweep_id is required to generate sweep commands.", file=sys.stderr)
        sys.exit(1)
    if not args.input:
        print("ERROR: --input is required.", file=sys.stderr)
        sys.exit(1)

    conditions = ['baseline'] + args.groups

    run_counts: dict[str, int] = {}
    if args.resume:
        print("Querying WandB for existing run counts...")
        run_counts = _fetch_run_counts(conditions)

    lines: list[str] = []
    lines.append('#!/usr/bin/env bash')
    lines.append('# Phase 1: short sweep per ablation condition')
    lines.append(f'# Sweep ID: {args.sweep_id}  |  trials per condition: {args.n_trials}')
    lines.append(f'# Conditions: {conditions}')
    lines.append('')
    lines.append('set -euo pipefail')
    lines.append('')
    if args.bsub:
        lines.extend(_env_setup_lines())

    for cond in conditions:
        existing = run_counts.get(cond, 0)
        remaining = args.n_trials - existing
        if remaining <= 0:
            lines.append(f'# --- Condition: {cond}: {existing} runs already exist, skipping ---')
            lines.append('')
            continue
        if args.resume and existing > 0:
            lines.append(f'# --- Condition: {cond}: {existing} runs exist, submitting {remaining} more ---')
        else:
            lines.append(f'# --- Condition: {cond} (excluded: {ABLATION_GROUPS.get(cond, []) or "nothing"}) ---')
        excluded = ABLATION_GROUPS.get(cond, [])
        tag = f'{args.ablation_tag}_{cond}'
        cmd = _sweep_command(
            sweep_id=args.sweep_id,
            excluded_vars=excluded,
            group_tag=tag,
            input_files=args.input,
            val_files=args.validation,
            price_mode=args.price_mode,
            n_trials=remaining,
        )
        if args.bsub:
            lines.append(_bsub_wrap(cmd, f'logs_ablation_{cond}.txt'))
        else:
            lines.append(cmd)
        lines.append('')

    return lines


# ---------------------------------------------------------------------------
# Phase 2 + 3: analyze results and generate seed commands
# ---------------------------------------------------------------------------

def _seeds_for_metric(api, entity: str, conditions: list[str], score_key: str) -> list[str]:
    """
    For one selection metric, print a comparison table, create a fixed-HP
    multi-seed sweep for the best run per condition, and return seed-run bash lines.
    """
    import wandb
    import statistics
    import random

    print(f"\n=== Selection metric: {score_key} ===")
    print(f"{'Condition':<20} {'n_runs':>7} {'mean_score':>12} {'std_score':>11} {'best_score':>11}")
    print('-' * 65)

    seed_lines: list[str] = []
    seed_lines.append('#!/usr/bin/env bash')
    seed_lines.append(f'# Phase 2: {args.n_seeds} fixed-HP seed runs per condition')
    seed_lines.append(f'# Best HPs selected by: {score_key}')
    seed_lines.append('')
    seed_lines.append('set -euo pipefail')
    seed_lines.append('')
    if args.bsub:
        seed_lines.extend(_env_setup_lines())

    for cond in conditions:
        tag = f'{args.ablation_tag}_{cond}'
        excluded = ABLATION_GROUPS.get(cond, [])

        try:
            runs = list(api.runs(
                f'{entity}/{args.project}',
                filters={'group': tag, 'state': 'finished'},
            ))
        except Exception as e:
            print(f"  WARNING: could not fetch runs for {tag}: {e}", file=sys.stderr)
            runs = []

        scores = []
        for r in runs:
            v = r.summary.get(score_key)
            if v is not None:
                scores.append(float(v))

        if scores:
            mean_s = statistics.mean(scores)
            std_s  = statistics.stdev(scores) if len(scores) > 1 else 0.0
            best_s = min(scores)
            print(f'{cond:<20} {len(scores):>7} {mean_s:>12.4f} {std_s:>11.4f} {best_s:>11.4f}')
        else:
            print(f'{cond:<20} {"0":>7} {"N/A":>12} {"N/A":>11} {"N/A":>11}')
            seed_lines.append(f'# Condition {cond}: no finished runs found, skipping seed phase')
            seed_lines.append('')
            continue

        if args.n_seeds <= 0:
            continue

        # Find best run by this metric (lower is better)
        best_run = min(
            (r for r in runs if r.summary.get(score_key) is not None),
            key=lambda r: float(r.summary[score_key]),
        )

        # Extract hyperparameters (exclude bookkeeping keys and any stray seed)
        _skip = {'input_path', '_wandb', 'wandb_version', 'seed'}
        best_config = {
            k: v for k, v in best_run.config.items()
            if not k.startswith('_') and k not in _skip
        }

        # Fixed-HP sweep with a multi-valued seed grid: n_seeds distinct points,
        # one per emitted seed-run command (each agent claims a distinct seed).
        # Seeds are sampled randomly (not range(n_seeds)) and the RNG is left
        # unseeded, so re-running --analyze to create a second batch yields a
        # disjoint seed set — the top-up batch never reuses the first batch's
        # seeds, which is what --analyze_seeds relies on to reach TARGET_SEEDS.
        params = {k: {'value': v} for k, v in best_config.items()}
        params['seed'] = {'values': random.sample(range(1, 2**31 - 1), args.n_seeds)}

        # Truncate seed runs to the round where the best score was observed
        # (best_combined_score only). best_combined_score_step counts training rounds
        # (airl_trainer._global_step); training_steps counts transitions, with
        # n_rounds = training_steps // (n_envs * n_steps). So:
        #     training_steps = best_step * n_train_envs * n_steps
        run_len_note = ''
        if score_key == 'best_combined_score':
            best_step = best_run.summary.get('best_combined_score_step')
            n_steps_val = best_config.get('n_steps')
            if best_step is not None and n_steps_val is not None and int(best_step) >= 1:
                truncated_steps = int(best_step) * args.n_train_envs * int(n_steps_val)
                params['training_steps'] = {'value': truncated_steps}
                run_len_note = (f', truncated to best step {int(best_step)} rounds '
                                f'-> training_steps={truncated_steps}')
                print(f"  {cond}: best step {int(best_step)} rounds x {args.n_train_envs} envs "
                      f"x {int(n_steps_val)} n_steps -> training_steps={truncated_steps}")
            else:
                print(f"  {cond}: WARNING - no usable best_combined_score_step "
                      f"(got {best_step!r}); keeping full training_steps "
                      f"({best_config.get('training_steps')!r})", file=sys.stderr)

        seed_sweep_cfg = {
            'method': 'grid',
            'metric': {'name': score_key, 'goal': 'minimize'},
            'parameters': params,
        }
        seed_tag = f'{args.ablation_tag}_{cond}_seeds_{score_key}'
        seed_sweep_id = wandb.sweep(seed_sweep_cfg, project=args.project, entity=entity)
        print(f"  Created seed sweep for {cond}: {seed_sweep_id}")

        # One job per condition: a single agent runs all n_seeds grid points
        # sequentially (no parallel seed jobs).
        seed_lines.append(
            f'# --- Condition: {cond} ({args.n_seeds} seeds from run {best_run.id}, '
            f'selected by {score_key}{run_len_note}, run sequentially) ---'
        )
        cmd = _seed_command(
            sweep_id=seed_sweep_id,
            excluded_vars=excluded,
            group_tag=seed_tag,
            input_files=args.input,
            val_files=args.validation,
            price_mode=args.price_mode,
            sweep_count=args.n_seeds,
        )
        if args.bsub:
            seed_lines.append(_bsub_wrap(cmd, f'logs_ablation_{cond}_seeds_{score_key}.txt'))
        else:
            seed_lines.append(cmd)
        seed_lines.append('')

    print()
    return seed_lines


def analyze_and_generate_seeds() -> dict[str, list[str]]:
    """
    Fetch sweep results from WandB and, for each metric in SELECT_METRICS, print a
    comparison table and build fixed-HP multi-seed sweeps for the best run per
    condition. Returns {metric: seed-run bash lines}.
    """
    try:
        import wandb
    except ImportError:
        print("ERROR: wandb is not installed. Run: pip install wandb", file=sys.stderr)
        sys.exit(1)

    api = wandb.Api()
    entity = args.entity or api.default_entity
    if not entity:
        print("ERROR: --entity is required (WandB username or team).", file=sys.stderr)
        sys.exit(1)

    conditions = ['baseline'] + args.groups
    return {m: _seeds_for_metric(api, entity, conditions, m) for m in SELECT_METRICS}


# ---------------------------------------------------------------------------
# Phase 4: seed-to-seed stability analysis
# ---------------------------------------------------------------------------

def _runs_by_condition(api, entity: str, sweep_ids: set[str]) -> dict[str, list]:
    """
    Fetch every run of each sweep in `sweep_ids` and bucket them by ablation
    condition. The condition is parsed from each run's `group` tag
    (`<ablation_tag>_<cond>_seeds_<metric>`) — so we never need a hardcoded
    sweep -> condition map, and the result is robust to the two seed batches
    sharing or not sharing group tags. Returns {cond: [runs...]}.
    """
    valid = set(['baseline'] + ALL_GROUPS)
    prefix = f'{args.ablation_tag}_'
    marker = '_seeds_'
    out: dict[str, list] = {}
    for sid in sweep_ids:
        try:
            runs = list(api.sweep(f'{entity}/{args.project}/{sid}').runs)
        except Exception as e:
            print(f"  WARNING: could not fetch sweep {sid}: {e}", file=sys.stderr)
            continue
        for r in runs:
            group = r.group or ''
            cond = None
            if group.startswith(prefix) and marker in group:
                cond = group[len(prefix):group.index(marker)]
            if cond not in valid:
                print(f"  WARNING: run {r.id} in sweep {sid} has unrecognized "
                      f"group {group!r}; skipping", file=sys.stderr)
                continue
            out.setdefault(cond, []).append(r)
    return out


def _seed_stability_for_metric(conditions: list[str], score_key: str,
                               primary_by_cond: dict[str, list],
                               secondary_by_cond: dict[str, list]) -> tuple[dict[str, list[float]], dict[str, float]]:
    """
    Print a seed-to-seed stability table for one metric, merging two seed batches.

    Returns (scores_by_cond, success_by_cond): the merged per-condition score lists
    ({cond: [scores...]}) and the per-condition success ratio (covered/consumed), so
    the caller can plot them and run the across-condition significance test.

    For each condition the PRIMARY batch supplies its successful seeds; the
    SECONDARY batch then tops up — independent of the primary seeds — until
    TARGET_SEEDS seeds are covered. The two batches use disjoint random seed grids
    (see _seeds_for_metric), so the top-up does not look for / avoid seeds already
    used by the primary; it simply adds secondary successes. A run "succeeds" if it
    logged a non-null `score_key`, regardless of state.

    `success_rate` = covered / attempts. A primary sweep reporting fewer than
    TARGET_SEEDS runs is treated as TARGET_SEEDS attempts (the shortfall = failed,
    invisibly-deleted grid points), and every secondary seed drawn while reaching
    the target is an attempt too — so failures stay visible rather than dropped.
    """
    import statistics

    def _seed_of(r):
        s = r.config.get('seed')
        try:
            return int(s)
        except (TypeError, ValueError):
            return None

    print(f"\n=== Seed stability — metric: {score_key} ===")
    print(f"{'Condition':<20} {'n_seeds':>7} {'mean':>12} {'std':>11} "
          f"{'min':>11} {'max':>11} {'CV%':>8} {'succ%':>7}")
    print('-' * 94)

    scores_by_cond: dict[str, list[float]] = {}
    success_by_cond: dict[str, float] = {}

    for cond in conditions:
        primary   = primary_by_cond.get(cond, [])
        secondary = secondary_by_cond.get(cond, [])

        # Best (min) score per seed within each batch, plus the set of every seed
        # that had a run (so a present-but-failed run still counts as an attempt).
        def _best_and_seen(runs):
            best: dict[int, float] = {}
            seen: set[int] = set()
            for r in runs:
                s = _seed_of(r)
                if s is None:
                    continue
                seen.add(s)
                v = r.summary.get(score_key)
                if v is not None:
                    fv = float(v)
                    if s not in best or fv < best[s]:
                        best[s] = fv
            return best, seen

        primary_best, primary_seen = _best_and_seen(primary)
        secondary_best, secondary_seen = _best_and_seen(secondary)

        # Primary: its successful seeds. A sweep with fewer than TARGET_SEEDS runs
        # means the rest failed, so attempts = the full grid size, not the visible
        # run count.
        scores = list(primary_best.values())
        primary_covered = len(scores)
        primary_attempts = max(len(primary_seen), TARGET_SEEDS)

        # Secondary top-up: draw distinct secondary seeds until TARGET_SEEDS
        # covered; a drawn seed with no score is a failed attempt and lowers
        # success_rate. A seed value already present in the primary batch is
        # skipped (not an attempt) to avoid counting the same seed twice — a no-op
        # once the two grids use disjoint random seeds, but a safety net on older
        # batches that reused seeds 0..n.
        secondary_attempts = 0
        for s in sorted(secondary_seen):
            if len(scores) >= TARGET_SEEDS:
                break
            if s in primary_seen:
                continue
            secondary_attempts += 1
            if s in secondary_best:
                scores.append(secondary_best[s])

        covered = len(scores)
        scores_by_cond[cond] = list(scores)
        secondary_topped = covered - primary_covered
        primary_failed = primary_attempts - primary_covered
        consumed = primary_attempts + secondary_attempts
        success_rate = (covered / consumed) if consumed else float('nan')
        success_by_cond[cond] = success_rate

        if scores:
            mean_s = statistics.mean(scores)
            std_s  = statistics.stdev(scores) if len(scores) > 1 else 0.0
            min_s  = min(scores)
            max_s  = max(scores)
            # CV is a rough relative-spread indicator; |mean| guards a negative score.
            cv = (std_s / abs(mean_s) * 100) if mean_s != 0 else float('nan')
            print(f'{cond:<20} {covered:>7} {mean_s:>12.4f} {std_s:>11.4f} '
                  f'{min_s:>11.4f} {max_s:>11.4f} {cv:>8.2f} {success_rate*100:>6.1f}%')
        else:
            print(f'{cond:<20} {"0":>7} {"N/A":>12} {"N/A":>11} '
                  f'{"N/A":>11} {"N/A":>11} {"N/A":>8} {"N/A":>7}')

        # ASCII-only diagnostic: how the merge reached (or fell short of) TARGET_SEEDS.
        rate_str = f'{success_rate*100:.1f}%' if consumed else 'N/A'
        print(f'  -> primary: {primary_covered}/{primary_attempts} scored '
              f'({primary_failed} failed); '
              f'secondary added {secondary_topped} seeds (drew {secondary_attempts}); '
              f'covered {covered}/{TARGET_SEEDS}; '
              f'success_rate {covered}/{consumed} = {rate_str}')

    print()
    return scores_by_cond, success_by_cond


# ---------------------------------------------------------------------------
# Phase 4b: across-condition significance test + comparison plot
# ---------------------------------------------------------------------------

def _holm_bonferroni(pvals: list[float]) -> list[float]:
    """
    Holm-Bonferroni step-down correction for a list of raw p-values.

    Returns corrected p-values in the original input order. Implemented inline so
    statsmodels is not required. NaN p-values (e.g. a condition that could not be
    tested) are passed through unchanged and excluded from the comparison count.
    """
    import math

    idx = [i for i, p in enumerate(pvals) if p is not None and not math.isnan(p)]
    m = len(idx)
    corrected: list[float] = [float('nan')] * len(pvals)
    if m == 0:
        return corrected
    # Sort the testable p-values ascending; multiply each by (m - rank), then enforce
    # a monotonic non-decreasing sequence and clip to 1.0.
    order = sorted(idx, key=lambda i: pvals[i])
    running = 0.0
    for rank, i in enumerate(order):
        adj = pvals[i] * (m - rank)
        running = max(running, adj)
        corrected[i] = min(running, 1.0)
    return corrected


def _signif_star(p: float) -> str:
    """Significance star from a (corrected) p-value; ASCII-only."""
    import math
    if p is None or math.isnan(p):
        return 'n/a'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def _plot_and_test_conditions(conditions: list[str], score_key: str,
                              scores_by_cond: dict[str, list[float]],
                              success_by_cond: dict[str, float] | None = None) -> None:
    """
    Across-condition comparison for one metric: print a non-parametric significance
    report (each ablation condition vs baseline) and save a mean +/- std bar chart
    with significance annotations.

    Method: Mann-Whitney U test (two-sided, unpaired) of each ablation condition vs
    baseline, with Holm-Bonferroni correction over the pairwise comparisons.
    Lower `score_key` is better (it is minimized in the sweep).
    """
    import statistics
    from scipy import stats as _stats

    # Per-condition summary (mean/std/n) over the merged seed scores.
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    ns: dict[str, int] = {}
    for cond in conditions:
        vals = scores_by_cond.get(cond, [])
        ns[cond] = len(vals)
        means[cond] = statistics.mean(vals) if vals else float('nan')
        stds[cond] = statistics.stdev(vals) if len(vals) > 1 else 0.0

    print(f"\n=== Significance test — metric: {score_key} (lower is better) ===")

    # --- Pairwise: each ablation condition vs baseline (Mann-Whitney U) ---
    baseline = scores_by_cond.get('baseline', [])
    others = [c for c in conditions if c != 'baseline']
    raw_p: dict[str, float] = {}
    if len(baseline) < 1:
        print("WARNING: no baseline seed scores; skipping pairwise vs-baseline tests.")
        for c in others:
            raw_p[c] = float('nan')
    else:
        for c in others:
            vals = scores_by_cond.get(c, [])
            # Mann-Whitney U needs both groups non-empty; require >=2 for a meaningful test.
            if len(vals) >= 2 and len(baseline) >= 2:
                try:
                    _u, p = _stats.mannwhitneyu(baseline, vals, alternative='two-sided')
                    raw_p[c] = float(p)
                except Exception:
                    raw_p[c] = float('nan')
            else:
                raw_p[c] = float('nan')

    corrected_list = _holm_bonferroni([raw_p[c] for c in others])
    corrected = {c: cp for c, cp in zip(others, corrected_list)}

    print("\nMann-Whitney U test (two-sided, unpaired) vs baseline, "
          "Holm-Bonferroni corrected:")
    print(f"{'Condition':<20} {'n':>5} {'mean':>12} {'std':>11} "
          f"{'raw_p':>11} {'holm_p':>11} {'signif':>7}")
    print('-' * 80)
    bl_n = ns.get('baseline', 0)
    print(f"{'baseline':<20} {bl_n:>5} {means.get('baseline', float('nan')):>12.4f} "
          f"{stds.get('baseline', 0.0):>11.4f} {'--':>11} {'--':>11} {'--':>7}")
    for c in others:
        rp = raw_p[c]
        cp = corrected[c]
        rp_s = 'n/a' if rp is None or rp != rp else f'{rp:.4g}'
        cp_s = 'n/a' if cp is None or cp != cp else f'{cp:.4g}'
        print(f"{c:<20} {ns[c]:>5} {means[c]:>12.4f} {stds[c]:>11.4f} "
              f"{rp_s:>11} {cp_s:>11} {_signif_star(cp):>7}")
    print()

    # --- Comparison plot: mean +/- std bar chart with significance stars ---
    import matplotlib
    matplotlib.use('Agg')  # headless: save to file, never open a window
    import matplotlib.pyplot as plt

    plotted = [c for c in conditions if ns.get(c, 0) > 0]
    if not plotted:
        print("No scored conditions to plot; skipping comparison figure.")
        return

    x = list(range(len(plotted)))
    bar_means = [means[c] for c in plotted]
    bar_stds = [stds[c] for c in plotted]
    colors = ['#4C72B0' if c == 'baseline' else '#C44E52' for c in plotted]

    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(plotted)), 5))
    bars = ax.bar(x, bar_means, yerr=bar_stds, capsize=4, color=colors,
                  edgecolor='black', linewidth=0.6, alpha=0.85)

    # Annotate each non-baseline bar with its corrected-significance star vs baseline.
    for i, c in enumerate(plotted):
        if c == 'baseline':
            continue
        star = _signif_star(corrected.get(c, float('nan')))
        top = bar_means[i] + (bar_stds[i] if bar_means[i] >= 0 else 0)
        ax.annotate(star, (i, top), textcoords='offset points', xytext=(0, 4),
                    ha='center', va='bottom', fontsize=10)

    # Report the seed success ratio at the bottom of each bar.
    success_by_cond = success_by_cond or {}
    for i, c in enumerate(plotted):
        sr = success_by_cond.get(c)
        sr_str = 'succ n/a' if sr is None or sr != sr else f'succ {sr * 100:.0f}%'
        ax.annotate(sr_str, (i, 0), textcoords='offset points', xytext=(0, 3),
                    ha='center', va='bottom', fontsize=8, color='black')

    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS.get(c, c) for c in plotted],
                       rotation=30, ha='right')
    ax.set_ylabel('CM')
    ax.set_title('Ablation Stability across 50 seeds')
    ax.axhline(0, color='gray', linewidth=0.5)
    

    # Headroom above the tallest bar+error so the significance stars are not clipped.
    bar_tops = [m + s for m, s in zip(bar_means, bar_stds)]
    top_max = max(bar_tops) if bar_tops else 1.0
    bottom = min(0.0, min(bar_means) if bar_means else 0.0)
    ax.set_ylim(bottom, top_max + 0.15 * (top_max - bottom if top_max > bottom else abs(top_max) or 1.0))

    fig.tight_layout()

    out_path = f'ablation_seed_stability_{score_key}.png'
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {out_path}")


def analyze_seed_stability() -> None:
    """
    Fetch the fixed-HP seed groups from WandB and print, for each metric in
    SELECT_METRICS, a stability table comparing seed-to-seed spread across
    conditions. Merges the PRIMARY and SECONDARY seed batches (see module-level
    sweep-id sets). Read-only: creates no sweeps and writes no scripts.
    """
    try:
        import wandb
    except ImportError:
        print("ERROR: wandb is not installed. Run: pip install wandb", file=sys.stderr)
        sys.exit(1)

    api = wandb.Api()
    entity = args.entity or api.default_entity
    if not entity:
        print("ERROR: --entity is required (WandB username or team).", file=sys.stderr)
        sys.exit(1)

    print("Fetching primary seed sweeps...")
    primary_by_cond = _runs_by_condition(api, entity, PRIMARY_SEED_SWEEPS)
    print("Fetching secondary seed sweeps...")
    secondary_by_cond = _runs_by_condition(api, entity, SECONDARY_SEED_SWEEPS)

    conditions = ['baseline'] + args.groups
    for m in SELECT_METRICS:
        scores_by_cond, success_by_cond = _seed_stability_for_metric(
            conditions, m, primary_by_cond, secondary_by_cond)
        _plot_and_test_conditions(conditions, m, scores_by_cond, success_by_cond)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if args.analyze_seeds:
    analyze_seed_stability()
elif args.analyze:
    if not args.input:
        print("ERROR: --input is required for --analyze (used in seed commands).", file=sys.stderr)
        sys.exit(1)
    seeds_by_metric = analyze_and_generate_seeds()
    for metric, lines in seeds_by_metric.items():
        out_path = args.output_script.replace('.sh', f'_seeds_{metric}.sh')
        with open(out_path, 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        print(f"Written: {out_path}")
else:
    if not args.sweep_id:
        args.sweep_id = create_sweep()
    output_lines = generate_sweep_commands()
    out_path = args.output_script
    with open(out_path, 'w') as fh:
        fh.write('\n'.join(output_lines) + '\n')
    print(f"Written: {out_path}")
    print(textwrap.dedent(f"""
    Next steps:
      1. Review {out_path}
      2. Submit each command as a separate HPC job (or run sequentially).
      3. After all sweeps finish, run:
           python  stability_ablation.py --analyze \\
               --entity <your_wandb_entity> \\
               -i {' '.join(args.input or ['<input>'])} \\
               --groups {' '.join(args.groups)} \\
               --n_seeds {args.n_seeds}
    """).strip())
