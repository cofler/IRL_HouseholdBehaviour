"""Resolution-derived scaling, shared by the training, scoring and plotting code.

The whole pipeline was calibrated on 4-hour data (6 steps per day): the Wasserstein
ceiling in hyperparameter_evaluation.py, the +/-3 sigma consumption clip and +/-3.6
action bound in environment.py, the gamma of config.yaml and the "x4" factors in the
plotting scripts all assume that step length. Running the same cluster at hourly
resolution changes three things at once - the spread and skew of the per-step `val`
distribution, the number of steps in an episode, and the physical meaning of one step
- so those constants stop describing the same quantity.

Every helper here is an exact no-op at the reference resolution: ``steps_per_day == 6``
gives ``steps_per_reference_block == 1``, ``spread_ratio == 1.0`` and
``scale_gamma(g) == g``. Four-hour runs therefore keep their historical behaviour
bit-for-bit, and hourly runs get the same quantity expressed at their own resolution.

The pivot around which everything is defined is the *reference block*: the 4-hour
window that one step of the reference resolution covers. Aggregating a finer series
into reference blocks reproduces the coarse series exactly (a 4-hour `val` is by
construction the mean of its four hourly values), which is what makes a metric
computed on reference blocks comparable across resolutions.
"""

import numpy as np
import pandas as pd

# 4-hour data: the resolution every hardcoded constant in the pipeline was tuned on.
REFERENCE_STEPS_PER_DAY = 6
REFERENCE_BLOCK_HOURS = 24.0 / REFERENCE_STEPS_PER_DAY   # 4.0 h


def infer_steps_per_day(timestamps, default=REFERENCE_STEPS_PER_DAY):
    """Number of sampling steps per day implied by a sequence of timestamps.

    Falls back to `default` when the axis has fewer than two entries, is not evenly
    spaced, or implies a step that does not divide a day.
    """
    try:
        ts = pd.DatetimeIndex(timestamps)
    except (TypeError, ValueError):
        return default
    if len(ts) < 2:
        return default
    median_delta = pd.Series(ts).diff().dropna().median()
    if pd.isna(median_delta) or median_delta <= pd.Timedelta(0):
        return default
    steps = int(round(pd.Timedelta(days=1) / median_delta))
    if steps < 1:
        return default
    if abs(pd.Timedelta(hours=24) / steps - median_delta) > pd.Timedelta(minutes=1):
        return default
    return steps


def hours_per_step(steps_per_day):
    """Physical duration of one step, in hours (4.0 at the reference resolution).

    `val` is a mean power in kWh/h, so this is the factor that turns a sum of steps
    into energy in kWh.
    """
    return 24.0 / float(steps_per_day)


def steps_per_reference_block(steps_per_day):
    """How many steps of this resolution make up one 4-hour reference block."""
    return max(1, int(round(REFERENCE_BLOCK_HOURS * steps_per_day / 24.0)))


def block_means(values, block):
    """Average the last axis of `values` over consecutive groups of `block` steps.

    A trailing partial block is dropped, so the result is always a whole number of
    blocks. `block == 1` returns the input unchanged, which is what keeps every
    reference-resolution call a no-op.
    """
    arr = np.asarray(values, dtype=float)
    if block <= 1:
        return arr
    n = (arr.shape[-1] // block) * block
    if n == 0:
        return arr
    return arr[..., :n].reshape(*arr.shape[:-1], n // block, block).mean(axis=-1)


def spread_ratio(values, steps_per_day, axis=-1):
    """Spread of a per-step series relative to its 4-hour reference-block spread.

    Returns ``std(values) / std(block_means(values))``, i.e. how much wider the
    per-step distribution is than the distribution of the same data averaged into
    4-hour blocks. It is 1.0 by construction at the reference resolution, and grows
    at finer resolutions because averaging removes intra-block variation.

    Metrics whose scale is proportional to the spread of `val` (the Wasserstein
    distance, the sigma-denominated observation bounds) can be divided or multiplied
    by this to express them at a fixed physical scale. Returns 1.0 when the ratio is
    not computable (constant or empty input), so a degenerate cluster cannot silently
    rescale a score.
    """
    arr = np.asarray(values, dtype=float)
    if axis != -1:
        arr = np.moveaxis(arr, axis, -1)
    block = steps_per_reference_block(steps_per_day)
    if block <= 1:
        return 1.0
    native = arr[np.isfinite(arr)]
    blocked = block_means(arr, block)
    blocked = blocked[np.isfinite(blocked)]
    if native.size < 2 or blocked.size < 2:
        return 1.0
    s_native, s_block = float(native.std()), float(blocked.std())
    if not np.isfinite(s_native) or not np.isfinite(s_block) or s_block <= 0:
        return 1.0
    return s_native / s_block


def scale_gamma(gamma, steps_per_day):
    """Discount factor that keeps the same *physical* horizon at any resolution.

    gamma discounts per step, so a fixed value shortens the horizon in hours as the
    steps get shorter: 0.99 over 6 steps/day is a ~16.7-day horizon, but only ~4.2
    days over 24 steps/day. Raising it to REFERENCE_STEPS_PER_DAY / steps_per_day
    makes the discount applied over one 4-hour reference block identical at any
    resolution - exactly, since the returned g satisfies
    ``g ** steps_per_reference_block(steps_per_day) == gamma``. 0.99 at 4h becomes
    0.99749 hourly. (The rule-of-thumb horizon (1 - gamma)^-1 in days is then equal
    to well under a percent, the residual being that formula's own approximation.)
    """
    g = float(gamma)
    if not 0.0 < g < 1.0:
        return g
    return float(g ** (REFERENCE_STEPS_PER_DAY / float(steps_per_day)))


def describe(steps_per_day):
    """One-line summary for run logs."""
    return (f"steps_per_day={steps_per_day} "
            f"({hours_per_step(steps_per_day):.3g} h/step, "
            f"{steps_per_reference_block(steps_per_day)} step(s) per "
            f"{REFERENCE_BLOCK_HOURS:.3g} h reference block)")
