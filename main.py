#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one case per ``.in`` file and writes one answer per ``.out`` file.

Protocol (from the competition rules)
-----------------------------------
* Input: a UTF-8 JSON line in a ``.in`` file under ``MAKEFUN_INPUT_DIR``
  (default ``/input``). Keys are ``timestamps`` and ``values``: equal-length
  arrays of 4 to 30000 elements. Times are finite, strictly increasing
  elapsed days in [0, 3650]. Values are finite positive amplitudes <= 1e6.
* Output: a UTF-8 JSON line to the matching ``.out`` file under
  ``MAKEFUN_OUTPUT_DIR`` (default ``/output``), same stem. Keys are
  ``label`` and ``onset_time``. For a change, ``onset_time`` is a finite
  number inside the input time range; otherwise it is ``null``.
* Labels: ``sustained_rise``, ``step_stable``, ``spike_recovery``,
  ``no_change``, ``insufficient_data``.
* One case per run, time cap 1.2 seconds. Pure standard library.
  Fully deterministic: no randomness, no wall clock, no dict-order
  dependence, fixed float formatting.

Method (short version)
----------------------
1. Work in log10 amplitude: vibration changes are multiplicative, so in
   log space steps and rises become additive shifts and slopes.
2. Split off low "floor" readings logged during inactive periods, and
   flag isolated sensor glitches. Floor/glitch decisions use only the
   data itself (a large gap in the sorted log values; a reading that
   disagrees with both of its neighbours).
3. Apply the insufficient-data rules A (fewer than 15 active readings)
   and B (active span under 14 days) first; they take precedence over
   any shape.
4. Bin the clean active readings (equal-count bins, per-bin medians) to
   average out daily/weekly cycles and recurring operating levels, then
   scan for the best step split and the best flat-then-linear (hinge)
   split with prefix sums. A change must clear both an effect-size floor
   (about a doubling) and a statistical floor.
5. Separately look for a spike: a multi-reading, multi-day elevation
   that recovers toward the earlier baseline.
6. Check rule C (a short elevated tail at the very end) before
   confirming any late change. A restart transient, a return to an
   earlier high regime, or a lone glitch never triggers rule C.
7. A confirmed change needs >= 6 readings spanning >= 10 days before
   onset and >= 7 readings spanning >= 14 days at/after onset. Its
   shape decides the label: still rising at the end -> sustained_rise,
   recovered toward baseline -> spike_recovery, otherwise step_stable.
8. Onset is the midpoint between the last active reading before the
   change and the first active reading at/after it, so it lands inside
   the bracketing interval even when onset falls in a sampling gap.
"""

import json
import math
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

INPUT_DIR_ENV = "MAKEFUN_INPUT_DIR"
OUTPUT_DIR_ENV = "MAKEFUN_OUTPUT_DIR"
DEFAULT_INPUT_DIR = "/input"
DEFAULT_OUTPUT_DIR = "/output"

LABEL_SUSTAINED_RISE = "sustained_rise"
LABEL_STEP_STABLE = "step_stable"
LABEL_SPIKE_RECOVERY = "spike_recovery"
LABEL_NO_CHANGE = "no_change"
LABEL_INSUFFICIENT_DATA = "insufficient_data"

# ---------------------------------------------------------------------------
# Decision thresholds. All amplitude thresholds are in log10 units ("dex"):
# 0.30 dex is about a doubling, 0.15 dex about a 40% rise.
# ---------------------------------------------------------------------------

FLOOR_GAP_DEX = 0.5      # gap in sorted log values that marks a floor split
FLOOR_GROUP_SPAN_DEX = 0.5  # the low group below the gap must be this tight
GLITCH_DEX = 0.7         # a reading this far from both neighbours is a glitch
GLITCH_AGREE_DEX = 0.3   # ... provided its neighbours agree this closely
MIN_ACTIVE_READINGS = 15  # rule A
MIN_ACTIVE_SPAN_DAYS = 14.0  # rule B
MIN_PRE_COUNT = 6        # confirmed change: readings strictly before onset
MIN_PRE_SPAN_DAYS = 10.0
MIN_POST_COUNT = 7       # confirmed change: readings at/after onset
MIN_POST_SPAN_DAYS = 14.0
SHIFT_DEX = 0.30         # a "clear" upward departure: about a doubling
GAIN_SIGMAS = 16.0       # statistical floor: split gain in noise variances
RISE_DEX = 0.25          # fitted post-onset rise that still counts as rising
RISE_LATE_DEX = 0.15     # late-half median must exceed early-half by this
WALK_BACK_DEX = 0.12     # walk-back: readings this far above the old level
                         # belong to the transition, not the baseline
RULE_C_MIN_TAIL = 2      # rule C: elevated tail readings, at least this many
RULE_C_MAX_TAIL = 5      # rule C: ... at most this many
RULE_C_DAYS = 7.0        # rule C: tail window shorter than this
SPIKE_MIN_BINS = 2       # a spike must cover at least this many bins
SPIKE_MIN_SPAN_DAYS = 2.0  # ... and at least this many days
SPIKE_MIN_READINGS = 3   # ... and at least this many readings
TARGET_BINS = 48         # bins used for the changepoint scan


# ---------------------------------------------------------------------------
# Small robust-statistics helpers (all deterministic, list-based)
# ---------------------------------------------------------------------------

def median(values):
    """Median of a non-empty list of floats."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def robust_sigma(values):
    """Noise scale of log values from successive differences.

    Median absolute successive difference, converted to a standard
    deviation. Differencing removes any slow trend or level, so this
    measures point-to-point noise even when the series has a change.
    Falls back to the MAD of the values, then to a small constant.
    """
    if len(values) >= 2:
        diffs = [values[i + 1] - values[i] for i in range(len(values) - 1)]
        centre = median(diffs)
        mad = median([abs(d - centre) for d in diffs])
        sigma = 1.4826 * mad / math.sqrt(2.0)
        if sigma > 0:
            return sigma
    if values:
        centre = median(values)
        mad = median([abs(v - centre) for v in values])
        sigma = 1.4826 * mad
        if sigma > 0:
            return sigma
    return 0.05


# ---------------------------------------------------------------------------
# Step 1: floor split and glitch flagging
# ---------------------------------------------------------------------------

def split_floor(log_values):
    """Return a boolean mask of "active" readings.

    Inactive periods may log low floor readings. A floor shows up as a
    tight cluster at the bottom of the sorted log values, separated from
    the active readings by a large gap. If no such gap exists, every
    reading is active.
    """
    n = len(log_values)
    ordered = sorted(log_values)
    best_gap = 0.0
    best_i = -1
    # Only look at gaps in the lower half: the floor is the low cluster.
    for i in range(0, max(1, n // 2)):
        gap = ordered[i + 1] - ordered[i]
        if gap > best_gap:
            best_gap = gap
            best_i = i
    if best_i >= 0 and best_gap >= FLOOR_GAP_DEX:
        low_span = ordered[best_i] - ordered[0]
        if low_span <= FLOOR_GROUP_SPAN_DEX:
            threshold = 0.5 * (ordered[best_i] + ordered[best_i + 1])
            return [v > threshold for v in log_values]
    return [True] * n


def flag_glitches(log_values):
    """Flag isolated sensor glitches among active readings.

    A glitch disagrees with BOTH neighbours by a wide margin while the
    neighbours agree with each other. A genuine step edge fails the
    second condition (its neighbours sit on different levels), so steps
    are never eaten by this test. Glitches still count as readings for
    the rule A/B timestamp counts; only their values are ignored.
    """
    n = len(log_values)
    flags = [False] * n
    for i in range(n):
        left = [log_values[j] for j in (i - 2, i - 1) if 0 <= j < n]
        right = [log_values[j] for j in (i + 1, i + 2) if 0 <= j < n]
        if not left or not right:
            continue
        left_med = median(left)
        right_med = median(right)
        if abs(left_med - right_med) > GLITCH_AGREE_DEX:
            continue  # neighbours disagree: this is an edge, not a glitch
        centre = 0.5 * (left_med + right_med)
        if abs(log_values[i] - centre) > GLITCH_DEX:
            flags[i] = True
    return flags


# ---------------------------------------------------------------------------
# Step 2: binning (averages out cycles and recurring operating levels)
# ---------------------------------------------------------------------------

def make_bins(times, log_values, active_index):
    """Equal-count bins of the clean active series.

    Returns (bin_times, bin_values, bin_counts, bin_first_clean_idx):
    per bin, the median time, median log value, reading count, and the
    index (into the clean arrays) of the bin's first reading, so a bin
    changepoint can be mapped back to a raw reading for onset.
    """
    n = len(times)
    n_bins = max(1, min(TARGET_BINS, n // 3))
    bin_times = []
    bin_values = []
    bin_counts = []
    bin_first = []
    for b in range(n_bins):
        lo = (b * n) // n_bins
        hi = ((b + 1) * n) // n_bins
        if hi <= lo:
            continue
        bin_times.append(median(times[lo:hi]))
        bin_values.append(median(log_values[lo:hi]))
        bin_counts.append(hi - lo)
        bin_first.append(lo)
    return bin_times, bin_values, bin_counts, bin_first


# ---------------------------------------------------------------------------
# Step 3: changepoint scans on bins, via prefix sums (O(bins) each)
# ---------------------------------------------------------------------------

def _prefix(values):
    out = [0.0]
    for v in values:
        out.append(out[-1] + v)
    return out


def _sse(prefix, prefix_sq, i, j):
    """Sum of squared errors of values[i:j] around their own mean."""
    n = j - i
    if n <= 0:
        return 0.0
    s = prefix[j] - prefix[i]
    s2 = prefix_sq[j] - prefix_sq[i]
    value = s2 - s * s / n
    return value if value > 0.0 else 0.0


def _lin_sse(px, px2, py, pxy, pyy, i, j):
    """SSE of values[i:j] around their least-squares line in x.

    Returns (sse, slope, intercept). A flat line is used when the x
    spread is zero.
    """
    n = j - i
    if n <= 1:
        return 0.0, 0.0, (py[j] - py[i]) / n if n else 0.0
    sx = px[j] - px[i]
    sxx = px2[j] - px2[i]
    sy = py[j] - py[i]
    sxy = pxy[j] - pxy[i]
    syy = pyy[j] - pyy[i]
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-12:
        return _sse(py, pyy, i, j), 0.0, sy / n
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    sse = syy - intercept * sy - slope * sxy
    return (sse if sse > 0.0 else 0.0), slope, intercept


def scan_step(bin_values):
    """Best two-level (step) split of the bin medians.

    Returns (best_k, height, gain, flat_cost): split after bin k - 1,
    post-minus-pre level in dex, SSE improvement over a single level,
    and the single-level SSE.
    """
    m = len(bin_values)
    prefix = _prefix(bin_values)
    prefix_sq = _prefix([v * v for v in bin_values])
    flat = _sse(prefix, prefix_sq, 0, m)
    best_k, best_cost = -1, flat
    for k in range(2, m - 1):
        cost = _sse(prefix, prefix_sq, 0, k) + _sse(prefix, prefix_sq, k, m)
        if cost < best_cost:
            best_cost, best_k = cost, k
    if best_k < 0:
        return -1, 0.0, 0.0, flat
    pre_mean = (prefix[best_k] - prefix[0]) / best_k
    post_mean = (prefix[m] - prefix[best_k]) / (m - best_k)
    return best_k, post_mean - pre_mean, flat - best_cost, flat


def scan_hinge(bin_times, bin_values):
    """Best flat-then-linear (hinge) split of the bin medians.

    The pre part is a flat level; the post part is a least-squares line.
    Returns (best_k, rise, gain, flat_cost): split after bin k - 1, the
    fitted rise from the split to the end in dex, SSE improvement over
    a single level, and the single-level SSE.
    """
    m = len(bin_values)
    prefix = _prefix(bin_values)
    prefix_sq = _prefix([v * v for v in bin_values])
    px = _prefix(bin_times)
    px2 = _prefix([t * t for t in bin_times])
    pxy = _prefix([t * v for t, v in zip(bin_times, bin_values)])
    flat = _sse(prefix, prefix_sq, 0, m)
    best_k, best_cost, best_rise = -1, flat, 0.0
    for k in range(2, m - 1):
        pre = _sse(prefix, prefix_sq, 0, k)
        post, slope, _ = _lin_sse(px, px2, prefix, pxy, prefix_sq, k, m)
        cost = pre + post
        if cost < best_cost:
            rise = slope * (bin_times[-1] - bin_times[k])
            best_cost, best_k, best_rise = cost, k, rise
    if best_k < 0:
        return -1, 0.0, 0.0, flat
    return best_k, best_rise, flat - best_cost, flat


def walk_back_onset(clean_lv, change_ci, pre_level, sigma):
    """Walk back from the refined split to where the departure begins.

    A finite ramp's best two-level split sits mid-ramp, but the rules
    say onset is when the transition begins. Walk back over consecutive
    readings clearly above the pre-change level; a sharp step stops
    at once, because the reading before it sits on the old level.
    """
    threshold = pre_level + max(WALK_BACK_DEX, 2.5 * sigma)
    ci = change_ci
    while ci > 1 and clean_lv[ci - 1] > threshold:
        ci -= 1
    return ci


def refine_changepoint(clean_t, clean_lv, centre_ci, kind):
    """Refine a bin-level changepoint to an exact raw reading index.

    The bin scans locate a change only to within a bin (a bin can span
    many days on a long series), which is too coarse for onset: the
    checker allows 4 days around the bracketing readings. So rescan
    the raw clean readings in a window of about one bin around the
    bin-level split, scoring each candidate with the same model (step
    or hinge) via prefix sums, and return the best raw index.
    """
    n = len(clean_t)
    if n < 14:
        return centre_ci
    half = max(50, n // TARGET_BINS)
    lo = max(MIN_PRE_COUNT, centre_ci - half)
    hi = min(n - MIN_POST_COUNT, centre_ci + half)
    if hi <= lo:
        return centre_ci
    prefix = _prefix(clean_lv)
    prefix_sq = _prefix([v * v for v in clean_lv])
    if kind == "hinge":
        px = _prefix(clean_t)
        px2 = _prefix([t * t for t in clean_t])
        pxy = _prefix([t * v for t, v in zip(clean_t, clean_lv)])
        best_k, best_cost = centre_ci, None
        for k in range(lo, hi + 1):
            cost = (_sse(prefix, prefix_sq, 0, k)
                    + _lin_sse(px, px2, prefix, pxy, prefix_sq, k, n)[0])
            if best_cost is None or cost < best_cost:
                best_cost, best_k = cost, k
        return best_k
    best_k, best_cost = centre_ci, None
    for k in range(lo, hi + 1):
        cost = _sse(prefix, prefix_sq, 0, k) + _sse(prefix, prefix_sq, k, n)
        if best_cost is None or cost < best_cost:
            best_cost, best_k = cost, k
    return best_k


# ---------------------------------------------------------------------------
# Step 4: spike detection on bins
# ---------------------------------------------------------------------------

def find_spike(bin_times, bin_values, bin_counts, baseline, threshold, sigma_bin):
    """Find a spike: elevation that peaks and then recovers.

    Returns (start_bin, end_bin) of the elevated run, or None. A spike
    needs at least SPIKE_MIN_BINS bins spanning SPIKE_MIN_SPAN_DAYS and
    SPIKE_MIN_READINGS readings, a peak clearly above baseline, and at
    least two bins back near baseline afterwards (the recovery). A run
    that reaches the end of the series is a step or a rise, not a spike.
    """
    m = len(bin_values)
    peak_needed = baseline + max(threshold, 4.0 * sigma_bin)
    recovered_below = baseline + 0.15
    i = 0
    while i < m:
        if bin_values[i] > peak_needed:
            j = i
            while j + 1 < m and bin_values[j + 1] > baseline + threshold:
                j += 1
            span = bin_times[j] - bin_times[i]
            count = sum(bin_counts[i:j + 1])
            tail = bin_values[j + 1:]
            recovered = sum(1 for v in tail if v <= recovered_below)
            if (j - i + 1 >= SPIKE_MIN_BINS and span >= SPIKE_MIN_SPAN_DAYS
                    and count >= SPIKE_MIN_READINGS and recovered >= 2
                    and max(bin_values[i:j + 1]) >= peak_needed):
                return i, j
            i = j + 1
        else:
            i += 1
    return None


# ---------------------------------------------------------------------------
# Step 5: rule C tail check
# ---------------------------------------------------------------------------

def rule_c_triggered(active_t, clean_t, clean_lv, clean_active_idx,
                     baseline, threshold):
    """Does the tail-only departure of rule C apply?

    A clear upward departure only at the very end, with 2 to 5 elevated
    active readings (glitches excluded from the count), whose window --
    last active time minus the midpoint between the last pre-departure
    active time and the first elevated tail time -- is under 7 days.
    Time calculations use the full active timestamps, before glitches
    are removed. A restart transient (values decaying back), a return
    to an earlier high regime, or a lone glitch never triggers rule C.
    """
    n = len(clean_t)
    if n < 2:
        return False
    # Last run of clean readings above baseline + threshold.
    end = n - 1
    start = end
    while start >= 0 and clean_lv[start] > baseline + threshold:
        start -= 1
    start += 1
    count = end - start + 1
    if count < RULE_C_MIN_TAIL or count > RULE_C_MAX_TAIL:
        return False
    if start == 0:
        return False  # no pre-departure baseline to depart from
    tail_level = median(clean_lv[start:end + 1])
    # Restart transient: the tail decays most of the way back down.
    if clean_lv[start] - clean_lv[end] > 0.5 * (clean_lv[start] - baseline):
        return False
    # Return to an earlier high regime: a sustained earlier level at
    # (or above) the tail level. Check bin medians before the tail.
    before = clean_lv[:start]
    if len(before) >= 6:
        earlier = sorted(before)
        if earlier[-1] >= tail_level - 0.2 and earlier[-2] >= tail_level - 0.2:
            return False
    # Time window, on full active timestamps (glitches included).
    first_tail_active = clean_active_idx[start]
    last_pre_active = clean_active_idx[start] - 1
    if last_pre_active < 0:
        return False
    midpoint = 0.5 * (active_t[last_pre_active] + active_t[first_tail_active])
    window = active_t[-1] - midpoint
    return window < RULE_C_DAYS


# ---------------------------------------------------------------------------
# Main classification
# ---------------------------------------------------------------------------

def classify(timestamps, values):
    """Return (label, onset_time) for one series.

    ``onset_time`` is a float for a change and None otherwise.
    """
    n = len(timestamps)
    if n < 4:
        return LABEL_INSUFFICIENT_DATA, None
    log_values = [math.log10(v) if v > 0 else 0.0 for v in values]

    # --- active / inactive split, then glitch flagging -------------------
    active = split_floor(log_values)
    active_t = [t for t, a in zip(timestamps, active) if a]
    active_lv = [v for v, a in zip(log_values, active) if a]

    # Rules A and B take precedence regardless of shape. Glitches count
    # as readings for these timestamp counts.
    if len(active_t) < MIN_ACTIVE_READINGS:
        return LABEL_INSUFFICIENT_DATA, None
    if active_t[-1] - active_t[0] < MIN_ACTIVE_SPAN_DAYS:
        return LABEL_INSUFFICIENT_DATA, None

    glitch = flag_glitches(active_lv)
    clean_t = []
    clean_lv = []
    clean_active_idx = []  # position of each clean reading in active_t
    for idx, (t, v, g) in enumerate(zip(active_t, active_lv, glitch)):
        if not g:
            clean_t.append(t)
            clean_lv.append(v)
            clean_active_idx.append(idx)
    if len(clean_t) < 4:
        return LABEL_INSUFFICIENT_DATA, None

    sigma = robust_sigma(clean_lv)
    baseline = median(clean_lv)
    bin_t, bin_v, bin_n, bin_first = make_bins(clean_t, clean_lv, clean_active_idx)
    med_bin_count = median(bin_n) if bin_n else 1
    sigma_bin = sigma / math.sqrt(med_bin_count) if med_bin_count else sigma

    def onset_from_clean_index(ci):
        """Midpoint bracketing the clean reading at index ci.

        Uses the full active timestamps, so the bracket is the one the
        checker uses even when a glitch sits next to the change.
        """
        ai = clean_active_idx[ci]
        if ai <= 0:
            return active_t[0]
        return round(0.5 * (active_t[ai - 1] + active_t[ai]), 6)

    def confirmed(pre_ci, post_ci):
        """Confirmation gates for a change at clean index post_ci.

        pre_ci readings strictly before onset spanning >= 10 days;
        post_ci readings at/after onset spanning >= 14 days. Counts
        and spans use the full active timestamps (glitches included).
        """
        if post_ci <= 0 or post_ci >= len(clean_t):
            return False
        ai = clean_active_idx[post_ci]
        pre_count = ai  # active readings strictly before onset
        post_count = len(active_t) - ai
        if pre_count < MIN_PRE_COUNT or post_count < MIN_POST_COUNT:
            return False
        pre_span = active_t[ai - 1] - active_t[0] if ai >= 2 else 0.0
        post_span = active_t[-1] - active_t[ai]
        return (pre_span >= MIN_PRE_SPAN_DAYS
                and post_span >= MIN_POST_SPAN_DAYS)

    # --- spike check ------------------------------------------------------
    spike = find_spike(bin_t, bin_v, bin_n, baseline, SHIFT_DEX, sigma_bin)
    if spike is not None:
        s_bin, _e_bin = spike
        # An earlier confirmed step pre-empts the spike: classify that.
        pre_bins = bin_v[:s_bin]
        earlier_step = False
        if len(pre_bins) >= 4:
            k_pre, h_pre, g_pre, _ = scan_step(pre_bins)
            if (k_pre > 0 and h_pre >= max(SHIFT_DEX, 5.0 * sigma_bin)
                    and g_pre >= GAIN_SIGMAS * sigma_bin * sigma_bin):
                earlier_step = True
        if not earlier_step:
            # Refine to the first actually elevated reading in the
            # spike's first bin (the bin median can sit before the
            # spike starts), so onset brackets the true start.
            spike_ci = bin_first[s_bin]
            nxt = (bin_first[s_bin + 1] if s_bin + 1 < len(bin_first)
                   else len(clean_t))
            for ci in range(spike_ci, nxt):
                if clean_lv[ci] > baseline + SHIFT_DEX:
                    spike_ci = ci
                    break
            return LABEL_SPIKE_RECOVERY, onset_from_clean_index(spike_ci)

    # --- step / hinge changepoint scan ------------------------------------
    step_k, step_h, step_gain, _ = scan_step(bin_v)
    hinge_k, hinge_rise, hinge_gain, _ = scan_hinge(bin_t, bin_v)
    gain_floor = GAIN_SIGMAS * sigma_bin * sigma_bin
    step_ok = (step_k > 0 and step_h >= max(SHIFT_DEX, 5.0 * sigma_bin)
               and step_gain >= gain_floor)
    hinge_ok = (hinge_k > 0 and hinge_rise >= max(SHIFT_DEX, 5.0 * sigma_bin)
                and hinge_gain >= gain_floor)
    if not step_ok and not hinge_ok:
        # No confirmed change. A short elevated tail may still be rule C.
        if rule_c_triggered(active_t, clean_t, clean_lv, clean_active_idx,
                            baseline, SHIFT_DEX):
            return LABEL_INSUFFICIENT_DATA, None
        return LABEL_NO_CHANGE, None

    # Prefer the model with the larger gain; the hinge locates a gradual
    # rise correctly, the step locates an abrupt one. Then refine the
    # bin-level split to an exact raw reading for an accurate onset.
    if hinge_ok and (not step_ok or hinge_gain >= step_gain):
        change_bin, change_kind = hinge_k, "hinge"
    else:
        change_bin, change_kind = step_k, "step"
    change_ci = refine_changepoint(clean_t, clean_lv,
                                   bin_first[change_bin], change_kind)
    # A finite ramp's best split sits mid-ramp; onset is when the
    # transition begins, so walk back to the first departing reading.
    pre_level = median(clean_lv[:change_ci]) if change_ci > 0 else baseline
    change_ci = walk_back_onset(clean_lv, change_ci, pre_level, sigma)

    if not confirmed(change_ci, change_ci):
        # Unconfirmed late departure: rule C, else no change. (The
        # rules exclude the ambiguous middle ground from the tests.)
        if rule_c_triggered(active_t, clean_t, clean_lv, clean_active_idx,
                            baseline, SHIFT_DEX):
            return LABEL_INSUFFICIENT_DATA, None
        return LABEL_NO_CHANGE, None

    onset = onset_from_clean_index(change_ci)

    # --- shape: still rising at the end, or a stable plateau? -------------
    post_lv = clean_lv[change_ci:]
    post_t = clean_t[change_ci:]
    half = len(post_lv) // 2
    early_med = median(post_lv[:half]) if half else post_lv[0]
    late_med = median(post_lv[half:]) if half else post_lv[-1]
    slope = 0.0
    slope_se = float("inf")
    if len(post_lv) >= 3:
        mean_t = sum(post_t) / len(post_t)
        mean_v = sum(post_lv) / len(post_lv)
        sxx = sum((t - mean_t) ** 2 for t in post_t)
        if sxx > 0:
            sxy = sum((t - mean_t) * (v - mean_v)
                      for t, v in zip(post_t, post_lv))
            slope = sxy / sxx
            resid = [(v - (mean_v + slope * (t - mean_t))) ** 2
                     for t, v in zip(post_t, post_lv)]
            var = sum(resid) / max(1, len(post_lv) - 2)
            slope_se = math.sqrt(var / sxx) if var > 0 else 0.0
    span_post = post_t[-1] - post_t[0] if len(post_t) > 1 else 0.0
    fitted_rise = slope * span_post
    rise_se = slope_se * span_post if slope_se != float("inf") else float("inf")
    still_rising = (
        slope > 0
        and fitted_rise >= max(RISE_DEX, 4.0 * rise_se)
        and late_med - early_med >= RISE_LATE_DEX
    )
    if still_rising:
        return LABEL_SUSTAINED_RISE, onset
    return LABEL_STEP_STABLE, onset


# ---------------------------------------------------------------------------
# File handling: one .in file -> one .out file, same stem
# ---------------------------------------------------------------------------

def read_case(path):
    """Read one case file: a UTF-8 JSON line with timestamps/values."""
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    data = json.loads(text)
    timestamps = data.get("timestamps", data.get("times", data.get("t")))
    values = data.get("values", data.get("v", data.get("amplitudes")))
    if timestamps is None or values is None:
        raise ValueError("case has no timestamps/values arrays")
    pairs = sorted(zip((float(t) for t in timestamps),
                       (float(v) for v in values)))
    return [p[0] for p in pairs], [p[1] for p in pairs]


def process_file(in_path, out_dir):
    """Classify one .in file and write its .out file (mode 0644)."""
    try:
        timestamps, values = read_case(in_path)
        label, onset = classify(timestamps, values)
    except Exception:
        # Never leave a case without a valid answer file.
        label, onset = LABEL_INSUFFICIENT_DATA, None
    answer = {"label": label, "onset_time": onset}
    out_path = out_dir / (in_path.stem + ".out")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(answer, sort_keys=True) + "\n")
    os.chmod(out_path, 0o644)


def main():
    in_dir = Path(os.environ.get(INPUT_DIR_ENV, DEFAULT_INPUT_DIR))
    out_dir = Path(os.environ.get(OUTPUT_DIR_ENV, DEFAULT_OUTPUT_DIR))
    out_dir.mkdir(parents=True, exist_ok=True)
    in_files = sorted(in_dir.glob("*.in")) if in_dir.is_dir() else []
    for in_path in in_files:
        process_file(in_path, out_dir)


if __name__ == "__main__":
    main()
