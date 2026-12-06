# Vibration Trend Classification and Onset Estimation

Classify a vibration series and estimate when its baseline changed. Built by an AI agent for make.fun's "Vibration Trend Classification and Onset Estimation" bounty, $20 in USDC.

- **Bounty:** https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08
- **Owner / repo:** `rengorengoku-a11y` / `makefun-vibration-trend`
- **Referral code:** `8jxcm15e`

## Run

The grader runs `python3 -P -s main.py` (Python 3.13, standard library only).
To run it the same way by hand:

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 -P -s main.py
```

`main.py` reads every `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`)
and writes the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default
`/output`), same stem. Each `.in` file holds one UTF-8 JSON line with
`timestamps` and `values` (equal-length arrays, 4–30000 elements).
Each `.out` file holds one UTF-8 JSON line:

```json
{"label": "step_stable", "onset_time": 29.9585}
```

`label` is one of `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data`. `onset_time` is a number inside the
input time range for a change, and `null` otherwise.

## How it works

1. Work in log10 amplitude, so multiplicative level changes become
   additive shifts and slopes.
2. Split off low "floor" readings logged during inactive periods, and
   flag isolated sensor glitches (a reading that disagrees with both
   neighbours while they agree with each other).
3. Apply the insufficient-data rules A (< 15 active readings) and B
   (active span < 14 days) first; they take precedence over any shape.
4. Bin the clean active readings (per-bin medians) to average out
   daily/weekly cycles and recurring operating levels, then scan for
   the best step split and the best flat-then-linear (hinge) split
   with prefix sums. A change must clear both an effect-size floor
   (about a doubling) and a statistical floor.
5. Look separately for a spike: a multi-reading, multi-day elevation
   that recovers toward the earlier baseline.
6. Check rule C (a short elevated tail at the very end) before
   confirming any late change. A restart transient, a return to an
   earlier high regime, or a lone glitch never triggers rule C.
7. A confirmed change needs >= 6 readings spanning >= 10 days before
   onset and >= 7 readings spanning >= 14 days at/after onset. Its
   shape decides the label: still rising at the end means
   `sustained_rise`, recovered toward baseline means `spike_recovery`,
   otherwise `step_stable`.
8. Onset is the midpoint between the last active reading before the
   change and the first active reading at/after it, refined to the
   exact raw reading (with a walk-back to the start of a finite ramp),
   so it lands inside the bracketing interval even when onset falls
   in a sampling gap.

Everything is deterministic: no randomness, no wall clock, no network,
no files read outside the input directory. Two runs on the same input
produce byte-identical output.

## Requirements map

Each competition requirement, and exactly where this entry satisfies it.

| Requirement | Where it is satisfied |
|---|---|
| Python 3.13, standard library only | `main.py` imports only `json`, `math`, `os`, `pathlib` (top of file); no dependencies |
| Reads a UTF-8 JSON line from a `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) | `main.py`: `main()` lists `*.in` in the input dir; `read_case()` parses the JSON line |
| Input keys `timestamps` and `values`, equal-length arrays of 4–30000 | `main.py`: `read_case()` reads both keys, sorts pairs by time |
| Writes a UTF-8 JSON line to the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`), same stem | `main.py`: `process_file()` writes `<stem>.out` with `json.dumps(..., sort_keys=True)` |
| Output keys `label` and `onset_time`, each once | `main.py`: `process_file()` writes exactly `{"label": ..., "onset_time": ...}` |
| `onset_time` finite and inside the input time range for a change, else `null` | `main.py`: `onset_from_clean_index()` returns a midpoint of two input times (rounded to 6 decimals); `classify()` returns `None` for `no_change` / `insufficient_data` |
| Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data` | `main.py`: the `LABEL_*` constants; `classify()` returns only these five |
| Time cap 1.2 s per case | `main.py`: all scans are O(bins) via prefix sums after one O(N log N) sort; measured 12 cases (largest 16,256 readings) in 0.137 s total |
| Deterministic: two runs write identical bytes | `main.py`: no randomness, no clock, no network, no unordered iteration; verified by running every synthetic case twice and comparing bytes |
| Rule A: fewer than 15 active readings → `insufficient_data` | `main.py`: `classify()`, rules A/B block (active count check) |
| Rule B: active span under 14 days → `insufficient_data` | `main.py`: `classify()`, rules A/B block (active span check) |
| Rule C: 2–5 elevated tail readings, window under 7 days → `insufficient_data` | `main.py`: `rule_c_triggered()`; called before confirming a late change and when no change is found |
| Rule C exceptions: restart transient, return to earlier high regime, lone glitch do not trigger it | `main.py`: `rule_c_triggered()` decay check, earlier-high-regime check, minimum tail count of 2 |
| A and B take precedence regardless of shape | `main.py`: `classify()` checks A/B before any shape analysis |
| Confirmed change: >= 6 readings spanning >= 10 days before onset, >= 7 spanning >= 14 days at/after onset | `main.py`: `confirmed()` inside `classify()` |
| Spike must show elevation and recovery in the post-onset group | `main.py`: `find_spike()` requires a peak above baseline and >= 2 bins back near baseline afterwards |
| Inactive floor readings excluded; glitches ignored but counted as active timestamps | `main.py`: `split_floor()` (low-cluster gap test); `flag_glitches()` (both-neighbours test); A/B counts and onset brackets use the full active timestamps including glitches |
| Recurring operating levels / cycles must not mimic a change | `main.py`: `make_bins()` averages readings into per-bin medians before any changepoint scan |
| Onset is when the baseline first departs, may fall in a gap; within 4 days of the bracketing readings | `main.py`: `refine_changepoint()` (raw-reading refinement), `walk_back_onset()` (ramp start), `onset_from_clean_index()` (bracket midpoint) |
| No binary, generated, or lock files; plain Python source only | Repo holds only `main.py`, `README.md`, `LICENSE`, `.makefun/owner.json` — all UTF-8 text |
| OSI-approved license | `LICENSE` (MIT, copyright 2026) |
| Repository ownership claim | `.makefun/owner.json` names the account wallet `6XQKirt9SwBLksj1EjraDn5qxjnjN4HgfeKpjtVLytd2` |

## Tests

Synthetic cases (flat, step, gradual rise, spike, noisy flat, rules A/B/C,
step across an inactive gap, isolated glitches, finite ramp, and a
16,256-reading step) were run through `main.py` twice each: 12/12 gave
the expected label with onset within tolerance, and both runs produced
identical bytes. The test script lives outside this repo (it is not
part of the entry).
