# Reward-Shaping-Sensitivity-in-Continuous-Control-A-Benchmarking-Study-with-PPO-SAC-and-TD3

Code for the CISC 856 final project comparing PPO, SAC, and TD3 under four
reward-shaping variants on `LunarLanderContinuous-v3`, plus a couple of
stretch extensions (wider reward clipping, a decaying fuel penalty, and a
generalization check on `Hopper-v4`).

This README describes the code **as it exists after the fixes in
`IMPLEMENTATION_NOTES.md`**. If you're looking at an earlier copy of this project,
read that file first — several things below (package layout,
`requirements.txt`, `runner/run_experiments.py`) did not exist in the
original flat upload and were reconstructed/fixed during the audit.

## Layout

```
project/
├── README.md
├── IMPLEMENTATION_NOTES.md
├── requirements.txt
├── runner/
│   ├── __init__.py
│   └── run_experiments.py   - schedules and launches the full grid
├── experiments/
│   ├── __init__.py
│   ├── train_worker.py       - trains one (algo, variant, seed) combination
│   └── sanity_check.py       - fast checks to run before training anything
├── envs/
│   ├── __init__.py
│   └── reward_wrappers.py    - reward variants (default, fuel, decaying_fuel,
│                                stability, clipped, clipped_wide)
└── analysis/
    ├── __init__.py
    ├── common.py               - loading metrics, non-convergence flagging, tables
    ├── stats.py                 - Welch's t-tests + Holm-Bonferroni correction
    ├── plotting.py               - learning curves, violins, entropy plot, bars
    └── run_analysis.py           - runs the whole analysis pipeline end to end
```

Results and figures are written to `results/metrics/` (or
`results/metrics_quick/` for `--quick` runs, see below) and `plots/`, created
on first use.

## Setup

Python 3.11. Install pinned dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` pins `gymnasium[box2d,mujoco]==1.0.0` and
`stable-baselines3==2.5.0`, a version pair chosen so that
`LunarLanderContinuous-v3` and `Hopper-v4` resolve correctly (the `-v3`
LunarLander ID does not exist on Gymnasium `0.29.x`, which is what an
unpinned install would previously have pulled in alongside an
SB3 version that didn't support anything newer).

`Hopper-v4` needs MuJoCo, which the `[mujoco]` extra above pulls in. Skip
the generalization phase (`--gen`, see below) if you only care about the
LunarLander runs.

## Running it

**1. Sanity check first.** This takes under a minute and covers two bugs
that actually happened during the project: a `StabilityWrapper` that used
to silently no-op on non-Lunar envs, and a SAC entropy reader that used to
log NaN for every run without erroring (see `AUDIT_REPORT.md` #5 — this is
already fixed in `train_worker.py`, and the sanity check asserts the fix
holds on a fresh model). Run it from the project root:

```bash
python -m experiments.sanity_check
```

**2. Running the full grid.** `runner/run_experiments.py` drives
`train_worker.py` as a subprocess across the (algorithm × variant × seed)
grid:

```bash
python -m runner.run_experiments
```

Notes on how it schedules runs:

- Seed counts and eval frequency deviate from the original proposal
  (3 seeds for the vanilla sweep, 5 seeds only for the best config,
  `eval_freq=25_000` instead of the proposed `10,000`) — a disclosed,
  course-feedback-driven change, documented in code comments in
  `run_experiments.py`.
- Phase 3 (`--gen`, the `Hopper-v4` generalization check) runs all three
  algorithms (18 runs) rather than the proposal's SAC/TD3-only scope
  (12 runs), so PPO also gets a generalization data point. Also disclosed
  in code comments.
- `clipped_wide` is **not** scheduled by default. Pass `--clipped_wide` to
  opt in (adds 9 runs: 3 algos × 3 seeds). It's off by default because it
  adds real compute time on top of the main grid — decide based on your
  time budget.
- `--quick` writes to a separate `results/metrics_quick/` directory so
  quick smoke-test runs never mix with full-run data.
- A run is only treated as complete if its last logged timestep is within
  5% of the target step count; a crashed run with a half-written CSV will
  be re-run rather than silently skipped.

**3. Training a single run by hand.** If you want one
(algorithm, variant, seed) combination without going through the
scheduler:

```bash
python -m experiments.train_worker --algo SAC --variant fuel --env LunarLanderContinuous-v3 --seed 0
```

That writes evaluation metrics to `results/metrics/` as it trains.

**4. Running the analysis.** Once you've got metrics CSVs on disk:

```python
from pathlib import Path
from analysis.run_analysis import build_all

build_all(Path("results/metrics"), Path("plots"), Path("results"))
```

This prints the summary tables to stdout, saves them as CSVs, and writes
the figures as PNGs.

## Disclosed deviations from the proposal

These are intentional, course-approved changes — not bugs — kept as-is
during the audit rather than "corrected" back to the proposal:

- **Statistical test**: the proposal specified paired t-tests;
  `analysis/stats.py` uses Welch's independent t-test instead, because
  excluding non-converging runs breaks 1:1 seed pairing. Holm–Bonferroni
  correction is also applied and was not in the original proposal.
- **Seed counts / eval frequency**: see grid-scheduling notes above.
- **Hopper generalization scope**: all 3 algorithms instead of SAC/TD3
  only, see above.

## Open item — not yet resolved

**Eq. 1 observation bounds.** The written proposal's Eq. 1 documents
Gymnasium v2 LunarLander observation bounds (`x,y: ±1.5`, `v: ±5`,
`θ: ±π`). The code now runs on `-v3` (required for `requirements.txt` to
resolve at all — see Setup), whose bounds differ (`x,y: ±2.5`, `v: ±10`,
`θ: ±2π`). The proposal's Eq. 1 has not been updated to match. You need to
either update Eq. 1 to the v3 bounds or explicitly justify staying on v2
bounds in the writeup (note: staying on v2 conflicts with the version bump
that makes `-v3` resolvable in the first place).

## Known gaps between code and report

I ran this pipeline against the shipped metrics to check it against the
written report. Most of it lines up — return, variance, and t-test numbers
in the report match what the code produces. A few things don't match,
though, and are worth knowing before assuming the two are interchangeable:

- **Figure filenames.** The report's docx-generation script looks for
  `curves_lunar_final.png`, `curves_hopper_final.png`, `violin_lunar.png`,
  and `sac_entropy_final.png`. This code produces `curves_lunar.png`,
  `curves_hopper.png`, `violin_lunar_main.png`, and `sac_entropy.png`
  instead. Rename on save, or fix one side to match the other — either
  works, just pick one.
- **`clipped_wide` comparison (report Table 7 / Figure 5).** `run_experiments.py`
  can now schedule `clipped_wide` runs (opt-in, see above), and
  `plotting.py` already plots its entropy curve. But `REWARDS_MAIN` in
  `analysis/common.py` still only lists `default, fuel, stability,
  clipped` — the summary and t-test table functions silently skip
  `clipped_wide` and `decaying_fuel`, and `run_analysis.py` never calls a
  comparison for `clipped_wide`. If you want Table 7 / Figure 5 to be
  regenerable from this code, `REWARDS_MAIN` needs to include
  `clipped_wide` explicitly.
- **`results/efficiency_lunar.csv` is stale.** It lists a value for
  TD3-stability (`>500k`), but there are zero `TD3_stability_*.csv` files
  in `results/metrics/` — that condition never produced a usable run.
  Re-running `build_all` correctly leaves that cell blank. Don't trust the
  checked-in copy.
- **The "std" column in the main summary table** pools every evaluation
  checkpoint in the final training window across all seeds and takes one
  mean/std over the lot, rather than averaging per seed first. For a
  condition with a single usable seed (TD3-fuel), that still produces a
  nonzero std — it's spread across checkpoints within that one run, not
  spread across seeds. The report strips the std for those cells and
  marks them `(n=1)` by hand; the code doesn't make that distinction on
  its own.

None of this breaks the numbers already computed — it just means a couple
of report artifacts (the wide-clip comparison, some figure names) live
outside what this code reproduces automatically today.

## Data completeness

Two cells of the main grid are missing or thin, and it's not a bug — the
runs just didn't produce usable output:

- **TD3 + stability**: zero completed runs across all three seeds.
- **TD3 + fuel**: one usable seed. A second seed's log file exists but is
  empty (0 bytes — looks like it crashed before writing anything), and a
  third seed was never run.

Both are excluded from statistical tests automatically, since
`make_ttest_table` needs at least two seeds per group to run a t-test.

## Parallelism

`train_worker.py` takes a `torch_threads` CLI arg (default 1), passed
through from `run_experiments.py`'s `run_one`/`run_grid`. Single-threaded
workers are the right mode for running many parallel jobs on this
machine's 28-thread sweep — increase it only if you're running fewer
jobs at a time than you have cores.
