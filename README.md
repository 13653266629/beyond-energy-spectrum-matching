# Reproducibility package

Accompanies the submission *"Beyond Energy-Spectrum Matching: A Multi-Criterion Framework for Evaluating Neural Turbulence Surrogates"*.
Readings current as of the 2026-12 revision (Computers & Fluids submission).
Public repository: https://github.com/13653266629/beyond-energy-spectrum-matching

## Contents

| Path | What it is |
|---|---|
| `code/solver2d.py` | 2D incompressible Navier–Stokes pseudospectral solver (vorticity form), including the C1–C9 reference-state calibration |
| `code/metrics.py` | The five evaluation metrics (M1–M5) |
| `code/train.py` | Training loop, loss terms (including the statistical-objective pushforward), inference-time constraint projections |
| `code/models.py` | FNO2d and CNN2d backbones imported by `train.py`, `eval_free.py`, `eval_model.py`, `analyze_grid.py` and `diag_free_temporal.py` |
| `code/eval_free.py` | Free-rollout evaluation — the verdict protocol (M4_free / M5_free) |
| `code/analyze_grid.py` | One-pass frontier readings: spectrum / flux / temporal autocorrelation / flatness / step size, plus out-of-band deviation ratios |
| `code/eval_model.py`, `code/diag_free_temporal.py`, `code/probe_timescale.py` | Auxiliary diagnostics (re-evaluation without retraining; temporal decorrelation; time-scale probe) |
| `code/cf_e8_pod.py` | POD--Galerkin baseline (E8; CPU) |
| `code/frozen_budget.py` | Reference-state vs frozen-field shell-wise enstrophy-budget closure (Figure 2d) |
| `code/cf_model_budget.py` | Trajectory-level shell-wise enstrophy-budget consistency diagnostic for model rollouts |
| `code/cf_p3_queue.py` | GPU queue that generated the CNN2d, R3 and seed-expansion checks (E7/E9/E10) |
| `code/cf_e11_queue.py` | GPU queue for the independent P1 replication batch (E11, fresh seeds 20--25 at fixed $w_{\mathrm{step}}=2$) |
| `code/make_stratified_split.py`, `code/eval_split_energy.py` | Build the time-blocked, initial-vorticity-energy-stratified train/test split and check its train/test balance (used for the C&F second-round re-split revalidation) |
| `code/extend_r3_windows.py` | Extend the R3 trajectory from step 60,000 to 120,000 to obtain the 40-window pool used for the stratified R3 20+20 split |
| `code/strat_retrain_queue.py`, `code/strat_evaluate.py` | Retrain the 48 core FNO/CNN arms on the stratified cache and evaluate them with the five statistics |
| `code/cf_recompute_floor.py` | Recompute the M4/M5 floors on a given split from a 300-step truth DNS free rollout against the pooled train+test reference |
| `data/state_R1_N256.npz` | Stationary-state snapshot of reference state R1 (N=256) — the starting point of all datasets |
| `data/test_subset_matched.json` | Energy-matched R1 test subset (21 of 40 window indices; mean $E=1.2146$ vs.\ training $1.2310$) |
| `data/stratified_split_R1.json`, `..._R2.json`, `..._R3_20_20.json` | Window indices (in the original caches), energy-balance statistics and seeds of the stratified re-split; R1/R2 are 40+40 and R3 is 20+20 |
| `data/strat_retrain_manifest.json`, `...result.json` | Configuration manifest and completion record of the 48-arm stratified retraining queue |
| `results/arms_readings.csv` | Per-arm readings across the full experiment history (one row per arm per source log). Legacy rows from logs predating the 2026-12-18 flux repair are retained for provenance; where a `results/cf-revision/*.json` entry exists, that entry is the authoritative repaired-instrument reading. |
| `results/grid_frontier.json` | Data behind the trade-off matrix figure |
| `results/cf-revision/*.json` | 32 result files: the 23 files behind the original-split tables of the 2026-12 revision, plus the six stratified result files `cf-strat-{r1_fno,r1_cnn,r2_fno,r2_cnn,r3_fno,pod-R1}.json` and the three stratified floor files `floor_strat_R{1,2,3}.json` |

## Environment

Python 3.10+ with `numpy` and `torch`. The solver and metrics are pure NumPy
(CPU); a GPU is only useful for training. Deterministic runs require setting the
cuDNN flags as done in `train.py` (`--deterministic`, on by default).

## Quick paths

**Evaluate a model with the verdict protocol** (the same numbers as the paper's
M4/M5):

```
python code/eval_free.py --model <path/to/model.pt> --free-steps 300 --kf 4 --knu 21
```

Add `--test-subset data/test_subset_matched.json` to restrict the free rollout to the
energy-matched 21-window subset (the reference statistics are then recomputed on the same
subset; the full 80-window reference is printed as an auxiliary check). `--json-out`
writes a summary record including the survival fraction. The evaluator supports both
FNO2d and CNN2d checkpoints selected by the checkpoint's `config.arch`. `--device` defaults
to `cpu` so evaluation runs on any host; pass `--device cuda` only where CUDA/cuFFT is
working. `--batch-windows` controls the number of windows rolled out together (default 8;
independent windows, speed only).

The evaluation band is computed on the fly (`lo = max(2*kf, 2)`,
`hi = max(2*kf + 1, min(int(0.8*k_nu), kmax))`) — [8, 16] for R1, [10, 16] for R2 and [12, 16] for R3 —
and is independent of any training-time band. The C4/C8 calibration prints use the rounded
edge `round(0.8*k_nu) = 17` for `k_nu = 21`; that is a calibration-only convention.

The archive includes the 1 MB snapshot but not the 991 MB window archive, trained checkpoints, or the experiment directories used by the queue scripts. Regenerate the windows from the snapshot with `train.py --from-state`, or point `eval_free.py` at a `model.pt` produced by `train.py`. The queue scripts are included as the exact generation/selection code for E7--E11; they expect the working `experiments/` and `outputs/` layout described in their headers. The bundled JSON files under `results/cf-revision/` are the authoritative readings from those runs.

**Import smoke test** (run from the package root):

```
python -c "import sys; sys.path.insert(0, 'code'); import models, metrics, solver2d, analyze_grid, train, eval_free"
```

**Recompute the frontier readings for a set of arms** (single free rollout per
arm; also reports the out-of-band ratios):

```
python code/analyze_grid.py --arms <arm1> <arm2> ... --kf 4 --knu 21 --json out.json
```

**Redraw the matrix figure from saved readings without rerunning any rollout:**

```
python code/analyze_grid.py --from-json results/grid_frontier.json --svg frontier.svg
```

**Regenerate the dataset from the snapshot** (deterministic given the seed):

```
python code/train.py --from-state data/state_R1_N256.npz --N 256 --nu 1e-3 ...
```

see `make_windows_from_state` in `train.py` for the window-cutting logic and its
leakage protections (non-overlapping windows, train-before-test ordering).

**Reproduce the stratified re-split workflow** (scripts and split metadata included; the ~1 GB window caches and checkpoints are not bundled):

```
# 1) from each original window cache, write a stratified cache and its balance report
python code/make_stratified_split.py --in-cache <orig_R1_cache.npz> --state data/state_R1_N256.npz --out-cache <R1_strat.npz> --report-json data/stratified_split_R1.json
python code/eval_split_energy.py --cache <R1_strat.npz> --state data/state_R1_N256.npz --report-json <energy_report.json>
# 2) recompute the floors on the new test windows from a 300-step truth DNS free rollout
python code/cf_recompute_floor.py --cache <R1_strat.npz> --state data/state_R1_N256.npz --kf 4 --out floor_strat_R1.json
# 3) retrain the 48 arms with the manifest (GPU; paths inside the manifest may need editing for your checkout)
python code/strat_retrain_queue.py --manifest data/strat_retrain_manifest.json
# 4) evaluate the five FNO/CNN groups and the R1 POD basis on the stratified cache
python code/strat_evaluate.py --groups r1_fno r1_cnn r2_fno r2_cnn r3_fno
python code/cf_e8_pod.py --data <R1_strat.npz> --arm-for-scale _strat_spec2_lam0 --out outputs/cf-strat-pod-R1.json
```

The three split JSONs in `data/` are the authoritative records of which original window indices went to train and test (seed 20261220); the per-arm outputs are the six `cf-strat-*.json` files and the floors are the three `floor_strat_*.json` files. For R3 the source pool is the 40-window cache obtained by `code/extend_r3_windows.py` from the original R3 checkpoint at step 60,000; the split metadata `stratified_split_R3_20_20.json` records the 20+20 selection. The archive includes the 1 MB R1 snapshot but not the 991 MB per-state window caches or trained checkpoints.

## What maps to what (paper → code)

| Paper | Code |
|---|---|
| §3.4 metric definitions (M4 / M5 / rho(8) / flatness) | `metrics.py` (`spectrum_deviation`, `flux_deviation`, `_flat` in `analyze_grid.py`) |
| §3.5 verdict protocol (free rollout, 300 steps, burn-in 150) | `eval_free.py` |
| §4.4 out-of-band ratios | `analyze_grid.py` (`_logdev`, `ratio_lo`, `ratio_hi`) |
| §3.6.1 code-version registry; §4.6 boundary-exploration rounds (historical) | `results/arms_readings.csv` |
| temporal diagnostics (autocorrelation, decorrelation time) | `diag_free_temporal.py`, `probe_timescale.py` |
| §4.1 shell-wise enstrophy-budget closure (truth vs frozen) | `frozen_budget.py` |
| §4.1 trajectory-level budget consistency diagnostic for model rollouts | `cf_model_budget.py`, `results/cf-revision/cf-model-budget.json` |

## Notes

- **Sampling floors** (the instrument's own noise level, R1): M4 floor = 0.0329
  (between-half estimate 0.0332), M5 floor = 0.0250 (half-vs-full estimate
  0.0260). These are different estimators, not a common scale; the symmetric
  variants are M4 0.0166 and M5 0.0520 (Appendix D of the paper).
- **Two conventions in the CSV**: the truth row's flatness is 8.248
  (second-half frames), while Table 1 uses 7.80 (all frames); the `refstep_*`
  files use full-frame steps (0.0791 / 0.0594), while Table 1 uses the test
  adjacent-frame steps (0.0746 / 0.0592).
- The snapshot is stored in physical units; `train.py` divides by `scale` (the
  std of the training data) internally.
- The numbers in `results/arms_readings.csv` come from two code generations
  (a training non-determinism fix in mid-project); each row carries its source
  log file. Do not compare absolute values across generations — see §3.6.1 / §6
  of the main text. The CSV is the 2026-11 snapshot of the full experiment
  library, compiled before the 2026-12-18 flux-instrument repair; its M5 column
  therefore carries the pre-repair flux readings. Where the two differ, the
  files in `results/cf-revision/` and the tables of the main text are
  authoritative.
- Flux (Pi) and spectrum (E) computations are verified against the metric
  definitions by design: the training-time flux loss uses the same normalization
  as M5, so "the model optimizes what we measure" holds by construction.
- **Split energy offset and stratified re-split**: the original release split is not energy-matched
  (mean total E: R1 1.2316 train vs 1.4127 test, +14.7%; R2 0.6972 vs 0.7102, +1.9%;
  R3 0.5899 vs 0.4567, -22.6%), and it is retained for the mechanism experiments. The C&F
  second-round response re-partitioned all windows by initial-frame total energy: R1/R2 are
  40+40 windows, R3 is 20+20 (after extending the trajectory to step 120,000), and the
  initial-frame / window-mean train-test differences are 0.66%/0.28% (R1), 1.02%/1.46% (R2),
  and 0.35%/0.79% (R3). All 48 core FNO/CNN arms were retrained and the R1 POD basis rebuilt
  on this split; the stratified floors (R1 0.0286/0.0387, R2 0.0189/0.0259, R3 0.0383/0.0297)
  differ from the original split-half floors. The family-level verdict is unchanged: 0/51
  evaluations pass the five-item screen (Section 4.7 and Supplementary Part F).
- **Energy-matched subset (original-split diagnostic)**: a 21-window R1 subset (mean total E
  1.2146 vs training 1.2310; indices in `data/test_subset_matched.json`) was used for the
  subset re-evaluation reported in the earlier revision
  (`results/cf-revision/cf-subset-eval.json`). It remains an original-split sensitivity check
  and is superseded by the stratified re-split for the core-family verdict.
- **Evaluation default**: `eval_free.py` defaults to 300 free-rollout steps (the verdict
  protocol); one-step or shorter rollouts are not the verdict protocol.
- **No checkpoints bundled**: the JSON result files record all numbers used in the
  tables; retraining E7/E9/E10/E11 requires a GPU and the source data archive used by
  `train.py`/the queue scripts.
