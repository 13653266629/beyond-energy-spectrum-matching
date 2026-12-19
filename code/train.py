"""Minimal runnable loop: training -> autoregressive rollout -> five-metric evaluation.

This is the only GPU-requiring piece of the pipeline; it is "done" only once torch
works end to end. It answers exactly one question: **does the pipeline run**.
The scientific conclusions live elsewhere.

One deliberate deviation from the design document (must be stated)
------------------------------------------------------------------
The design document places "model training" out of scope for the initial milestone,
but the acceptance criterion for the intermediate milestone says "train a minimal FNO
(20 epochs)". The acceptance criterion is followed here, at minimal scale (N=64), to
get the pipeline working -- not to produce conclusions.

**The constraint axis (--conserve)**: same network, different inference-time
constraints, five modes:
  none / global_e / global_z / global_ez / band_e.
  The first four are "global-total" constraints (post-hoc projection); **band_e is a
  "spectral constraint"** (projecting E(k) back to the initial value shell by shell).
  The global-vs-spectral pair is exactly the constraint-design counterpart of the
  paper's "state vs process" distinction.
  After the rollout, the Kendall tau between the E(k)-deviation ranking and the
  Pi(k)-deviation ranking is computed automatically -- the direct H1/H3 criterion.

  Note its roughness: the training data carry nu=1e-3, so the truth's E itself decays
  slowly, while the projection insists E stay exactly fixed -- a **deliberately
  imperfect constraint**, which is precisely how "total-quantity-only" methods
  typically operate. Read the conclusions accordingly.

Usage
----
  python train.py --N 64 --epochs 40
  python train.py --N 64 --epochs 40 --conserve none,global_e   # only two modes
  # the default --conserve all runs all five modes and reports the Kendall tau ranking agreement
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import metrics as M                       # noqa: E402
from models import FNO2d                  # noqa: E402
from solver2d import SolverConfig, SpectralNS2D, generate_trajectory  # noqa: E402

import torch                              # noqa: E402
import torch.nn.functional as F           # noqa: E402


def augment_isotropic(seq: np.ndarray) -> np.ndarray:
    """Rotations by 90 deg x k and mirror reflections: 8x augmentation.

    In isotropic turbulence on a periodic square domain, rotations and reflections are
    **exact symmetries** of the equations: they change neither E nor Z, nor the
    spectrum or spectral flux -- the same physics under a different orientation.
    Hence zero-cost legitimate augmentation, far cheaper than hyperparameter tuning.
    """
    out = []
    for k in range(4):
        r = np.rot90(seq, k, axes=(-2, -1))
        out.append(r)
        out.append(np.flip(r, axis=-1))
    return np.concatenate(out, axis=0).copy()


def gather_batch(seq: np.ndarray, ws: np.ndarray, js: np.ndarray, transform: int,
                 dev: str, scale: float) -> torch.Tensor:
    """Index a small batch by (window id, frame id), apply the isotropic transform,
    normalize, and move to the device.

    **Why batches must be gathered this way instead of moving all data to the GPU
    up front:**
    The original implementation was `tr[:, :-1].to(dev)` -- fine at N=64, but the
    256^2 dataset is 256^2 x 51 frames x 40 windows = 2.1 GB; with 8x augmentation
    that is **17 GB**, which blows up both RAM and VRAM.
    Now the data stay in memory as float32 numpy throughout, and each batch copies
    only B x 256^2 (2 MB) to the device.

    transform in 0..7: 4 rotations x 2 mirrors. Exact symmetry under isotropy,
    **E and Z unchanged**, so it is zero-cost legitimate augmentation. The x and y of
    the same sample must use the **same** transform, or the labels are wrong.
    """
    blk = np.ascontiguousarray(seq[ws, js])            # [B, N, N]
    t = torch.from_numpy(blk).unsqueeze(1)             # [B, 1, N, N]
    if transform:
        if transform & 4:
            t = torch.flip(t, dims=[-1])
        k = transform & 3
        if k:
            t = torch.rot90(t, k, dims=[-2, -1])
    return (t / scale).to(dev, non_blocking=True)


def rollout_loss(model: FNO2d, x0: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """pushforward: unroll pf_k steps, accumulating the loss step by step.

    Note: **must NOT** be decorated with @torch.no_grad() (a copy-paste from rollout
    once caused a "does not require grad" error) -- the graph must be kept for backward.
    """
    f = x0
    tot = 0.0
    for k in range(targets.shape[1]):
        f = model(f)
        tot = tot + F.mse_loss(f, targets[:, k])
    return tot / targets.shape[1]


@torch.no_grad()
def compute_ref_rho(tr: np.ndarray, dev: str, scale: float, max_lag: int = 6,
                    chunk: int = 4, cache: str = "") -> torch.Tensor:
    """Temporal autocorrelation rho(d) of the truth, d = 0..max_lag, returns [max_lag+1]. Cached to disk.

    Convention (exactly matched by diag_free_temporal.py): demean over space first, then
    inner-product divided by the norms at both ends, finally averaged over (window, t).
    **One frame = frame_stride solver steps; one model step is the same length, so the
    two rho curves are directly comparable.**

    Why it is needed: M1-M5 are all instantaneous spatial quantities and **none of them
    constrains time**. Measured: the statistical-objective pushforward pushes the step
    size to 4-7x the truth and the autocorrelation an order of magnitude faster (it even
    crosses zero around d ~ 4). This term is how the temporal dimension gets into the
    objective.
    """
    if cache and os.path.exists(cache):
        return torch.from_numpy(np.load(cache)["rho"]).to(dev)
    nB, nT = tr.shape[0], tr.shape[1]
    num = np.zeros(max_lag + 1)
    den = np.zeros(max_lag + 1)
    with torch.no_grad():
        for s in range(0, nB, chunk):
            blk = np.ascontiguousarray(tr[s:s + chunk])
            x = torch.from_numpy(blk).to(dev) / scale            # [b, nT, N, N]
            b, nT_ = x.shape[0], x.shape[1]
            xf = x.reshape(b * nT_, -1)
            xf = xf - xf.mean(1, keepdim=True)                   # demean over space
            nrm = xf.norm(dim=1).reshape(b, nT_)
            xr = xf.reshape(b, nT_, -1)
            for d in range(max_lag + 1):
                if nT_ - d <= 0:
                    continue
                a = xr[:, :nT_ - d]
                c = xr[:, d:]
                num[d] += float((a * c).sum(dim=2).sum())
                den[d] += float((nrm[:, :nT_ - d] * nrm[:, d:]).sum())
    rho = (num / np.maximum(den, 1e-30)).astype(np.float32)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, rho=rho)
    return torch.from_numpy(rho).to(dev)


def rollout_rho(frames: list[torch.Tensor], max_lag: int) -> torch.Tensor:
    """Compute the model's own rho(d) from the freely unrolled frame sequence, [max_lag+1].
    **The graph must be kept.**

    Same convention as compute_ref_rho. frames includes the initial value (length K+1).
    Note: **must NOT** be decorated with @torch.no_grad() -- this term must propagate
    gradients, otherwise it is "right value, zero gradient".
    """
    flat = [f.reshape(f.shape[0], -1) for f in frames]
    flat = [f - f.mean(1, keepdim=True) for f in flat]
    nrm = [f.norm(dim=1) for f in flat]
    K1 = len(flat)
    out = []
    for d in range(max_lag + 1):
        if K1 - d <= 0:
            out.append(torch.zeros((), device=frames[0].device))
            continue
        num = 0.0
        den = 0.0
        for t in range(K1 - d):
            num = num + (flat[t] * flat[t + d]).sum(dim=1)
            den = den + nrm[t] * nrm[t + d] + 1e-30
        out.append(((num / den).mean()) / (K1 - d))
    return torch.stack(out)


def rollout_step(frames: list[torch.Tensor]) -> torch.Tensor:
    """**Mean adjacent-frame relative change** over the unrolled sequence (differentiable, scalar).

    Same convention as `compute_ref_step` / `diag_free_activity.py`: per-frame change =
    `|f_{t+1}-f_t|.mean() / |f_t|.mean()`, then averaged over t and batch. R1 truth ~ 0.0746.

    **It complements rho(d), it does not replace it** -- the two plug different exits:
      . adding only `w_time`: the cheapest way to satisfy rho->1 is "the field does not
        move"; measured step size is pushed to **0.16x (frozen)**;
      . adding only `w_flux`: the optimizer steps too far across time; measured step
        **4.4x, rho crossing zero**;
      . **this term is the only scalar that penalizes "not moving" and "jittering"
        at the same time** (because it is unnormalized).

    WARNING: **this term has its own degenerate solution**: a small-amplitude random walk
    -- right step size, but direction memoryless (rho decays fast). Hence it **must be
    paired with `w_time`** and never used alone.

    WARNING: must NOT be decorated with @torch.no_grad().
    """
    tot = None
    for k in range(len(frames) - 1):
        a, b = frames[k], frames[k + 1]
        rel = (b - a).abs().mean(dim=(1, 2, 3)) / (a.abs().mean(dim=(1, 2, 3)) + 1e-30)
        tot = rel if tot is None else tot + rel
    return (tot / (len(frames) - 1)).mean()


def rollout_flat(frames: list[torch.Tensor]) -> torch.Tensor:
    """**Mean flatness** of the unrolled sequence (differentiable): `F = <(w-<w>)^4> / <(w-<w>)^2>^2`.

    Truth R1 measures **7.80** (tr+te all-frame convention; the same-convention
    "second-half frames" gives 8.25); a Gaussian field is exactly 3.
    WARNING: the old value 6.31 in earlier documents was an underestimate from "only 10
    windows" and has been corrected. **M1-M5 cannot see it at all** (all second-order/L2
    quantities). Measured: the trajectory-objective pushforward preserves intermittency
    (6.47/6.97); the statistical objective consistently breaks it (1.95-5.39).

    WARNING: **this term's degenerate solution coexists with the "frozen basin"**: the
    frozen field's F equals the truth frames', so **this term alone cannot stop freezing**.
    Stopping freezing requires **lengthening the rho lag** (the truth's rho(8)=0.878 is
    too close to 1; at lag<=6 "frozen" is only penalized by (1-0.918)^2 ~ 0.007).
    **The two terms must be used as a pair.**

    WARNING: must NOT be decorated with @torch.no_grad().
    """
    vals = []
    for f in frames:
        x = f.reshape(f.shape[0], -1)
        x = x - x.mean(dim=1, keepdim=True)
        m2 = (x ** 2).mean(dim=1)
        m4 = (x ** 4).mean(dim=1)
        # multiply first, clamp afterwards: `m2.clamp_min(1e-30)**2` underflows to 0 in float32 (1e-60 < 1.18e-38)
        vals.append(m4 / (m2 * m2).clamp_min(1e-30))
    return torch.stack(vals).mean()


@torch.no_grad()
def compute_ref_flat(tr: np.ndarray, dev: str, scale: float,
                     chunk: int = 8, cache: str = "") -> torch.Tensor:
    """Mean flatness of the truth (scalar). Computed on tr only (not te, to avoid leakage); cached to disk."""
    if cache and os.path.exists(cache):
        return torch.tensor(float(np.load(cache)["flat"]), device=dev)
    vals = []
    with torch.no_grad():
        for s in range(0, tr.shape[0], chunk):
            blk = np.ascontiguousarray(tr[s:s + chunk])
            x = torch.from_numpy(blk).to(dev) / scale          # [b, nT, N, N]
            x = x.reshape(-1, x.shape[-2] * x.shape[-1])
            x = x - x.mean(dim=1, keepdim=True)
            m2 = (x ** 2).mean(dim=1)
            m4 = (x ** 4).mean(dim=1)
            vals.append(m4 / (m2 * m2).clamp_min(1e-30))
    flat = float(torch.cat(vals).mean())
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, flat=flat)
    return torch.tensor(flat, device=dev)


@torch.no_grad()
def compute_ref_step(tr: np.ndarray, dev: str, scale: float,
                     cache: str = "") -> torch.Tensor:
    """**Adjacent-frame relative change** of the truth (absolute magnitude of the
    first-order temporal statistic), scalar.

    Convention is **term-by-term identical** to `truth_ref` / `diag_free_activity.py`:
    for each window, for each adjacent frame pair compute
    `|f_{t+1}-f_t|.mean() / |f_t|.mean()`, then average over all values. R1 measures ~ **0.0746** (frame stride 20 steps).
    Uses tr only (not te, to avoid leakage); cached to disk.

    **Why this term separately**: `rho(d)` is a **normalized** correlation, and the
    cheapest way to satisfy rho=1 is "the field does not move" (exactly the frozen basin
    measured earlier). The step size is the **unnormalized** first-order temporal
    statistic: **freezing pushes it to 0, jitter pushes it to 4-7x the truth.**
    **=> rho governs "memory across many steps", step size governs "amplitude of one
    step": the two are complementary, and both are needed.**
    """
    if cache and os.path.exists(cache):
        return torch.tensor(float(np.load(cache)["step"]), device=dev)
    vals = []
    with torch.no_grad():
        for i in range(tr.shape[0]):
            x = torch.from_numpy(np.ascontiguousarray(tr[i])).to(dev) / scale   # [T, N, N]
            for t in range(x.shape[0] - 1):
                a, b = x[t], x[t + 1]
                vals.append(float((b - a).abs().mean()) / (float(a.abs().mean()) + 1e-30))
    step = float(np.mean(vals))
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, step=step)
    return torch.tensor(step, device=dev)


def stat_rollout_loss(model: FNO2d, x0: torch.Tensor, ref_spec: torch.Tensor,
                      ref_flux: torch.Tensor, K: int, lo: int, hi: int,
                      w_flux: float = 1.0, w_mse: float = 0.0,
                      targets: torch.Tensor | None = None,
                      ref_rho: torch.Tensor | None = None, w_time: float = 0.0,
                      rho_lag: int = 6,
                      ref_flat: torch.Tensor | None = None,
                      w_flat: float = 0.0,
                      ref_step: torch.Tensor | None = None,
                      w_step: float = 0.0) -> torch.Tensor:
    """The **statistical-objective** pushforward: it only requires the **time-averaged
    statistics** after K free steps to land on the truth.

    Fundamental difference from rollout_loss (trajectory MSE):
      . rollout_loss requires the model to **track the truth step by step**. In a
        chaotic system, at large K this degenerates to "output the conditional mean" --
        confirmed by measurement: with K=20 the free rollout worsens by +119.8%.
      . this function **compares no trajectories**. The model may follow any trajectory
        unrelated to the truth, as long as its time-averaged E(k) and Pi_Z(k) land on
        the same statistics.

    **Why this is the only path that could ever touch Pi(k)**: the first three axes
    (constraint location / one-step auxiliary losses / trajectory pushforward) all watch
    "a specific field or a specific instantaneous statistic", while this function takes
    **the evaluation metric itself** as the training objective. So it is the
    **existence test** for the decoupling hypothesis:
      . if even this cannot buy Pi(k) -> the decoupling is very hard;
      . if it can -> the decoupling is a "target-design problem" -- equally important.

    WARNING: **it is a "home-field advantage" test**: lo/hi deliberately match the
    eval_free band (eval_free: lo=max(2*kf,2), hi=max(2*kf+1, min(0.8*k_nu, kmax))).
    This is intentional: **give it the best possible conditions and see whether it can.**

    WARNING: must NOT be decorated with @torch.no_grad() (the graph must be kept). After
    changing this term, **the gradient test must be rerun** (only it catches the
    "right value, zero gradient" class of errors).
    """
    f = x0
    frames = [x0]
    acc_e = None
    acc_p = None
    tot_mse = 0.0
    for k in range(K):
        f = model(f)
        frames.append(f)
        e = radial_spectrum_t(f)                       # [B, N//2+1]
        acc_e = e if acc_e is None else acc_e + e
        if w_flux > 0:
            p = radial_flux_t(f)
            acc_p = p if acc_p is None else acc_p + p
        if w_mse > 0 and targets is not None:
            tot_mse = tot_mse + F.mse_loss(f, targets[:, k])
    B = acc_e.shape[0]
    loss = spectral_log_loss(acc_e / K, ref_spec.expand(B, -1), lo, hi)
    if w_flux > 0:
        loss = loss + w_flux * flux_dev_loss(acc_p / K, ref_flux.expand(B, -1), lo, hi)
    if w_mse > 0 and targets is not None:
        loss = loss + w_mse * (tot_mse / K)
    # ---- temporal dimension: the model's rho(d) is aligned to the truth's rho(d)
    # This is the **only** loss term that constrains "how states connect"; all previous
    # terms only look at the marginal statistics of the visited states.
    if w_time > 0 and ref_rho is not None:
        lag = min(rho_lag, K)
        rho_m = rollout_rho(frames, lag)
        loss = loss + w_time * ((rho_m - ref_rho[:lag + 1]) ** 2).mean()
    # ---- fourth dimension: intermittency (flatness)
    # Must be paired with w_time (see the comment on rollout_flat: this term alone
    # cannot stop the "frozen basin").
    if w_flat > 0 and ref_flat is not None:
        flat_m = rollout_flat(frames)
        loss = loss + w_flat * ((flat_m - ref_flat) ** 2)
    # ---- first-order temporal statistic: the **absolute magnitude** of adjacent-frame
    # change (unnormalized)
    # Complementary to w_time: rho is normalized ("not moving" trivially satisfies
    # rho=1); this term is unnormalized (freezing -> 0, jitter -> 4-7x).
    # **It is the only scalar that penalizes both "not moving" and "jittering"**, but it
    # has its own "small-amplitude random walk" degeneracy (right step size, no direction
    # memory) => **must be paired with w_time**.
    if w_step > 0 and ref_step is not None:
        step_m = rollout_step(frames)
        loss = loss + w_step * ((step_m - ref_step) ** 2)
    return loss


@torch.no_grad()
def compute_ref_stats(tr: np.ndarray, dev: str, scale: float,
                      cache: str = "", chunk: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the truth's time-averaged E(k) and Pi_Z(k) from the **training data**;
    returns each as [1, N//2+1].

    Convention is exactly aligned with the reference in eval_free.py: **average over
    frames within each window first, then average over windows** -- equivalent to
    averaging over all frames (equal frame counts per window). An earlier version
    divided by frame count instead of window count, suppressing the reference spectrum
    51x and inflating M4_free to 5.27; hence the same convention here.

    WARNING: **uses tr only, never te.** eval_free's reference takes tr+te (that is
    evaluation, full truth is fine), but this is a **training objective** -- mixing test
    frames into it would be leakage. Both estimate the same physical quantity; the
    difference comes only from the reference state's ~1e5-step slow fluctuation.
    (Measurement to corroborate: on R1 this function gives E=1.2310, matching the
    "training-segment E=1.2316" in the data-generation log, while the train+test global
    mean is 1.1644 -- the difference is exactly that slow-fluctuation phase.)

    Chunked computation: radial_flux_t computes a Jacobian plus three FFTs internally;
    doing everything at once would blow up VRAM. Default chunk=2 (windows) ~ 102 frames
    per chunk, measured safe; before increasing it, compute the complex64 FFT footprint
    of chunk x nT frames (at 256^2, 1020 frames is already 535 MB, and the flux
    intermediates take it to several GB).

    The whole computation is deterministic (data-only), hence cached to disk -- measured
    ~3 minutes per call, unaffordable to repeat across multi-arm experiments.
    """
    nB, nT = tr.shape[0], tr.shape[1]
    if cache and os.path.exists(cache):
        d = np.load(cache)
        print(f"      reference stats from cache {os.path.basename(cache)}")
        return (torch.from_numpy(d["spec"]).to(dev),
                torch.from_numpy(d["flux"]).to(dev))
    acc_e = None
    acc_p = None
    with torch.no_grad():
        for s in range(0, nB, chunk):
            blk = np.ascontiguousarray(tr[s:s + chunk])
            t = torch.from_numpy(blk).unsqueeze(2).to(dev) / scale   # [b, nT, 1, N, N]
            b = t.shape[0]
            flat = t.reshape(-1, 1, t.shape[-2], t.shape[-1])
            e = radial_spectrum_t(flat)
            p = radial_flux_t(flat)
            e = e.reshape(b, nT, -1).mean(dim=1)                     # average over frames first
            p = p.reshape(b, nT, -1).mean(dim=1)
            acc_e = e.sum(0, keepdim=True) if acc_e is None else acc_e + e.sum(0, keepdim=True)
            acc_p = p.sum(0, keepdim=True) if acc_p is None else acc_p + p.sum(0, keepdim=True)
    ref_e, ref_p = acc_e / nB, acc_p / nB
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, spec=ref_e.cpu().numpy(), flux=ref_p.cpu().numpy())
        print(f"      reference stats cached -> {os.path.basename(cache)}")
    return ref_e, ref_p


# --------------------------------------------------------------- data

def make_sequences(cfg: SolverConfig, n_traj: int, steps: int, n_save: int,
                   seed0: int, tag: str = "", cache: str = "") -> tuple[np.ndarray, float]:
    """Generate n_traj trajectories with n_save frames each. Returns ([n_traj, n_save, N, N], seconds).

    Disk-cached: data generation is the most expensive step in the pipeline (~5 minutes
    for 100 trajectories at N=64; ~40x that at N=256). With the cache, repeat experiments
    pay only the training cost -- this is the dividing line for fast iteration.
    """
    if cache and os.path.exists(cache):
        d = np.load(cache)
        print(f"    using cache {os.path.basename(cache)}  shape={d['seq'].shape}")
        return d["seq"], 0.0

    out = []
    t0 = time.time()
    for i in range(n_traj):
        c = replace(cfg, seed=seed0 + i)
        traj = generate_trajectory(c, n_steps_total=steps, n_save=n_save, k0=4.0)
        out.append(traj["fields"].astype(np.float32))
        if (i + 1) % max(n_traj // 4, 1) == 0:
            el = time.time() - t0
            print(f"    generating {tag} {i + 1}/{n_traj}  elapsed {el:.0f}s  "
                  f"projected total {el / (i + 1) * n_traj:.0f}s")
    seq = np.stack(out)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, seq=seq)
        print(f"    cached -> {cache}")
    return seq, (time.time() - t0)


# ------------------------------------------------- windows from a stationary-state snapshot

def _slow_fluctuation_report(E_arr: np.ndarray, n_train: int, win_gap: int,
                            diag_every: int) -> None:
    """Slow-fluctuation self-check: is the sampling span wide enough, and are the
    training and test segments from the same distribution?

    This is the sole basis for "is the evaluation statistically trustworthy", so it
    **must run even on a cache hit** (E_series is stored in the cache). One earlier
    version returned early on cache hits and skipped the self-check -- forcing manual
    recomputation afterwards, effectively putting the most important quality control
    outside the cache.
    """
    if E_arr.size < 16:
        print("    too few E(t) samples to judge whether the span is sufficient.")
        return
    print(f"    E(t): mean {E_arr.mean():.4f}  std {E_arr.std():.4f}"
          f"(+-{E_arr.std() / E_arr.mean() * 100:.2f}%)"
          f"  range [{E_arr.min():.4f}, {E_arr.max():.4f}]")

    # Criterion 1: correlation between the first and second halves.
    # Deliberately NOT using "first zero crossing of the autocorrelation" -- the crossing
    # time captures the **fast** fluctuation (measured ~700 steps on R1) and would
    # produce false reassurance like "2.9 periods covered". What must be guarded against
    # is the **slow** fluctuation.
    if E_arr.size >= 16:
        x = E_arr - E_arr.mean()

        def _ac(frac: int) -> float:
            lag = max(1, (E_arr.size - 1) // frac)
            a, b = x[:-lag], x[lag:]
            return float(np.dot(a, b) / (np.sqrt(float(np.dot(a, a) * np.dot(b, b))) + 1e-30))

        ac4, ac2 = _ac(4), _ac(2)
        print(f"    slow-fluctuation autocorr: lag = span/4 -> {ac4:+.2f}; lag = span/2 -> {ac2:+.2f}")
        if ac2 > 0.5:
            print("    WARNING: first and second halves still highly correlated -> the span does not cover one full low-frequency fluctuation period.")
        elif abs(ac2) < 0.35:
            print("    OK: first and second halves are essentially decorrelated -> the sampling span is sufficient.")
        else:
            print("    ~: moderate correlation between halves; the span is barely sufficient.")

    # Criterion 2 (more important): training and test segments must be from the same
    # distribution. If they fall on different phases of the slow fluctuation, the model
    # trains on a colder state and is tested on a hotter one; the error is systematically
    # inflated -- and this bias has nothing to do with "conservation vs fidelity" and
    # would contaminate all conclusions.
    cut = int(round(n_train * win_gap / diag_every))
    cut = max(1, min(cut, E_arr.size - 1))
    a, b = E_arr[:cut], E_arr[cut:]
    rel = abs(b.mean() / a.mean() - 1.0) if a.mean() != 0 else float("nan")
    print(f"    training segment E={a.mean():.4f}+-{a.std():.4f}   "
          f"test segment E={b.mean():.4f}+-{b.std():.4f}   mean relative diff {rel * 100:.2f}%")
    if rel < 0.05:
        print("    OK: training and test segments are from the same distribution (mean diff < 5%).")
    else:
        print(f"    WARNING: the two segments' energy means differ by {rel * 100:.1f}%")
        print("    -> This is a phase difference caused by the system's **intrinsic slow fluctuation** (measured")
        print("       correlation time ~1e5 steps: structure functions saturate at 2*Var(E) at large scales -- a")
        print("       stationary process, not a random walk). It is **not a systematic bias** -- moving the")
        print("       split point changes the imbalance completely (six measured 2e5-step blocks average")
        print("       1.15/1.29/1.19/1.69/1.30/1.09; the test segment happens to cover that one large fluctuation).")
        print("       Impact: all models are compared on the same test set, so the **ranking is unaffected**,")
        print("       but absolute errors are inflated. Requirement: also run an **energy-matched subset** as a robustness check, and report this phase difference honestly in the paper.")


def make_windows_from_state(state_path: str, n_train: int, n_test: int, n_save: int,
                            frame_stride: int, win_gap: int, burn_in: int = 0,
                            cache: str = "",
                            ckpt_every: int = 20000) -> tuple[np.ndarray, np.ndarray, float]:
    """Start from the reference state's stationary-state snapshot, run one long
    trajectory, and cut it into non-overlapping windows.

    Returns (training windows [n_train, n_save, N, N], test windows [n_test, n_save, N, N], seconds).

    **Why cutting this way is valid, without spinning up N different initial conditions:**
    The forcing is deterministic (sin(4y)); damping and viscosity are dissipative ->
    the system has a unique attractor. Any initial condition converges to the same
    statistical stationary state. So "N different initial conditions" merely give N
    different time segments of the same attractor; taking different time segments of one
    long trajectory is statistically equivalent and vastly cheaper (by a factor of N,
    not a little).

    **Leakage protection (three rules, all mandatory):**
    (1) windows do not overlap: requires win_gap > single-window span, else raise --
        never pass silently;
    (2) training windows first, test windows after, naturally separated in time;
    (3) augmentation applies to the training set only (guaranteed by the caller --
        applying it to the test set would make multiple test samples copies of the same
        data and artificially shrink the error bars).

    **Checkpoint/resume (active when cache is given):**
    - every completed window is written to disk immediately as `cache.wins/wNNN.npy`
      (windows are independent, hence naturally resumable without recomputation);
    - every ckpt_every steps the solver state is written atomically to `cache.ckpt.npz`
      (with omega_hat, step count, E_series).
    Rerunning with the same cache resumes automatically after an interruption. Cost
    lesson: losing 2.5 h in calibration on 2026-09-26 due to missing checkpoints; without
    them here, pausing ten minutes early would cost 2.2 h.
    """
    span = (n_save - 1) * frame_stride
    if win_gap <= span:
        raise SystemExit(
            f"--win-gap({win_gap}) must be strictly greater than the single-window span({span}), "
            f"otherwise training and test windows overlap -- that is data leakage, "
            f"which must never pass silently")
    n_win = n_train + n_test
    total = (n_win - 1) * win_gap + span
    diag_every = 100
    # checkpoints must land on multiples of diag_every, otherwise a resume would insert
    # duplicate samples into E_series
    ckpt_every = max(diag_every, (ckpt_every // diag_every) * diag_every)

    # ---- cache hit: return directly, but **the self-check still runs**
    if cache and os.path.exists(cache):
        d = np.load(cache)
        print(f"    using cache {os.path.basename(cache)}  "
              f"train {d['tr'].shape} / test {d['te'].shape}")
        _slow_fluctuation_report(np.asarray(d["E_series"], dtype=float),
                                 n_train, win_gap, int(d["diag_every"]))
        return d["tr"], d["te"], 0.0

    with np.load(state_path, allow_pickle=True) as z:
        meta = z["meta"].item()
        w0 = np.asarray(z["omega_hat"]).astype(np.complex128)
    cfg = SolverConfig(**meta["config"])
    print(f"    snapshot {os.path.basename(state_path)}: "
          f"E={meta['snapshot_E']:.4f} Z={meta['snapshot_Z']:.4f} nu={cfg.nu:g}")
    print(f"    long trajectory {total + burn_in:,} steps (incl. burn-in {burn_in:,}) -> {n_win} windows"
          f" (each {n_save} frames x stride {frame_stride} = {span} steps; gap {win_gap} steps -> no overlap)")

    sim = SpectralNS2D(cfg)
    sim.omega_hat = w0

    T = burn_in + total
    want: dict[int, tuple[int, int]] = {}
    for i in range(n_win):
        base = burn_in + i * win_gap
        for j in range(n_save):
            want[base + j * frame_stride] = (i, j)
    frames = np.zeros((n_win, n_save, cfg.N, cfg.N), dtype=np.float32)

    win_dir = (cache + ".wins") if cache else ""
    ckpt = (cache + ".ckpt.npz") if cache else ""
    if win_dir:
        os.makedirs(win_dir, exist_ok=True)

    def _wpath(ii: int) -> str:
        return os.path.join(win_dir, f"w{ii:03d}.npy")

    start_s, E_series = 0, []
    if ckpt and os.path.exists(ckpt):
        # the handle must be closed explicitly via `with`. On Windows, np.load keeps the
        # file open, and a subsequent os.replace over the same path then raises WinError 5
        # (access denied) -- hit in practice (the first resume test failed precisely when
        # writing the checkpoint right after).
        with np.load(ckpt, allow_pickle=True) as zz:
            sim.omega_hat = np.asarray(zz["omega_hat"]).astype(np.complex128)
            start_s = int(zz["step"])
            E_series = [float(v) for v in zz["E_series"]]
        print(f"    [ckpt] resumed from checkpoint: {start_s:,}/{T:,} steps done"
              f" (config unchanged; a resumed run is equivalent to an uninterrupted one)", flush=True)
    n_loaded = 0
    if win_dir:
        for ii in range(n_win):
            if os.path.exists(_wpath(ii)):
                frames[ii] = np.load(_wpath(ii))
                n_loaded += 1
        if n_loaded:
            print(f"    read back {n_loaded} completed windows from disk (no recomputation)")

    t0 = time.time()
    for s in range(start_s, T + 1):
        if s % diag_every == 0:
            E_series.append(sim.energy())
        hit = want.get(s)
        if hit is not None:
            frames[hit[0], hit[1]] = np.fft.ifft2(sim.omega_hat).real
            if hit[1] == n_save - 1 and win_dir:
                np.save(_wpath(hit[0]), frames[hit[0]])   # write as soon as complete
        if s < T:
            sim.step()
        step_done = s + 1 - start_s
        # print every 10% or every ckpt_every steps (whichever is smaller): long runs must
        # show progress, otherwise a 15-hour job produces one line after 90+ minutes and
        # problems go unnoticed.
        print_every = max(1, min(max(1, (T - start_s) // 10), ckpt_every))
        if step_done > 0 and step_done % print_every == 0:
            el = time.time() - t0
            print(f"      slicing {s + 1:,}/{T:,}  elapsed {el:.0f}s  eta "
                  f"{el / step_done * (T - s - 1):.0f}s  E={sim.energy():.4e}", flush=True)
        if ckpt and step_done > 0 and s + 1 < T and (s + 1) % ckpt_every == 0:
            tmp = ckpt + ".tmp"
            with open(tmp, "wb") as fh:
                np.savez(fh, omega_hat=sim.omega_hat, step=np.array(s + 1),
                         E_series=np.array(E_series, dtype=float))
            os.replace(tmp, ckpt)     # atomic: a kill never leaves half a file

    wall = time.time() - t0
    tr, te = frames[:n_train], frames[n_train:]
    E_arr = np.array(E_series)
    _slow_fluctuation_report(E_arr, n_train, win_gap, diag_every)

    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, tr=tr, te=te, E_series=E_arr,
                            diag_every=diag_every)
        print(f"    cached -> {cache}")
        # WARNING: **never do batch deletions inside a run.**
        # Measured: the deletion guard in this environment intercepts at the **sandbox
        # layer**; `shutil.rmtree(ignore_errors=True)` does not help -- the process is
        # terminated outright and `ignore_errors` never takes effect.
        # The cost has been paid twice: v2 and v3 were both interrupted "after the cache
        # was written", killing training and all outputs. So only **report** leftovers
        # here and leave cleanup to a separate command (shards are ~1 GB, harmless).
        left = []
        if win_dir and os.path.isdir(win_dir):
            left.append(f"shard directory ({len(os.listdir(win_dir))} files)")
        if ckpt and os.path.exists(ckpt):
            left.append("solver checkpoint")
        if left:
            print(f"    intermediate products left on disk: {', '.join(left)}")
            print(f"      (the cache is self-sufficient; these are intermediates only; "
                  f"not affected by the sandbox deletion guard -- please clean up manually)")
        else:
            print("    no intermediate products left")
    return tr, te, wall


# ------------------------------------------------------- invariants (torch)

def energy_t(f: torch.Tensor) -> torch.Tensor:
    """Normalization identical to metrics.py: E = 0.5*sum|omega_hat|^2/k^2 / N^4, returns [B]."""
    N = f.shape[-1]
    w = torch.fft.fft2(f, dim=(-2, -1))
    kx = torch.fft.fftfreq(N, 1.0 / N, device=f.device)
    K2 = kx[:, None] ** 2 + kx[None, :] ** 2
    nz = K2 > 0
    return 0.5 * (w[..., nz].abs() ** 2 / K2[nz]).sum(-1) / N ** 4


def enstrophy_t(f: torch.Tensor) -> torch.Tensor:
    """Identical to metrics.py: Z = 0.5*sum_{k!=0}|omega_hat|^2 / N^4.

    **The zero mode must be excluded.** metrics._invariants goes through `_put()`,
    which zeroes omega_hat[0,0] before computing; energy_t also excludes the zero mode
    via `nz = K2 > 0`. If the DC mode were included here, then once the model output
    carries a nonzero mean (entirely possible for an FNO), the `global_z` / `global_ez`
    projections would pin **a different quantity** than what M2 actually measures -- and
    "we constrained it but it did not help" would become an illusion.

    This was a real bug caught by the audit: on synthetic fields with DC, the two
    definitions differ by **77%**.
    """
    N = f.shape[-1]
    w = torch.fft.fft2(f, dim=(-2, -1))
    kx = torch.fft.fftfreq(N, 1.0 / N, device=f.device)
    K2 = kx[:, None] ** 2 + kx[None, :] ** 2
    nz = K2 > 0
    return 0.5 * (w[..., nz].abs() ** 2).sum(-1) / N ** 4


# --------------------------------------------------------------- rollout machinery

_SHELL_IDX: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _shell_maps(N: int, dev) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For each (kx,ky) mode: its integer wavenumber shell, its k^2, and whether it lies
    inside the shell range.

    **Trap 1**: the |k| at the square corners goes up to sqrt(2)*(N/2) ~ 181, while the
    radial spectrum has only N/2+1 = 129 bins. metrics.py's convention is to **drop
    out-of-range modes**, and this must match exactly, otherwise the model-side and
    metric-side spectrum definitions disagree (which would make "fidelity" comparisons
    meaningless).

    **Trap 2**: index_add_ requires source and target to have the same rank, so the
    per-mode energy must be [B, N*N] rather than [N*N].

    Shell partition is tied to the grid -> cache it, do not recompute every call.
    """
    if N not in _SHELL_IDX:
        kx = torch.fft.fftfreq(N, 1.0 / N)
        K2 = (kx[:, None] ** 2 + kx[None, :] ** 2).flatten()
        raw = torch.round(torch.sqrt(K2)).long()
        in_range = raw <= N // 2
        _SHELL_IDX[N] = (raw.clamp(max=N // 2), K2, in_range)
    idx, K2, in_range = _SHELL_IDX[N]
    return idx.to(dev), K2.to(dev), in_range.to(dev)


def _mode_energy(w: torch.Tensor, K2: torch.Tensor, in_range: torch.Tensor,
                 N: int) -> torch.Tensor:
    """Per-mode energy [B, N*N], normalized as in metrics.py; out-of-range modes set to 0."""
    B = w.shape[0]
    valid = (K2 > 0) & in_range
    em = torch.zeros(B, K2.numel(), device=w.device, dtype=w.real.dtype)
    em[:, valid] = 0.5 * (w.reshape(B, -1)[:, valid].abs() ** 2) / K2[valid] / N ** 4
    return em


# ---- deterministic "sum by shell" (added 2026-10-07) ----
_SHELL_ONEHOT: dict = {}


def _shell_sum(values: torch.Tensor, idx: torch.Tensor, K: int) -> torch.Tensor:
    """Accumulate [B, tot] into [B, K] by idx -- a **deterministic** implementation.

    WARNING: no index_add_ -- the CUDA implementation uses atomicAdd and is
       **non-deterministic** (measured 2026-10-07: five runs on the same input,
       bitwise different results).
    WARNING: no cumsum either (also non-deterministic; noted in radial_flux_t).
    => use a one-hot matrix multiply: matmul is **measured deterministic** in this
       setting, and the one-hot matrix can be cached (depends only on tot/K/device/dtype).
       Numerical difference ~4e-5 (float32 accumulation order); cost 0.5 ms per call
       (vs 0.05 ms for index_add_) -- negligible against a 30 min arm.

    **Must be differentiable** (needed by the spectral loss): the gradient of matmul is
    likewise deterministic => satisfied.
    Same spirit as the radial_spectrum_t comment: **only a gradient test catches the
    "right value, zero gradient" class of errors**.
    """
    key = (values.shape[1], K, str(values.device), values.dtype)
    oh = _SHELL_ONEHOT.get(key)
    if oh is None:
        oh = torch.zeros(values.shape[1], K, device=values.device, dtype=values.dtype)
        oh.scatter_(1, idx.view(-1, 1).long(), 1.0)
        _SHELL_ONEHOT[key] = oh
    return values @ oh


def radial_spectrum_t(f: torch.Tensor) -> torch.Tensor:
    """Per-shell energy spectrum E(k), returns [B, N//2+1].

    **Absolutely must not be decorated with @torch.no_grad().** It is used in two places:
      - the inference-time band_e projection (called inside @torch.no_grad() rollout -- safe);
      - the training-time spectral loss (**must be differentiable**).
    Once it was decorated, and the consequence was: the spectral-loss value printed as
    usual, backward ran as usual, but the gradient of that term was identically zero --
    retraining with any lambda produced bitwise identical trajectories (measured: the
    per-row loss components for lambda=0.3/1/3 were exactly the same). **Only a gradient
    test catches this "right value, zero gradient" class of errors.**
    """
    N = f.shape[-1]
    w = torch.fft.fft2(f, dim=(-2, -1))
    idx, K2, in_range = _shell_maps(N, f.device)
    em = _mode_energy(w, K2, in_range, N)
    return _shell_sum(em, idx, N // 2 + 1)


@torch.no_grad()
def project_band_e(f: torch.Tensor, spec0: torch.Tensor) -> torch.Tensor:
    """Project f's **per-shell** energy spectrum E(k) exactly back to spec0 -> this is the "spectral constraint".

    It is far stronger than the global constraints: a global constraint pins only the
    total (one number), while the spectral constraint requires the energy at **every
    wavenumber** to match. The paper's core distinction is "state vs process", and this
    is its counterpart in constraint design.
    """
    N = f.shape[-1]
    B = f.shape[0]
    w = torch.fft.fft2(f, dim=(-2, -1))
    idx, K2, in_range = _shell_maps(N, f.device)
    em = _mode_energy(w, K2, in_range, N)
    cur = _shell_sum(em, idx, N // 2 + 1)
    scale_shell = torch.sqrt(spec0 / cur.clamp_min(1e-30))
    scale_shell[:, 0] = 1.0                      # the zero mode has no energy definition; pass it through
    scale_mode = scale_shell.gather(1, idx.unsqueeze(0).expand(B, -1))
    # out-of-range (corner) modes do not participate in the projection; keep them as-is
    scale_mode = torch.where(in_range.unsqueeze(0), scale_mode,
                             torch.ones_like(scale_mode))
    scale_mode = torch.nan_to_num(scale_mode, nan=1.0, posinf=1.0)
    w = (w.reshape(B, -1) * scale_mode).reshape(w.shape)
    return torch.fft.ifft2(w, dim=(-2, -1)).real


def flux_hat_t(f: torch.Tensor) -> torch.Tensor:
    """Jhat(psi, omega), dealiased. Same definition as solver2d._jacobian_hat, **differentiable**.

    J(psi,omega) = dpsi/dx * domega/dy - dpsi/dy * domega/dx, psi_hat = -omega_hat/k^2 (zero at k=0).
    The dealiasing kcut matches the solver (dealias x N/2 = N/3).
    """
    N = f.shape[-1]
    B = f.shape[0]
    w = torch.fft.fft2(f, dim=(-2, -1))                   # [B,1,N,N]
    kx = torch.fft.fftfreq(N, 1.0 / N, device=f.device)
    KX = kx[:, None].expand(N, N)
    KY = kx[None, :].expand(N, N)
    K2 = (KX ** 2 + KY ** 2).reshape(-1)                  # [N*N]
    nz = K2 > 0
    wf = w.reshape(B, -1)
    psi = torch.zeros_like(wf)
    psi[:, nz] = -wf[:, nz] / K2[nz]
    psi = psi.reshape(w.shape)
    ikx = (1j * KX)[None, None]
    iky = (1j * KY)[None, None]
    psi_x = torch.fft.ifft2(psi * ikx, dim=(-2, -1)).real
    psi_y = torch.fft.ifft2(psi * iky, dim=(-2, -1)).real
    w_x = torch.fft.ifft2(w * ikx, dim=(-2, -1)).real
    w_y = torch.fft.ifft2(w * iky, dim=(-2, -1)).real
    jac = psi_x * w_y - psi_y * w_x
    jh = torch.fft.fft2(jac, dim=(-2, -1))
    mask = (torch.sqrt(KX ** 2 + KY ** 2) <= (2.0 / 3.0) * (N / 2.0)).to(jh.real.dtype)
    return jh * mask


def radial_flux_t(f: torch.Tensor) -> torch.Tensor:
    """Per-shell enstrophy flux Pi_Z(k), **differentiable**. Returns [B, N//2+1].

    Pi_Z(k) := (1/N^4)*sum_{|k'|<=k} Re[conj(omega_hat)_{k'} * Jhat_{k'}]

    **It must be the same quantity as the evaluation metric.** If the flux loss were
    defined differently from M5, a "flux-specialist model" would not be specializing in
    what we measure, and the whole experiment would lose meaning. Verified pointwise
    against metrics._flux by the instrument-consistency tests.
    """
    N = f.shape[-1]
    B = f.shape[0]
    w = torch.fft.fft2(f, dim=(-2, -1))
    jh = flux_hat_t(f)
    integrand = (torch.conj(w) * jh).real.reshape(B, -1) / N ** 4
    idx, _k2, in_range = _shell_maps(N, f.device)
    band = _shell_sum(integrand * in_range.to(integrand.dtype), idx, N // 2 + 1)
    # WARNING: no torch.cumsum -- the CUDA cumsum_cuda_kernel has **no deterministic
    #    implementation** (measured 2026-10-06: torch.use_deterministic_algorithms(True)
    #    warns about it, and same-seed reruns produce different model.pt md5s).
    #    => replace the prefix sum with an upper-triangular matrix multiply: matmul has a
    #    deterministic implementation in deterministic mode. The tensor has only N//2+1
    #    columns (129 at 256^2), so the 129^2 cost is negligible; gradients are equivalent.
    # CORRECTION 2026-12-18: the 10-06 version used tril, which computes the SUFFIX sum
    #    out[k] = sum_{j>=k} band[j] = band[-1] - Pi(k-1) (i.e. -Pi(k-1) when sum Pi = 0):
    #    a sign flip plus a one-shell shift (caught by the independent float64 E2 check;
    #    test_instrument_consistency.py fails on it with relative difference 1.00).
    #    Prefix sum = band @ triu: (band @ U)[k] = sum_j band[j] * [j <= k].
    Kc = band.shape[1]
    _U = torch.triu(torch.ones(Kc, Kc, device=band.device, dtype=band.dtype))
    return band @ _U


def spectral_log_loss(pred_spec: torch.Tensor, true_spec: torch.Tensor,
                      lo: int, hi: int) -> torch.Tensor:
    """Per-shell log-spectrum deviation (averaged only over shells where the truth is
    above the dynamic-range floor).

    The dynamic-range floor is essential: on shells where the truth has dropped to
    machine noise, the log ratio produces huge spurious gradients. Same convention as
    metrics._valid_shells (rel=1e-8).
    """
    a = pred_spec[:, lo:hi + 1]
    b = true_spec[:, lo:hi + 1]
    floor = (1e-8 * b.max(dim=1, keepdim=True).values).clamp_min(1e-300)
    m = (b > floor).to(a.dtype)
    d = (torch.log(a.clamp_min(floor)) - torch.log(b.clamp_min(floor))).abs()
    return (d * m).sum() / m.sum().clamp_min(1.0)


def flux_dev_loss(pred_flux: torch.Tensor, true_flux: torch.Tensor,
                  lo: int, hi: int) -> torch.Tensor:
    """Flux deviation loss, normalized **exactly as** metrics.flux_deviation (M5):
    mean|dPi| / sqrt(mean(Pi_true^2)).

    Uses the truth RMS rather than sum|Pi|: the flux has positive and negative parts
    that cancel; using a sum of absolute values yields astronomical numbers when both
    numerator and denominator tend to zero (a trap already hit in the metric unit tests).
    """
    a = pred_flux[:, lo:hi + 1]
    b = true_flux[:, lo:hi + 1]
    denom = torch.sqrt((b ** 2).mean(dim=1, keepdim=True)).clamp_min(1e-30)
    return ((a - b).abs() / denom).mean()


@torch.no_grad()
def apply_constraint(pred: torch.Tensor, ref: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply the constraint to the **one-step** prediction; ref is that step's input (the
    reference state the constraint pins to).

    Corresponds to the step-by-step projection in rollout, but under one-step evaluation
    every step starts from the truth, so the reference comes from the **input frame**
    rather than the rollout's initial value.
    """
    if mode == "none":
        return pred
    if mode in ("global_e", "global_ez"):
        e0 = energy_t(ref)
        e = energy_t(pred)
        pred = pred * torch.sqrt(e0 / e.clamp_min(1e-30)).view(-1, 1, 1, 1)
    if mode in ("global_z", "global_ez"):
        z0 = enstrophy_t(ref)
        z = enstrophy_t(pred)
        pred = pred * torch.sqrt(z0 / z.clamp_min(1e-30)).view(-1, 1, 1, 1)
    if mode == "band_e":
        pred = project_band_e(pred, radial_spectrum_t(ref))
    return pred


@torch.no_grad()
def rollout(model: FNO2d, f0: torch.Tensor, n_steps: int,
            conserve: str = "none") -> torch.Tensor:
    """Autoregressive rollout; conserve selects "where the constraint is applied" (the
    experimental independent variable):

      none       no constraint
      global_e   project the **total energy** back to the initial value every step
      global_z   project the **total enstrophy** back every step
      global_ez  project both
      band_e     project the **per-wavenumber spectrum E(k)** back every step (spectral constraint)
                 <- the mode this paper cares most about: global vs spectral

    Note: these constraints are **inference-time post-processing**. Training-time soft
    penalties and in-network constraints are two other routes, not implemented here.
    """
    model.eval()
    f = f0
    frames = [f]
    e0 = energy_t(f0) if conserve in ("global_e", "global_ez") else None
    z0 = enstrophy_t(f0) if conserve in ("global_z", "global_ez") else None
    s0 = radial_spectrum_t(f0) if conserve == "band_e" else None
    for _ in range(n_steps):
        f = model(f)
        if conserve in ("global_e", "global_ez"):
            e = energy_t(f)
            f = f * torch.sqrt(e0 / e.clamp_min(1e-30)).view(-1, 1, 1, 1)
        if conserve in ("global_z", "global_ez"):
            z = enstrophy_t(f)
            f = f * torch.sqrt(z0 / z.clamp_min(1e-30)).view(-1, 1, 1, 1)
        if conserve == "band_e":
            f = project_band_e(f, s0)
        frames.append(f)
    return torch.stack(frames, dim=1)      # [B, T, 1, N, N]


def main() -> int:
    ap = argparse.ArgumentParser(description="minimal training loop")
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--nu", type=float, default=1e-3)
    ap.add_argument("--dt", type=float, default=5e-4)
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--train-steps", type=int, default=800)
    ap.add_argument("--n-save", type=int, default=21)
    ap.add_argument("--n-test", type=int, default=5)
    ap.add_argument("--test-steps", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--modes", type=int, default=16)
    ap.add_argument("--conserve", type=str, default="all",
                    help="constraint modes, comma-separated; 'all' expands to all five. "
                         "Options: none / global_e / global_z / global_ez / band_e. "
                         "The ranking test needs >=4 models to be meaningful")
    ap.add_argument("--roll-steps", type=int, default=0,
                    help="rollout steps; 0 = use the full test sequence length")
    ap.add_argument("--augment", action="store_true",
                    help="rotation/mirror augmentation x8 (an exact symmetry for isotropic turbulence, zero cost)")
    ap.add_argument("--pf-epochs", type=int, default=0,
                    help="pushforward fine-tuning epochs; 0 = none")
    ap.add_argument("--pf-k", type=int, default=6,
                    help="pushforward unroll length (steps)")
    ap.add_argument("--pf-batch", dest="pf_batch", type=int, default=0,
                    help="batch size for the pushforward phase; 0 = reuse --batch. "
                         "**Must be reduced at 256^2**: PF keeps the whole K-step unrolled "
                         "graph in VRAM; peak ~ 152 MB x batch x K. Measured: batch=8/K=6 "
                         "needs 7309 MB, **beyond the 6.44 GB card, spilling into shared "
                         "memory, 5x slower**; batch=4 needs only 3713 MB and runs 4.9x "
                         "faster (probe_pf_vram.py)")
    ap.add_argument("--pf-ckpt", dest="pf_ckpt", action="store_true",
                    help="use gradient checkpointing in the pushforward phase (activation "
                         "recompute in exchange for memory). **Numerically bitwise "
                         "equivalent to the original**, just ~20%% slower. "
                         "batch=8/K=6: 7309 -> 5648 MB")
    ap.add_argument("--pf-amp", dest="pf_amp", action="store_true",
                    help="bf16 mixed precision in the pushforward phase. Saves memory and "
                         "is faster, but introduces numerical noise -- **calibrate at small "
                         "scale first**. Combined with --pf-ckpt: batch=8/K=6 -> 3506 MB / 949 ms")
    ap.add_argument("--pf-lr-scale", dest="pf_lr_scale", type=float, default=0.3,
                    help="PF-phase learning rate = --lr x this factor. **Fine-tuning must "
                         "not be too aggressive** -- the main training's cosine schedule has "
                         "already decayed lr to 0; a large PF lr would wash out the converged "
                         "weights (measured: at 0.3x the PF loss drops only 11%% in 12 epochs)")
    ap.add_argument("--pf-objective", dest="pf_objective",
                    choices=["mse", "stats"], default="mse",
                    help="the PF optimization objective. mse = trajectory MSE (the original "
                         "implementation: track the truth step by step); **stats = statistical "
                         "objective** (require only that the time-averaged E(k)/Pi_Z(k) after "
                         "free unrolling lands on the truth, **comparing no trajectories**). "
                         "stats is the existence test for the decoupling hypothesis: the first "
                         "three axes all watch instantaneous quantities; only it takes **the "
                         "evaluation metric itself** as the training objective")
    ap.add_argument("--pf-w-flux", dest="pf_w_flux", type=float, default=1.0,
                    help="weight of the Pi_Z(k) term in the stats objective. 0 = spectrum only (ablation)")
    ap.add_argument("--pf-w-mse", dest="pf_w_mse", type=float, default=0.0,
                    help="weight of an added trajectory-MSE anchor in the stats objective "
                         "(0 = pure statistical objective, the cleanest test; >0 = mixed, to "
                         "see whether the anchor drags away the statistical gain)")
    ap.add_argument("--pf-stat-band", dest="pf_stat_band", type=str, default="8,16",
                    help="wavenumber band lo,hi for the stats objective. **Must match the "
                         "eval_free evaluation band** (eval_free: lo=max(2*kf,2), "
                         "hi=max(2*kf+1, min(0.8*k_nu, kmax))). "
                         "R1(kf=4,knu=21) -> 8,16; R2(kf=5,knu=21) -> 10,16")
    ap.add_argument("--pf-w-time", dest="pf_w_time", type=float, default=0.0,
                    help="**temporal-dimension weight**: align the model's rho(d) to the "
                         "truth's rho(d) (squared error). 0 = off (original behavior). This is "
                         "the **only loss term that constrains 'how states connect'** -- all "
                         "other terms (E(k)/Pi(k)/trajectory) look only at marginal statistics "
                         "of visited states. Measured: without it, the statistical PF pushes "
                         "the step size to 4-7x the truth and rho crosses zero around d~4. "
                         "**The goal is to test whether the space-time trade-off can be broken.**")
    ap.add_argument("--pf-rho-lag", dest="pf_rho_lag", type=int, default=6,
                    help="maximum lag (frames) of rho(d). Capped by K; too large pushes up "
                         "both VRAM and noise. **This is the key knob for stopping the "
                         "'frozen basin'**: the truth's rho(8)=0.878 is too close to 1, at "
                         "small lag 'the field does not move' is penalized only by "
                         "(1-rho_truth)^2 ~ 0.007, which is not enough. To genuinely rule out "
                         "freezing, extend the lag toward K.")
    ap.add_argument("--pf-w-flat", dest="pf_w_flat", type=float, default=0.0,
                    help="**intermittency (flatness) weight**: align the unrolled sequence's "
                         "mean flatness to the truth's (`F = <(w-<w>)^4>/<(w-<w>)^2>^2`; truth "
                         "7.80, Gaussian 3). **M1-M5 cannot see this dimension at all**; "
                         "measured: the statistical objective drives it from 7.80 down to "
                         "1.95-5.39. WARNING: **must be paired with --pf-w-time** -- the frozen "
                         "field's flatness equals the truth frames' by construction, so this "
                         "term alone cannot stop freezing.")
    ap.add_argument("--pf-w-step", dest="pf_w_step", type=float, default=0.0,
                    help="**first-order temporal statistic weight**: align the unrolled "
                         "sequence's mean **adjacent-frame relative change** to the truth's "
                         "(truth ~ 7.4%%). Complementary to --pf-w-time: rho(d) is a "
                         "**normalized** quantity, and 'the field does not move' trivially "
                         "satisfies rho=1; the step size is **unnormalized** -- freezing pushes "
                         "it to 0, jitter pushes it to 4-7x. **This term is the only scalar "
                         "that penalizes both 'not moving' and 'jittering'.** WARNING: it has "
                         "its own 'small-amplitude random walk' degeneracy (right step size, "
                         "direction memoryless) => **must be paired with --pf-w-time, never "
                         "used alone**.")
    ap.add_argument("--no-cache", action="store_true", help="disable the data cache")
    ap.add_argument("--from-state", dest="from_state", type=str, default="",
                    help="generate data from a reference state's stationary-state snapshot. "
                         "**This is the correct procedure from M2 onward**; without it the "
                         "data source falls back to decaying turbulence, which only validates "
                         "the pipeline")
    ap.add_argument("--frame-stride", dest="frame_stride", type=int, default=20,
                    help="solver steps between saved frames. R1's forcing-scale turnover "
                         "time tau_f ~ 0.164; tau_f/8 corresponds to 20 steps (dt=0.001)")
    ap.add_argument("--win-gap", dest="win_gap", type=int, default=2000,
                    help="start-to-start spacing between windows (steps); must be strictly "
                         "greater than (n_save-1)*frame-stride, otherwise training/test "
                         "windows overlap, i.e. data leakage")
    ap.add_argument("--burn-in", dest="burn_in", type=int, default=10000,
                    help="steps to discard before slicing, letting the snapshot's "
                         "instantaneous offset relax back to the neighborhood of the "
                         "statistical mean (R1's snapshot is ~7.9%% above the mean)")
    ap.add_argument("--data-ckpt-every", dest="data_ckpt_every", type=int, default=20000,
                    help="solver checkpoint interval (steps) during data generation. Disabled with --no-cache")
    ap.add_argument("--test-subset", dest="test_subset", type=str, default="",
                    help="evaluate only on this subset of test windows (JSON with an "
                         "'indices' field). For robustness checks: the reference state has a "
                         "~1e5-step slow fluctuation, so the training and test segments are "
                         "naturally on different phases; an energy-matched subset can verify "
                         "that the ranking conclusions are not driven by phase imbalance")
    # ---- Axis B: the training-objective axis (evidence source of the paper's main figure)
    ap.add_argument("--w-spectral", dest="w_spectral", type=float, default=0.0,
                    help="spectral loss weight: additionally penalize the per-shell log E(k) "
                         "deviation. **The core arm of Axis B** -- specialize in E(k), then "
                         "see whether Pi(k) follows")
    ap.add_argument("--w-flux", dest="w_flux", type=float, default=0.0,
                    help="flux loss weight: additionally penalize the Pi_Z(k) deviation "
                         "(symmetric test: a model specializing in Pi(k) -- is its spectrum "
                         "still correct?)")
    ap.add_argument("--loss-band", dest="loss_band", type=str, default="4,24",
                    help="wavenumber band lo,hi for the spectral/flux losses")
    ap.add_argument("--eval-mode", dest="eval_mode",
                    choices=["rollout", "onestep"], default="rollout",
                    help="evaluation mode. rollout = autoregressive (default; mixes in "
                         "compounding error); onestep = single-step (each step starts from "
                         "the truth, measuring instantaneous fidelity). **Prefer onestep when "
                         "adjudicating the decoupling hypothesis** -- it removes rollout "
                         "divergence as a confound")
    ap.add_argument("--deterministic", dest="deterministic", action="store_true", default=True,
                    help="enable cuDNN determinism (on by default; same-seed reproducibility)")
    ap.add_argument("--no-deterministic", dest="deterministic", action="store_false",
                    help="disable determinism (**only for reproducing pre-2026-10-06 arms**)")
    ap.add_argument("--seed", type=int, default=0,
                    help="random seed (initialization + data order). Default 0. "
                         "**Cross-seed error bars must use it** -- cross-window error bars "
                         "are much smaller than cross-seed ones, and using the former to "
                         "judge significance systematically overestimates it")
    ap.add_argument("--init-from", dest="init_from", type=str, default="",
                    help="load weights from a saved model.pt (fine-tune or continue on top "
                         "of it). **With --epochs 0 the main training is skipped and only PF "
                         "runs** -- trying PF hyperparameters then costs no 11-minute retrain, "
                         "and all PF arms provably start from **the same converged model**")
    ap.add_argument("--out", type=str, default="")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("warning: CUDA unavailable; training on CPU (50-100x slower).")
    out_dir = a.out or os.path.join(HERE, "experiments",
                                    f"{time.strftime('%Y-%m-%d')}_train_N{a.N}")
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)

    # If a snapshot is given, read the configuration from it first. Then the header below
    # prints the real grid and parameters rather than the command-line defaults -- otherwise
    # the first log line would show a misleading N.
    _meta = None
    if a.from_state:
        with np.load(a.from_state, allow_pickle=True) as _z:
            _meta = _z["meta"].item()
        a.N = _meta["config"]["N"]
        a.nu = _meta["config"]["nu"]
        a.dt = _meta["config"]["dt"]

    print("=" * 76)
    print(f"minimal training loop  N={a.N}  nu={a.nu}  epochs={a.epochs}  device={dev}")
    print("=" * 76)

    cfg = SolverConfig(N=a.N, nu=a.nu, dt=a.dt)
    cache_dir = os.path.join(HERE, "data")
    t0 = time.time()

    if a.from_state:
        # ---- correct path: generate from the reference state's stationary-state snapshot
        cfg = SolverConfig(**_meta["config"])
        stride = a.frame_stride
        d_interval = stride * a.dt
        k_band = (2, max(3, a.N // 3))
        print(f"data source: stationary-state snapshot (correct)  {a.n_train} train windows + {a.n_test} test windows, "
              f"{a.n_save} frames each, stride {stride} steps, d={d_interval:g}")
        wc = "" if a.no_cache else os.path.join(
            cache_dir,
            f"win_{os.path.basename(a.from_state).replace('.npz', '')}"
            f"_ntr{a.n_train}_nte{a.n_test}_sv{a.n_save}"
            f"_fs{a.frame_stride}_gap{a.win_gap}_bi{a.burn_in}.npz")
        tr, te, _ = make_windows_from_state(
            a.from_state, a.n_train, a.n_test, a.n_save,
            a.frame_stride, a.win_gap, a.burn_in, wc, a.data_ckpt_every)
        t_tr = t_te = 0.0
    else:
        # ---- legacy path: decaying turbulence. Kept so the pipeline can be exercised in
        #      isolation (fast, cheap), but it is not this project's physics problem --
        #      warn explicitly; never use it silently.
        print("!" * 76)
        print("warning: --from-state not given -- the data source is [decaying turbulence (no forcing)].")
        print("      This only validates the pipeline, **it must not be used for any scientific")
        print("      conclusion**: the cascade and spectral flux have a stable definition only in statistically stationary forced turbulence.")
        print("!" * 76)
        stride = max(1, a.train_steps // (a.n_save - 1))
        d_interval = stride * a.dt
        k_band = (2, max(3, a.N // 3))
        tc = "" if a.no_cache else os.path.join(
            cache_dir,
            f"seq_N{a.N}_nu{a.nu:g}_nt{a.n_train}_st{a.train_steps}_sv{a.n_save}.npz")
        te_c = "" if a.no_cache else os.path.join(
            cache_dir, f"seq_N{a.N}_nu{a.nu:g}_nt{a.n_test}_st{a.test_steps}"
                       f"_sv{a.test_steps // stride + 1}_test.npz")
        tr, t_tr = make_sequences(cfg, a.n_train, a.train_steps, a.n_save, 1000,
                                  "train", tc)
        te, t_te = make_sequences(cfg, a.n_test, a.test_steps,
                                  a.test_steps // stride + 1, 9000, "test", te_c)
    print(f"[1/4] data ready   generated {t_tr:.0f}s + {t_te:.0f}s   "
          f"shape train {tr.shape} / test {te.shape}")

    scale = float(np.std(tr))
    # Data stay in memory throughout (float32 numpy); **no materialized augmentation**, no
    # wholesale move to the GPU. See gather_batch: at 256^2 that would need 17 GB.
    n_pair = tr.shape[1] - 1
    n_sample = tr.shape[0] * n_pair
    pair_w = np.repeat(np.arange(tr.shape[0]), n_pair)
    pair_j = np.tile(np.arange(n_pair), tr.shape[0])
    print(f"      {n_sample} training pairs (augmented on demand within the batch"
          f"{', including rotation/mirror x8' if a.augment else ', no augmentation'}), scale={scale:.4f}")

    # The seed must be configurable: cross-seed error bars are the core of the model-to-model
    # comparison (does the gap survive a retraining?)
    torch.manual_seed(a.seed)
    # REPRODUCIBILITY (added 2026-10-06):
    #   Previously only manual_seed was set, not cuDNN determinism => **same-seed reruns were
    #   not reproducible**. Measured: two runs with the same config + same seed differed 4x in
    #   M5 (5.4x vs 21.3x), while six different seeds spanned only 1.7x -- the difference comes
    #   from cuDNN convolution backward non-determinism.
    #   => determinism is on by default; --no-deterministic restores the old behavior
    #   (WARNING: all legacy arms are non-deterministic; comparisons across that line must say so).
    if getattr(a, "deterministic", True):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # TF32 (on by default on Ada/Ampere) routes matmul through a low-precision
        # non-deterministic path => switch it off too. This improves both **reproducibility**
        # and **numerical precision**, at the cost of slightly slower matmuls.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        print("      [reproducibility] cuDNN determinism enabled (cudnn.deterministic=True . benchmark=False)")
    else:
        print("      [reproducibility] WARNING: determinism disabled -- same-seed reruns are **not reproducible** (for legacy-arm reproduction only)")
    model = FNO2d(modes=a.modes, width=a.width, n_layers=4).to(dev)
    if a.init_from:
        _ck = torch.load(a.init_from, map_location=dev)
        _sd = _ck["model"] if isinstance(_ck, dict) and "model" in _ck else _ck
        model.load_state_dict(_sd)
        print(f"      weights loaded <- {os.path.basename(a.init_from)}"
              f"{' (main training skipped, PF only)' if a.epochs == 0 else ''}")
    n_par = model.n_params()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs))
    n_batch = (n_sample + a.batch - 1) // a.batch
    rng = np.random.default_rng(a.seed)

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None

    # ---- Axis B: loss configuration
    lo_l, hi_l = (int(x) for x in a.loss_band.split(","))
    if a.w_spectral > 0 or a.w_flux > 0:
        print(f"      loss terms (Axis B): L2 + {a.w_spectral:g}*logE(k) "
              f"+ {a.w_flux:g}*Pi_Z(k), band k in [{lo_l},{hi_l}]")
    else:
        print("      loss term: pure L2 (Axis B not enabled)")

    for ep in range(1, a.epochs + 1):
        order = rng.permutation(n_sample)
        tot = 0.0
        acc_comp = {"l2": 0.0, "spec": 0.0, "flux": 0.0}
        for b in range(n_batch):
            sel = order[b * a.batch:(b + 1) * a.batch]
            tf = int(rng.integers(0, 8)) if a.augment else 0
            xs = gather_batch(tr, pair_w[sel], pair_j[sel], tf, dev, scale)
            ys = gather_batch(tr, pair_w[sel], pair_j[sel] + 1, tf, dev, scale)
            opt.zero_grad(set_to_none=True)
            pred = model(xs)
            l2 = F.mse_loss(pred, ys)
            loss = l2
            if a.w_spectral > 0:
                ls = spectral_log_loss(radial_spectrum_t(pred),
                                       radial_spectrum_t(ys), lo_l, hi_l)
                loss = loss + a.w_spectral * ls
                acc_comp["spec"] += float(ls) * len(sel)
            if a.w_flux > 0:
                lf = flux_dev_loss(radial_flux_t(pred),
                                   radial_flux_t(ys), lo_l, hi_l)
                loss = loss + a.w_flux * lf
                acc_comp["flux"] += float(lf) * len(sel)
            loss.backward()
            opt.step()
            tot += float(loss) * len(sel)
            acc_comp["l2"] += float(l2) * len(sel)
        sched.step()
        if ep % max(1, a.epochs // 8) == 0 or ep == 1:
            extra = ""
            if a.w_spectral > 0:
                extra += f"  logE={acc_comp['spec'] / n_sample:.4f}"
            if a.w_flux > 0:
                extra += f"  Pi_dev={acc_comp['flux'] / n_sample:.4f}"
            print(f"      epoch {ep:>3}/{a.epochs}  loss={tot / n_sample:.3e}"
                  f"  l2={acc_comp['l2'] / n_sample:.3e}{extra}"
                  f"  lr={sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s",
                  flush=True)
    # ---- pushforward fine-tuning: directly optimize the K-step unrolled error
    # The standard remedy for unstable long rollouts. Single-step training learns well but
    # blows up on the first rollout precisely because the training objective and the
    # deployment objective (autoregressive long rollout) disagree.
    if a.pf_epochs > 0:
        K = max(1, a.pf_k)
        nB, nT = tr.shape[0], tr.shape[1]
        if nT < K + 2:
            print(f"      skipping pushforward: sequence length {nT} too short to unroll {K} steps")
        else:
            model.train()
            # ---- memory strategy: PF keeps the whole K-step unrolled graph; peak ~ 152 MB x batch x K.
            #      At 256^2, batch=8/K=6 needs 7309 MB, beyond the 6.44 GB card -> spilling to
            #      shared memory, 5x slower. Measured (probe_pf_vram.py): three independent
            #      levers -- smaller batch, gradient checkpointing, bf16.
            pfb = a.pf_batch if a.pf_batch > 0 else a.batch
            if a.pf_ckpt:
                model.ckpt = True
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            opt2 = torch.optim.Adam(model.parameters(), lr=a.lr * a.pf_lr_scale)
            tpf = time.time()
            nb = (nB + pfb - 1) // pfb
            stats_mode = (a.pf_objective == "stats")
            ref_spec = ref_flux = None
            if stats_mode:
                slo, shi = (int(v) for v in a.pf_stat_band.split(","))
                _rk = (f"refstats_{os.path.basename(a.from_state).replace('.npz', '')}"
                       f"_ntr{a.n_train}_sv{a.n_save}_fs{a.frame_stride}"
                       f"_gap{a.win_gap}_bi{a.burn_in}.npz")
                ref_spec, ref_flux = compute_ref_stats(
                    tr, dev, scale, cache=os.path.join(HERE, "data", _rk))
                ref_rho = None
                if a.pf_w_time > 0:
                    _rk2 = (f"refrho_lag{a.pf_rho_lag}_"
                            f"{os.path.basename(a.from_state).replace('.npz', '')}"
                            f"_ntr{a.n_train}_sv{a.n_save}_fs{a.frame_stride}"
                            f"_gap{a.win_gap}_bi{a.burn_in}.npz")
                    ref_rho = compute_ref_rho(tr, dev, scale, a.pf_rho_lag,
                                              cache=os.path.join(HERE, "data", _rk2))
                    print(f"      [time] w_time={a.pf_w_time:g}  lag={a.pf_rho_lag}"
                          f"  truth rho(d) = "
                          + " ".join(f"{float(v):+.3f}" for v in ref_rho), flush=True)
                ref_flat = None
                if a.pf_w_flat > 0:
                    _rk3 = (f"refflat_{os.path.basename(a.from_state).replace('.npz', '')}"
                            f"_ntr{a.n_train}_sv{a.n_save}_fs{a.frame_stride}"
                            f"_gap{a.win_gap}_bi{a.burn_in}.npz")
                    ref_flat = compute_ref_flat(tr, dev, scale,
                                                cache=os.path.join(HERE, "data", _rk3))
                    print(f"      [intermittency] w_flat={a.pf_w_flat:g}  truth flatness = "
                          f"{float(ref_flat):.3f} (Gaussian=3; M1-M5 cannot see this dimension)", flush=True)
                ref_step = None
                if a.pf_w_step > 0:
                    _rk4 = (f"refstep_{os.path.basename(a.from_state).replace('.npz', '')}"
                            f"_ntr{a.n_train}_sv{a.n_save}_fs{a.frame_stride}"
                            f"_gap{a.win_gap}_bi{a.burn_in}.npz")
                    ref_step = compute_ref_step(tr, dev, scale,
                                                cache=os.path.join(HERE, "data", _rk4))
                    print(f"      [step] w_step={a.pf_w_step:g}  truth adjacent-frame change = "
                          f"{float(ref_step) * 100:.3f}%"
                          f" (the unnormalized first-order temporal statistic; pairing with w_time is what plugs both degenerate exits)",
                          flush=True)
                print(f"      [statistical PF] truth reference statistics computed from the **training data**"
                      f" ({nB} windows of frame averages); loss band k in [{slo},{shi}]"
                      f" (must match eval_free)  w_flux={a.pf_w_flux:g}"
                      f"  w_mse={a.pf_w_mse:g}", flush=True)
                e_phys = float(ref_spec[0, 1:].sum()) * scale ** 2
                print(f"      reference-spectrum self-check: reconstructed total energy E={e_phys:.4f}"
                      f" (R1 calibration value 1.1644)"
                      f"{'  WARNING: out of range, the denominator is probably wrong' if not (0.5 < e_phys < 3.0) else ''}",
                      flush=True)
            print(f"      [pushforward] objective={a.pf_objective}  k={K}  batch={pfb}"
                  f"  lr={a.lr * a.pf_lr_scale:.2e}"
                  f"{' (gradient checkpointing)' if a.pf_ckpt else ''}"
                  f"{' (bf16)' if a.pf_amp else ''}  {nb} batches per epoch", flush=True)
            for ep in range(1, a.pf_epochs + 1):
                order = rng.permutation(nB)
                acc = 0.0
                for bi in range(nb):
                    wsel = order[bi * pfb:(bi + 1) * pfb]
                    t0i = int(rng.integers(0, nT - 1 - K))
                    tf = int(rng.integers(0, 8)) if a.augment else 0
                    wi = np.full(wsel.shape, t0i)
                    x0 = gather_batch(tr, wsel, wi, tf, dev, scale)
                    # the same transform applies to x0 and all target frames, otherwise the
                    # temporal labels are misaligned
                    tg = torch.stack(
                        [gather_batch(tr, wsel, wi + 1 + k, tf, dev, scale)
                         for k in range(K)], dim=1)          # [b,K,1,N,N]
                    opt2.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=(a.pf_amp and dev == "cuda")):
                        if stats_mode:
                            loss = stat_rollout_loss(
                                model, x0, ref_spec, ref_flux, K, slo, shi,
                                w_flux=a.pf_w_flux, w_mse=a.pf_w_mse,
                                targets=tg if a.pf_w_mse > 0 else None,
                                ref_rho=ref_rho, w_time=a.pf_w_time,
                                rho_lag=a.pf_rho_lag,
                                ref_flat=ref_flat, w_flat=a.pf_w_flat,
                                ref_step=ref_step, w_step=a.pf_w_step)
                        else:
                            loss = rollout_loss(model, x0, tg)
                    loss.backward()
                    opt2.step()
                    acc += float(loss) * len(wsel)
                if ep % max(1, a.pf_epochs // 4) == 0 or ep == 1:
                    print(f"      [pushforward k={K}] epoch {ep:>3}/{a.pf_epochs}"
                          f"  loss={acc / nB:.3e}  {time.time() - tpf:.0f}s", flush=True)
            pf_peak = (torch.cuda.max_memory_allocated() / 1e6) if dev == "cuda" else 0.0
            print(f"      pushforward done {time.time() - tpf:.0f}s (k={K})"
                  f"  PF peak VRAM {pf_peak:.0f} MB"
                  f"{'  WARNING: beyond the machine budget, spilled to shared memory' if pf_peak > 5300 else ''}",
                  flush=True)
            if a.pf_ckpt:
                model.ckpt = False
            model.eval()

    train_s = time.time() - t0
    peak = (torch.cuda.max_memory_allocated() / 1e6) if dev == "cuda" else 0.0
    print(f"[2/4] training done       {train_s:.0f}s   params {n_par:,}   peak VRAM {peak:.0f} MB")

    # ---- rollout and evaluation
    n_roll = min(a.roll_steps, te.shape[1] - 1) if a.roll_steps > 0 else te.shape[1] - 1
    if a.eval_mode == "onestep":
        # one-step mode predicts frames 1..n_roll -> the sequence length is n_roll, and the
        # time axis must follow (rollout mode includes the initial frame, hence n_roll+1)
        times = np.arange(1, n_roll + 1) * d_interval
    else:
        times = np.arange(n_roll + 1) * d_interval
    torch.save({"model": model.state_dict(), "config": vars(a), "scale": scale},
               os.path.join(out_dir, "model.pt"))
    print(f"      model saved -> model.pt   rollout {n_roll} steps (t={times[-1]:.2f})")
    ALL_MODES = ["none", "global_e", "global_z", "global_ez", "band_e"]
    if a.conserve.strip().lower() == "all":
        modes_to_run = list(ALL_MODES)
    else:
        modes_to_run = [m.strip() for m in a.conserve.split(",") if m.strip()]
        bad = [m for m in modes_to_run if m not in ALL_MODES]
        if bad:
            raise SystemExit(f"unknown --conserve values {bad}; options {ALL_MODES}")
    print(f"      {len(modes_to_run)} constraint modes: {', '.join(modes_to_run)}")
    results = {}
    # test-window indices: all by default; with --test-subset only the subset (robustness check)
    if a.test_subset:
        with open(a.test_subset, encoding="utf-8") as fh:
            idx_test = np.asarray(json.load(fh)["indices"], dtype=int)
        idx_test = idx_test[(idx_test >= 0) & (idx_test < a.n_test)]
        print(f"      test set limited to the energy-matched subset: {idx_test.size} / {a.n_test} windows"
              f" (to check whether the ranking is driven by slow-fluctuation phase imbalance)")
    else:
        idx_test = np.arange(a.n_test)
    if a.eval_mode == "onestep":
        print("      evaluation mode: **one-step** (each step starts from the truth) -- removes the autoregressive compounding-error confound")
    for mode in modes_to_run:
        preds = []
        if a.eval_mode == "onestep":
            # feed all adjacent frame pairs of each test window through the network at once.
            # Then M4/M5 measure "instantaneous fidelity given the true state", not "can it
            # roll 50 steps" -- the latter mixes in compounding error.
            for i in idx_test:
                x0 = torch.from_numpy(te[i, :n_roll] / scale).to(dev).unsqueeze(1)
                # no_grad must wrap the **call site**: with mode="none" apply_constraint
                # returns its input unchanged, and if model(x0) built a graph the tensor
                # would carry grad_fn all the way into numpy()
                with torch.no_grad():
                    y = apply_constraint(model(x0), x0, mode)
                preds.append((y[:, 0] * scale).cpu().numpy())      # [n_roll, N, N]
            gt = te[idx_test, 1:n_roll + 1].astype(np.float64)
        else:
            for i in idx_test:
                f0 = torch.from_numpy(te[i:i + 1, :1] / scale).to(dev)   # [1,1,N,N]
                seq = rollout(model, f0, n_roll, conserve=mode)   # [1, T, 1, N, N]
                preds.append((seq[0, :, 0] * scale).cpu().numpy())  # -> [T, N, N]
            gt = te[idx_test, :n_roll + 1].astype(np.float64)
        pred = np.stack(preds)                          # [n_eval, T, N, N]
        # compute metrics per trajectory and take the median (a multi-trajectory
        # distribution, not a single curve). Use pred.shape[0] rather than a.n_test --
        # with --test-subset the two differ.
        per = [M.evaluate_all(pred[i].astype(np.float64), gt[i], times, k_band)
               for i in range(pred.shape[0])]
        med = {
            "M1_rel_l2_final": float(np.median([p["M1_short_horizon"]["rel_l2_final"] for p in per])),
            "M2_rel_change_E": float(np.median([p["M2_invariant_drift"]["pred"]["rel_change_E"] for p in per])),
            "M2_rel_change_Z": float(np.median([p["M2_invariant_drift"]["pred"]["rel_change_Z"] for p in per])),
            "M4_band_mean": float(np.median([p["M4_spectrum_deviation"]["band_mean"] for p in per])),
            "M5_rel_dev": float(np.median([p["M5_flux_deviation"]["rel_dev"] for p in per])),
            "M3_peak_k": float(np.median([p["M3_drift_spectrum"]["peak_k"] for p in per])),
        }
        gt_med = {
            "M2_rel_change_E": float(np.median([p["M2_invariant_drift"]["truth"]["rel_change_E"] for p in per])),
            "M2_rel_change_Z": float(np.median([p["M2_invariant_drift"]["truth"]["rel_change_Z"] for p in per])),
        }
        results[mode] = {"per_traj": per, "median": med, "truth": gt_med}
        print(f"[3/4] rollout+eval {mode:>8s}  M1={med['M1_rel_l2_final']:.4f}  "
              f"M4={med['M4_band_mean']:.4f}  M5={med['M5_rel_dev']:.4f}  "
              f"dE={med['M2_rel_change_E']:+.4f} (truth {gt_med['M2_rel_change_E']:+.4f})")

    # ---- persist
    slim = {m: {"median": r["median"], "truth": r["truth"]} for m, r in results.items()}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"config": vars(a), "n_params": n_par,
                   "peak_vram_MB": peak, "scale": scale,
                   "d_interval": d_interval, "train_s": train_s,
                   "data_s": {"train": t_tr, "test": t_te},
                   "results": slim}, fh, indent=2, ensure_ascii=False)

    # ---- main comparison table: all constraint modes side by side. H1/H3 want this
    #      ranking, not a single number.
    print("-" * 84)
    print(f"{'metric':<22}" + "".join(f"{m:>13}" for m in modes_to_run))
    rows = [("M1 final rel error", None, "M1_rel_l2_final"),
            ("M2 E rel change", "M2_rel_change_E", "M2_rel_change_E"),
            ("M2 Z rel change", "M2_rel_change_Z", "M2_rel_change_Z"),
            ("M4 spectrum dev", None, "M4_band_mean"),
            ("M5 flux dev", None, "M5_rel_dev")]
    for label, truth_key, key in rows:
        line = f"{label:<22}"
        if truth_key:
            tv = results[modes_to_run[0]]["truth"].get(truth_key)
            line += f"{tv:>13.4g}" if isinstance(tv, float) else f"{'--':>13}"
        else:
            line += f"{'--':>13}"
        line += "".join(f"{results[m]['median'][key]:>13.4g}" for m in modes_to_run)
        print(line)
    print("-" * 84)

    # ---- ranking-agreement test: the direct H1 / H3 criterion
    # Core question: moving the constraint elsewhere, does the **ranking** of spectrum
    # deviations agree with the **ranking** of flux deviations?
    # If perfectly consistent (tau -> +1), then "E(k) good => Pi(k) good" and the
    # decoupling hypothesis fails -- report the negative result honestly;
    # if inconsistent or opposite-signed, it supports "state right does not equal process right".
    if len(modes_to_run) >= 3:
        m4 = {m: results[m]["median"]["M4_band_mean"] for m in modes_to_run}
        m5 = {m: results[m]["median"]["M5_rel_dev"] for m in modes_to_run}
        r4 = sorted(modes_to_run, key=lambda m: m4[m])
        r5 = sorted(modes_to_run, key=lambda m: m5[m])
        print(f"  E(k) deviation ranking (small->large): {' < '.join(r4)}")
        print(f"  Pi(k) deviation ranking (small->large): {' < '.join(r5)}")
        conc = disc = 0
        for i in range(len(modes_to_run)):
            for j in range(i + 1, len(modes_to_run)):
                a, b = modes_to_run[i], modes_to_run[j]
                s4, s5 = (m4[a] - m4[b]), (m5[a] - m5[b])
                if s4 * s5 > 0:
                    conc += 1
                elif s4 * s5 < 0:
                    disc += 1
        n_pair = conc + disc
        tau = (conc - disc) / n_pair if n_pair else float("nan")
        print(f"  Kendall tau (ranking agreement of the two deviations) = {tau:+.3f}"
              f"   concordant {conc} / discordant {disc} ({n_pair} pairs)")
        if tau > 0.5:
            print("  -> rankings agree strongly: **this run does NOT support the decoupling hypothesis**; report the negative result honestly.")
        elif tau < 0:
            print("  -> rankings disagree significantly: **supports the decoupling hypothesis** (E(k) good != Pi(k) good).")
        else:
            print("  -> ranking correlation is weak: conclusion pending; more models or longer rollouts needed.")
    print("-" * 84)
    # error growth over time: locating the divergence onset is far more useful than a single
    # terminal number. The sequence length varies with the evaluation mode (rollout includes
    # the initial frame: n_roll+1; one-step: n_roll), so the upper bound must come from the
    # actual sequence, never hardcoded.
    L_ser = len(results[modes_to_run[0]]["per_traj"][0]["M1_short_horizon"]["rel_l2_series"])
    hs = sorted({h for h in (2, 5, 10, 20, 50, L_ser - 1) if 1 <= h <= L_ser - 1})
    print("M1 relative error vs rollout steps (median):")
    for tag_mode in [m for m in modes_to_run]:
        series = np.array([r["M1_short_horizon"]["rel_l2_series"]
                           for r in results[tag_mode]["per_traj"]])
        vals = "  ".join(f"{h}step:{np.median(series[:, h]):.3f}" for h in hs)
        print(f"  {tag_mode:<10s} {vals}")
    print(f"  (reference: an all-zero prediction has M1 = 1.000; above 1 means worse than predicting the zero field)")
    print(f"[4/4] artifacts -> {os.path.relpath(out_dir, HERE)}")
    print(f"      total wall time {time.time() - t0 + train_s + t_tr + t_te:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
