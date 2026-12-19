"""Zero-cost probe: one model step equals how many truth frames?

Hypothesis (to be tested)
-------------------------
The statistical-objective pushforward learns "fast churning with the total energy
roughly constant" — the optimizer picks the cheapest way to get there: **taking a
large step across time**. If so, the model's time scale should be **uniformly
compressed**: one model step ~ k truth frames (k > 1).

How to test it at zero cost
---------------------------
No training, no solver runs. **Read the truth data only** and compute two curves:

  (1) step-size curve  S(d) = mean|f_{t+d} - f_t| / mean|f_t|   (d = 1..8 frames)
  (2) temporal autocorrelation rho(d)                           (d = 1..16 frames, per window)

Then "back-search" the model's two readings (step / truth-step, and rho(8)) onto
the truth's d-axis:

  . model step is 4.4x the truth (d=1) -> at what d does the truth reach the same step?
  . model rho(8) = -0.23               -> at what d does the truth fall to -0.23?

**If both estimates give the same k, the "model runs k times too fast" explanation
is supported by two independent lines of evidence.** If the two k values differ
widely, it is not simple fast-forwarding and another mechanism must be sought.

Usage
-----
  python probe_timescale.py --arms _pfs_wf0.3 _pfs_T2 _axb_spec_0
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DATA = os.path.join(HERE, "data",
                    "win_state_R1_N256_ntr40_nte40_sv51_fs20_gap12650_bi10000.npz")


def load_scale(arm: str) -> float:
    ck = torch.load(os.path.join(HERE, "experiments", arm, "model.pt"),
                    map_location="cpu", weights_only=False)
    return float(ck["scale"])


def step_curve(te: np.ndarray, scale: float, max_lag: int) -> dict:
    """Truth step-size curve: S(d) = mean|f_{t+d}-f_t| / mean|f_t|, averaged over (window, t)."""
    out = {}
    n_win = te.shape[0]
    for d in range(1, max_lag + 1):
        num, den = 0.0, 0.0
        for i in range(n_win):
            x = torch.from_numpy(te[i] / scale)          # [T, N, N]
            T = x.shape[0]
            if T - d <= 0:
                continue
            f0 = x[:T - d]
            f1 = x[d:]
            num += float((f1 - f0).abs().mean()) * (T - d)
            den += float(f0.abs().mean()) * (T - d)
        out[d] = num / max(den, 1e-30)
    return out


def rho_curve(te: np.ndarray, scale: float, max_lag: int) -> dict:
    """Truth rho(d). **Grouped by window**; never concatenated across windows."""
    out = {}
    n_win = te.shape[0]
    xs_all = []
    for i in range(n_win):
        x = torch.from_numpy(te[i] / scale)
        xs_all.append([a.flatten() - a.flatten().mean() for a in x])
    for d in range(0, max_lag + 1):
        num, den = 0.0, 0.0
        for xs in xs_all:
            for t in range(len(xs) - d):
                a, b = xs[t], xs[t + d]
                num += float((a * b).sum())
                den += float(a.norm() * b.norm()) + 1e-30
        out[d] = num / max(den, 1e-30)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True,
                    help="the first arm supplies the scale; the rest only label model readings")
    ap.add_argument("--json", type=str, default="logs/grid_frontier.json",
                    help="source of the model readings (step / rho8)")
    ap.add_argument("--max-lag", dest="max_lag", type=int, default=16)
    a = ap.parse_args()

    scale = load_scale(a.arms[0])
    te = np.load(DATA)["te"]
    print(f"truth windows {te.shape} (one frame = 20 solver steps) . scale = {scale:.6g}")
    print()

    S = step_curve(te, scale, 8)
    R = rho_curve(te, scale, a.max_lag)

    print("=== the truth's own two curves (d in frames; 1 frame = 20 solver steps) ===")
    print(f"{'d(frame)':>8}{'~solver steps':>14}{'S(d) step':>12}{'rho(d)':>10}")
    print("-" * 44)
    for d in range(1, a.max_lag + 1):
        s = f"{S[d]:.5f}" if d <= 8 else "--"
        print(f"{d:>8}{d * 20:>14}{s:>12}{R[d]:>10.3f}")
    print()

    # Back-search: where on the truth's d-axis do the model readings land?
    rows = json.load(open(a.json, encoding="utf-8"))
    by = {r["arm"]: r for r in rows}
    tr_step = next(r["step"] for r in rows if r["arm"] == "[truth_adjacent_frames]")
    ref = next(r for r in rows if r["arm"] == "[truth_adjacent_frames]")

    print("=== back-search: one model step equals how many truth frames? ===")
    print(f"{'arm':<22}{'step/truth':>11}{'rho(8)':>9}{'k_step':>8}{'k_rho':>8}{'agree?':>9}")
    print("-" * 74)
    for arm in a.arms:
        r = by.get(arm)
        if r is None or r.get("step") is None:
            print(f"{arm:<22}{'(no reading)':>11}")
            continue
        ratio = r["step"] / tr_step
        rho8 = r["rho8"]
        # k_step: the d on the truth's step curve closest to ratio x S(1)
        target = S[1] * ratio
        k_s = min(S, key=lambda d: abs(S[d] - target))
        # k_rho: the d on the truth's rho curve closest to the model's rho(8)
        k_r = min(R, key=lambda d: abs(R[d] - rho8))
        agree = "OK" if abs(k_s - k_r) <= 2 else "FAR APART"
        print(f"{arm:<22}{ratio:>11.2f}{rho8:>9.3f}{k_s:>8}{k_r:>8}{agree:>9}")
    print("-" * 74)
    print("k = the equivalent number of truth frames for one model step. Similar k values support 'the model runs k times too fast'.")
    print("If the two k values differ widely, or k is close to 1, then 'large step across time' is not the root cause -- stop spending budget on the frame stride.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
