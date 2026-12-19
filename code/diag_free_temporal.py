"""Temporal diagnostic: decorrelation speed of free rollouts vs the truth.

Why this must be done
---------------------
M1-M5 are all **instantaneous spatial quantities** (spectrum, flux, L2); **none
of them measures temporal correlation**. The statistical-objective pushforward
constrains only the marginal statistics of the visited states and says nothing
about how states connect over time. So there exists a degenerate solution
invisible to the metrics: **stepping too far at each step** — the landing points
are still statistically typical, but the temporal structure is already wrong.

`diag_free_activity.py` had already flagged the symptom: two statistical-objective
arms show step_rel = 0.22/0.30 while the baseline and trajectory pushforward show
only 0.034/0.025 (the truth's one frame stride = 0.055).
**Being over-active is not by itself wrong** — the difference must land on the
temporal correlation function to count. That is what this script measures.

What is measured
----------------
Temporal autocorrelation of the field (inner product over space, averaged over
time / windows):
    rho(d) = < f_t . f_{t+d} > / ( ||f_t|| . ||f_{t+d}|| )   (>0.5 = still correlated)
One model step = one frame stride (frame_stride = 20 solver steps), **the same
physical time as the truth's adjacent frames**, so the two are directly comparable.

Reading
-------
- If the model's rho(d) falls **much faster** than the truth's -> temporal
  structure is wrong ("space right, time wrong": must go into the limitations);
- If it is on the same order as the truth -> the over-activity is just a large
  step size, temporal statistics are still fine, and the issue is downgraded.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from models import FNO2d                                        # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _rho(windows: list[list[torch.Tensor]], max_lag: int) -> list[float]:
    """windows: **one frame list per window**; returns rho(d) for d = 0..max_lag.

    **Windows must be processed separately and must never be concatenated.**
    The first version concatenated everything into one long list, which mixed
    cross-window "fake pairs" into the statistics — the share grows with d
    (~12% at d=8 with 51 frames/window), systematically pulling rho down.
    What is worse, the bias is **asymmetric between truth and model**: the truth
    has 51 frames per window while the model has 150, so the truth is suppressed
    more -> the model's temporal fidelity would be **overestimated**.
    (The estimator uses a ratio of sums, not a mean of ratios, consistent with
    compute_ref_rho / rollout_rho in train.py.)
    """
    out = []
    for d in range(max_lag + 1):
        num, den = 0.0, 0.0
        for seq in windows:
            if len(seq) - d <= 0:
                continue
            xs = []
            for f in seq:
                a = f.flatten()
                xs.append(a - a.mean())
            for t in range(len(xs) - d):
                a, b = xs[t], xs[t + d]
                num += float((a * b).sum())
                den += float(a.norm() * b.norm()) + 1e-30
        out.append(num / max(den, 1e-30))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--free-steps", dest="free_steps", type=int, default=200)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--max-lag", dest="max_lag", type=int, default=8)
    ap.add_argument("--guard", type=float, default=100.0)
    a = ap.parse_args()

    ck0 = torch.load(os.path.join(HERE, "experiments", a.arms[0], "model.pt"),
                     map_location="cpu", weights_only=False)
    c0 = ck0["config"]
    key = (f"win_{os.path.basename(c0['from_state']).replace('.npz', '')}"
           f"_ntr{c0['n_train']}_nte{c0['n_test']}_sv{c0['n_save']}"
           f"_fs{c0['frame_stride']}_gap{c0['win_gap']}_bi{c0['burn_in']}.npz")
    te = np.load(os.path.join(HERE, "data", key))["te"]
    scale = float(ck0["scale"])

    print("=" * 92)
    print("Temporal diagnostic: decorrelation speed of free rollouts (one model step = one frame stride = 20 solver steps)")
    print("=" * 92)
    print(f"{'model':<26}{'mean|f|':>10}{'std(f)':>10}   rho(d) for d=0.." + str(a.max_lag))
    print("-" * 92)

    # ---- truth: computed directly on the cached frames (frame stride = 20 steps,
    # ---- the same physical time as one model step)
    tr_win = []
    for i in range(min(a.windows, te.shape[0])):
        x = torch.from_numpy(te[i] / scale).to(DEV).unsqueeze(1)   # [T,1,N,N]
        tr_win.append([x[t:t + 1] for t in range(min(a.free_steps, x.shape[0]))])
    allx = torch.cat([f for w in tr_win for f in w])
    r = _rho(tr_win, a.max_lag)
    print(f"{'[truth . adjacent frames]':<26}{float(allx.abs().mean()):>10.4f}{float(allx.std()):>10.4f}   "
          + "  ".join(f"{v:+.3f}" for v in r))

    # ---- models
    for arm in a.arms:
        ck = torch.load(os.path.join(HERE, "experiments", arm, "model.pt"),
                        map_location=DEV, weights_only=False)
        cfg = ck["config"]
        model = FNO2d(modes=cfg["modes"], width=cfg["width"], n_layers=4).to(DEV)
        model.load_state_dict(ck["model"])
        model.eval()
        sc = float(ck["scale"])
        m_win = []
        for i in range(min(a.windows, te.shape[0])):
            f = torch.from_numpy(te[i:i + 1, :1] / sc).to(DEV)
            blew = False
            seq = []
            with torch.no_grad():
                for t in range(a.free_steps):
                    f = model(f)
                    if not bool(torch.isfinite(f).all()) or float(f.abs().max()) > a.guard:
                        blew = True
                        break
                    seq.append(f)
            if blew or len(seq) < 4:
                continue
            # drop the first 1/4 to avoid the initial transient
            m_win.append(seq[len(seq) // 4:])
        if sum(len(w) for w in m_win) < a.max_lag + 2:
            print(f"{arm:<26}{'--':>10}{'--':>10}   all diverged / insufficient samples")
            continue
        allf = torch.cat([f for w in m_win for f in w])
        r = _rho(m_win, a.max_lag)
        print(f"{arm:<26}{float(allf.abs().mean()):>10.4f}{float(allf.std()):>10.4f}   "
              + "  ".join(f"{v:+.3f}" for v in r))

    print("-" * 92)
    print("Reading: the lag d at which rho(d) falls from 1 to 0.5 is the decorrelation time.")
    print("      If the model falls clearly faster than the truth -> 'space right, time wrong'; must go into limitations.")
    print(f"      Note: max_lag={a.max_lag} covers only {a.max_lag * 20} steps; the truth's slow fluctuations are on the order of 1e5 steps and are invisible to this script.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
