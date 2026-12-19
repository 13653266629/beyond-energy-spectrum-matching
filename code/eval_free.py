# -*- coding: utf-8 -*-
"""Free-rollout statistical evaluation — the piece that complements "one-step
evaluation says nothing about long-horizon behavior".

**Why the question must be asked this way.**
One-step evaluation measures "instantaneous fidelity when the truth state is
given"; truth-anchored rollout measures "how far the model can follow the
truth" — but for a chaotic system the trajectory necessarily decorrelates
(the relative error naturally approaches 1-1.4), so that protocol mixes in
compounding error without reflecting the physics.

The question that actually corresponds to "has the cascade been preserved" is:

    **Let the model run on its own (no truth injected) and check whether its
    own long-run statistics (time-averaged E(k) and Pi_Z(k)) land on the
    statistics of the reference.**

Trajectory decorrelation does not matter — the cascade lives in the SHAPE of
the statistical profile, not in any single trajectory.

The criteria follow the M4/M5 formulas, but against the **reference statistics**:
by default the cached 4080 truth frames are used directly (same trajectory,
same time span — tighter than the calibration); `--ref-calib` may instead
point to a calibration JSON containing the curve arrays.

    M4_free = mean_k |ln E_model(k) - ln E_ref(k)|      (within the inertial band)
    M5_free = mean_k |Pi_model(k) - Pi_ref(k)| / RMS(Pi_ref)

Usage:
  python eval_free.py --model experiments/_axb_spec_0/model.pt --free-steps 1000
  python eval_free.py --model ... --free-steps 200 --eval-windows 2      # quick check
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from models import FNO2d                              # noqa: E402
from train import radial_flux_t, radial_spectrum_t    # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref-calib", dest="ref_calib", default="",
                    help="reference-state calibration JSON (with Ek / Pi_Z arrays). "
                         "Leave empty to compute directly from the cached truth frames")
    ap.add_argument("--free-steps", dest="free_steps", type=int, default=1000)
    ap.add_argument("--burn-frac", dest="burn_frac", type=float, default=0.5,
                    help="fraction of the rollout treated as transient and excluded from statistics")
    ap.add_argument("--eval-windows", dest="eval_windows", type=int, default=0)
    ap.add_argument("--kf", type=int, default=4, help="forcing wavenumber (sets the inertial window)")
    ap.add_argument("--knu", type=int, default=21, help="dissipation wavenumber k_nu (sets the window upper bound)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--stable-max", dest="stable_max", type=float, default=100.0,
                    help="stability guard for the free rollout: a window is declared "
                         "divergent when max |omega| exceeds this value. The truth runs "
                         "at about 26, so 100 is far beyond the physical range. **This "
                         "threshold must be reported**, because it directly determines "
                         "the 'how many windows survived' number")
    a = ap.parse_args()

    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    cfg, scale = ck["config"], ck["scale"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if not cfg.get("from_state"):
        print("only datasets generated with --from-state are supported")
        return 1
    key = (f"win_{os.path.basename(cfg['from_state']).replace('.npz', '')}"
           f"_ntr{cfg['n_train']}_nte{cfg['n_test']}_sv{cfg['n_save']}"
           f"_fs{cfg['frame_stride']}_gap{cfg['win_gap']}_bi{cfg['burn_in']}.npz")
    path = os.path.join(HERE, "data", key)
    if not os.path.exists(path):
        print(f"cache not found: {path}")
        return 1
    d = np.load(path)
    tr, te = d["tr"], d["te"]
    kmax = int(cfg["N"]) // 2
    lo, hi = max(2 * a.kf, 2), max(2 * a.kf + 1, min(int(0.8 * a.knu), kmax))

    # ---- reference statistics: prefer the calibration-JSON curves; otherwise
    # ---- compute directly from the cached truth frames
    if a.ref_calib:
        ref = json.load(open(a.ref_calib, encoding="utf-8"))
        ek_ref = np.asarray(ref["Ek"], dtype=np.float64)[:kmax + 1]
        pz_ref = np.asarray(ref["Pi_Z"], dtype=np.float64)[:kmax + 1]
        src = os.path.basename(a.ref_calib)
    else:
        ek_acc = np.zeros(kmax + 1)
        pz_acc = np.zeros(kmax + 1)
        n_win = 0                      # divide by the number of WINDOWS, not frames
        with torch.no_grad():
            for seq in (tr, te):
                for i in range(seq.shape[0]):
                    x = torch.from_numpy(seq[i] / scale).to(dev).unsqueeze(1)
                    # radial_spectrum_t already averages over frames -> each window contributes 1 sample
                    ek_acc += radial_spectrum_t(x).mean(0).cpu().numpy()[:kmax + 1]
                    pz_acc += radial_flux_t(x).mean(0).cpu().numpy()[:kmax + 1]
                    n_win += 1
        ek_ref, pz_ref = ek_acc / n_win, pz_acc / n_win
        src = f"cached truth frames ({n_win} windows)"
        # Self-check: the total energy of the reference spectrum must be consistent.
        # This once divided by frame count instead of window count, which pushed the
        # reference spectrum down by 51x and inflated M4_free to 5.27.
        # A unit-of-measure error like this does not raise; it just returns an absurd
        # number that looks plausible.
        e_ref_norm = float(np.sum(ek_ref[1:kmax]))
        e_phys = e_ref_norm * scale ** 2
        if not (0.5 < e_phys < 3.0):
            print(f"WARNING: reference-spectrum self-check failed: reconstructed total "
                  f"energy E={e_phys:.4f} (expected 0.5-3.0; R1 measures 1.16). "
                  f"The denominator is probably wrong.")
            return 1
        print(f"      reference-spectrum self-check passed: E={e_phys:.4f} (R1 calibration value 1.1644)")

    idx = np.arange(te.shape[0] if a.eval_windows <= 0
                    else min(a.eval_windows, te.shape[0]))
    model = FNO2d(modes=cfg["modes"], width=cfg["width"], n_layers=4).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    n_burn = int(a.free_steps * a.burn_frac)
    ek_acc = np.zeros(kmax + 1)
    pz_acc = np.zeros(kmax + 1)
    n_ok, n_blow = 0, 0
    t0 = time.time()
    for i in idx:
        f = torch.from_numpy(te[i:i + 1, :1] / scale).to(dev)
        se = np.zeros(kmax + 1)
        sp = np.zeros(kmax + 1)
        m = 0
        blew = False
        with torch.no_grad():
            for t in range(a.free_steps):
                f = model(f)
                # Free rollouts blow up most easily right here: guard explicitly and
                # never let a divergence poison the average. The threshold is set on
                # the physical scale (truth max |omega| ~ 26), not an arbitrary large
                # number — otherwise a "slowly growing but already out of bounds"
                # model would pass as a normal sample into the statistics.
                if not bool(torch.isfinite(f).all()) or float(f.abs().max()) > a.stable_max:
                    blew = True
                    break
                if t >= n_burn:
                    se += radial_spectrum_t(f)[0].cpu().numpy()[:kmax + 1]
                    sp += radial_flux_t(f)[0].cpu().numpy()[:kmax + 1]
                    m += 1
        if blew or m == 0:
            n_blow += 1
            continue
        ek_acc += se / m
        pz_acc += sp / m
        n_ok += 1

    if n_ok == 0:
        print(f"{os.path.basename(os.path.dirname(a.model)):<20} "
              f"{a.tag:<10} **all windows diverged or were stopped by the guard** "
              f"-- no free rollout possible")
        return 1

    ek, pz = ek_acc / n_ok, pz_acc / n_ok
    band = slice(lo, hi + 1)
    valid = (ek_ref[band] > 1e-8 * ek_ref.max()) & (ek[band] > 0)
    m4 = float(np.mean(np.abs(np.log(ek[band][valid]) - np.log(ek_ref[band][valid])))) \
        if valid.any() else float("nan")
    denom = float(np.sqrt(np.mean(pz_ref[band] ** 2)))
    m5 = float(np.mean(np.abs(pz[band] - pz_ref[band])) / max(denom, 1e-30))

    name = os.path.basename(os.path.dirname(a.model))
    print(f"{name:<20} {a.tag:<10} {a.free_steps}steps x {n_ok}/{len(idx)} windows"
          f" ({n_blow} diverged) k in [{lo},{hi}]  ref={src}  "
          f"**M4_free={m4:.4f}  M5_free={m5:.4f}**  {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
