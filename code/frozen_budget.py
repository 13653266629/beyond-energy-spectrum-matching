# -*- coding: utf-8 -*-
"""E3: trajectory enstrophy-budget closure for the truth vs a frozen field.

For every shell k in the evaluation band [8,16] the enstrophy budget reads

    dZ_k/dt = Pi(k-1) - Pi(k) - 2*nu*k^2*Z_k          (no forcing in the band)

with Z_k the enstrophy spectrum (k^2 E(k)) and Pi the cumulative enstrophy
flux of solver2d (metrics._flux).  Forcing acts only on k in [k_f-1, k_f+1]
= [3,5] (R1) and is therefore zero on the band.

The script compares two trajectories over the same 40 test windows:

  truth  : consecutive frames of the released window cache (dt_frame = 0.02)
  frozen : each window repeats its first frame (the control of Table 'inject')

For the frozen field dZ_k/dt is identically zero, while Pi(k) is the same
instantaneous Jacobian flux as the first truth frame.  The budget residual
therefore measures how much "flux" is computed but never transported.

Output: dir04/outputs/dir04-frozen-budget.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = r"E:/OneDrive/Desktop/workbuddy/research/dir04"
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

CACHE_FMT = "win_state_{STATE}_N256_ntr40_nte40_sv51_fs20_gap12650_bi10000.npz"


def zk_pi(w):
    """Enstrophy spectrum Z_k = k^2 E(k) and cumulative flux Pi_Z(k)."""
    ks, E = M._spectrum(w)
    Z = (ks.astype(np.float64) ** 2) * E
    _, _, PiZ = M._flux(w)
    return Z, PiZ


def main():
    ap = argparse.ArgumentParser(description="E3 frozen-field enstrophy budget closure")
    ap.add_argument("--state", default="R1")
    ap.add_argument("--windows", type=int, default=40)
    ap.add_argument("--lo", type=int, default=8)
    ap.add_argument("--hi", type=int, default=16)
    ap.add_argument("--nu", type=float, default=1e-3)
    ap.add_argument("--dt-frame", dest="dt_frame", type=float, default=0.02)
    ap.add_argument("--out", default=os.path.join(HERE, "outputs", "dir04-frozen-budget.json"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        a.windows = 1

    cache = os.path.join(HERE, "data", CACHE_FMT.format(STATE=a.state))
    te = np.load(cache)["te"][: a.windows]
    nwin, nfr = te.shape[0], te.shape[1]
    kk = np.arange(a.lo, a.hi + 1)
    nk = len(kk)

    acc = {name: {"dZdt": np.zeros(nk), "T": np.zeros(nk), "visc": np.zeros(nk),
                  "res": np.zeros(nk), "n": 0}
           for name in ("truth", "frozen")}
    # correlation between dZ/dt and T on the truth trajectory (all entries)
    xs, ys = [], []

    for i in range(nwin):
        Z = np.empty((nfr, 129))
        P = np.empty((nfr, 129))
        for t in range(nfr):
            Z[t], P[t] = zk_pi(te[i, t])
        # ---- truth: finite-difference budget between consecutive frames ----
        dZ = (Z[1:] - Z[:-1]) / a.dt_frame                       # [nfr-1, 129]
        Pmid = 0.5 * (P[1:] + P[:-1])
        T = Pmid[:, a.lo - 1:a.hi] - Pmid[:, a.lo:a.hi + 1]      # Pi(k-1) - Pi(k)
        visc = 2.0 * a.nu * (kk.astype(np.float64) ** 2)[None, :] * 0.5 * (Z[1:, a.lo:a.hi + 1] + Z[:-1, a.lo:a.hi + 1])
        dz = dZ[:, a.lo:a.hi + 1]
        res = dz - T + visc
        acc["truth"]["dZdt"] += (dz ** 2).sum(0)
        acc["truth"]["T"] += (T ** 2).sum(0)
        acc["truth"]["visc"] += (visc ** 2).sum(0)
        acc["truth"]["res"] += (res ** 2).sum(0)
        acc["truth"]["n"] += dz.shape[0]
        xs.append(dz.ravel()); ys.append(T.ravel())

        # ---- frozen: frame constant -> dZ/dt = 0, T and visc from frame 0 ----
        Tf = P[0, a.lo - 1:a.hi] - P[0, a.lo:a.hi + 1]
        vf = 2.0 * a.nu * (kk.astype(np.float64) ** 2) * Z[0, a.lo:a.hi + 1]
        rf = -Tf + vf
        acc["frozen"]["T"] += Tf ** 2
        acc["frozen"]["visc"] += vf ** 2
        acc["frozen"]["res"] += rf ** 2
        acc["frozen"]["n"] += 1
        if a.dry_run:
            print("window", i, "done; truth res/T = %.3f" %
                  (np.sqrt(acc["truth"]["res"].sum() / acc["truth"]["T"].sum())))

    def rms(v):
        return float(np.sqrt(v.sum() / max(acc["truth"]["n"], 1)))

    out = {"state": a.state, "windows": nwin, "lo": a.lo, "hi": a.hi,
           "nu": a.nu, "dt_frame": a.dt_frame, "n_frames_per_window": nfr,
           "truth": {}, "frozen": {}, "per_shell": {}}
    for name in ("truth", "frozen"):
        d = acc[name]
        n = max(d["n"], 1)
        tr = float(np.sqrt(d["T"].sum() / n))
        rs = float(np.sqrt(d["res"].sum() / n))
        out[name] = {
            "rms_dZdt": float(np.sqrt(d["dZdt"].sum() / n)),
            "rms_T": tr,
            "rms_visc": float(np.sqrt(d["visc"].sum() / n)),
            "rms_res": rs,
            "res_over_T": rs / tr if tr > 0 else float("nan"),
        }
    # per-shell closure
    for name in ("truth", "frozen"):
        d = acc[name]; n = max(d["n"], 1)
        out["per_shell"][name] = {
            "k": kk.tolist(),
            "rms_T": [float(np.sqrt(x / n)) for x in d["T"]],
            "rms_res": [float(np.sqrt(x / n)) for x in d["res"]],
            "res_over_T": [float(np.sqrt(r / t)) if t > 0 else float("nan")
                           for r, t in zip(d["res"], d["T"])],
        }
    x = np.concatenate(xs); y = np.concatenate(ys)
    out["truth"]["corr_dZdt_T"] = float(np.corrcoef(x, y)[0, 1])

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("truth", "frozen")}, indent=2))
    print("written", a.out)


if __name__ == "__main__":
    main()