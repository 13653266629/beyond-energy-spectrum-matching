# -*- coding: utf-8 -*-
"""Trajectory-level shell-wise enstrophy-budget consistency diagnostic.

For each shell k in [lo, hi] the exact DNS enstrophy budget is

    dZ_k/dt = Pi_Z(k-1) - Pi_Z(k) - 2*nu*k^2*Z_k        (no forcing in band)

with Z_k = k^2 E_omega(k) and Pi_Z the cumulative enstrophy flux.  For a
surrogate that does not integrate the Navier--Stokes equation this balance is
not an identity; the residual

    R_k = dZ_k/dt - [Pi_Z(k-1) - Pi_Z(k)] + 2*nu*k^2*Z_k

is a trajectory-level consistency diagnostic, reported as RMS(R)/RMS(T) over
the evaluation band, separately from the time-averaged M5 flux error.

The script evaluates one or more checkpoints on the same test windows, side by
side with truth and the frozen control.  All fields are converted to physical
units (normalised rollout * checkpoint scale) before taking FFTs.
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
from models import FNO2d, CNN2d                    # noqa: E402
import metrics as M                               # noqa: E402

CACHE_FMT = "win_state_{STATE}_N256_ntr40_nte40_sv51_fs20_gap12650_bi10000.npz"


def zk_pi(w):
    ks, E = M._spectrum(w)
    Z = (ks.astype(np.float64) ** 2) * E
    _, _, PiZ = M._flux(w)
    return Z, PiZ


class Acc:
    def __init__(self, nk):
        self.dZdt = np.zeros(nk)
        self.T = np.zeros(nk)
        self.visc = np.zeros(nk)
        self.res = np.zeros(nk)
        self.n = 0
        self.xs = []
        self.ys = []

    def add_transition(self, Z0, P0, Z1, P1, lo, hi, nu, dt):
        kk = np.arange(lo, hi + 1, dtype=np.float64)
        dZ = (Z1 - Z0) / dt
        Pm = 0.5 * (P1 + P0)
        T = Pm[lo - 1:hi] - Pm[lo:hi + 1]
        visc = 2.0 * nu * (kk ** 2) * 0.5 * (Z1[lo:hi + 1] + Z0[lo:hi + 1])
        dz = dZ[lo:hi + 1]
        r = dz - T + visc
        self.dZdt += dz ** 2
        self.T += T ** 2
        self.visc += visc ** 2
        self.res += r ** 2
        self.n += 1
        self.xs.append(dz.ravel())
        self.ys.append(T.ravel())

    def add_static(self, Z0, P0, lo, hi, nu):
        kk = np.arange(lo, hi + 1, dtype=np.float64)
        T = P0[lo - 1:hi] - P0[lo:hi + 1]
        visc = 2.0 * nu * (kk ** 2) * Z0[lo:hi + 1]
        r = -T + visc
        self.T += T ** 2
        self.visc += visc ** 2
        self.res += r ** 2
        self.n += 1

    def summary(self):
        n = max(self.n, 1)
        tr = float(np.sqrt(self.T.sum() / n))
        rs = float(np.sqrt(self.res.sum() / n))
        out = {
            "rms_dZdt": float(np.sqrt(self.dZdt.sum() / n)),
            "rms_T": tr,
            "rms_visc": float(np.sqrt(self.visc.sum() / n)),
            "rms_res": rs,
            "res_over_T": rs / tr if tr > 0 else float("nan"),
            "n_transitions": int(self.n),
        }
        if self.xs:
            x = np.concatenate(self.xs)
            y = np.concatenate(self.ys)
            if x.size > 1 and x.std() > 0 and y.std() > 0:
                out["corr_dZdt_T"] = float(np.corrcoef(x, y)[0, 1])
        return out


def build_model(ck):
    cfg = ck["config"]
    arch = cfg.get("arch", "fno")
    if arch == "cnn":
        model = CNN2d(width=cfg.get("width", 32))
    else:
        model = FNO2d(modes=cfg["modes"], width=cfg["width"], n_layers=4)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def rollout_budget(model, ck, te, idx, steps, lo, hi, nu, dt, stable_max, batch, dev):
    scale = float(ck["scale"])
    nk = hi - lo + 1
    acc = Acc(nk)
    t0 = time.time()
    for s0 in range(0, len(idx), batch):
        chunk = list(idx[s0:s0 + batch])
        B = len(chunk)
        f = torch.from_numpy(np.stack([te[i, :1] for i in chunk], axis=0) / scale).to(dev)
        z0 = [zk_pi(te[i, 0]) for i in chunk]
        prev_Z = [z[0] for z in z0]
        prev_P = [z[1] for z in z0]
        alive = np.ones(B, dtype=bool)
        with torch.no_grad():
            for t in range(steps):
                if not alive.any():
                    break
                f2 = model(f)
                finite = torch.isfinite(f2).flatten(1).all(1)
                amax = f2.abs().flatten(1).max(1).values
                ok = (finite & (amax <= stable_max)).cpu().numpy()
                alive &= ok
                if not alive.any():
                    break
                f = f2
                warr = f2[:, 0].cpu().numpy() * scale
                for r in range(B):
                    if not alive[r]:
                        continue
                    Z1, P1 = zk_pi(warr[r])
                    if t >= 0:
                        acc.add_transition(prev_Z[r], prev_P[r], Z1, P1, lo, hi, nu, dt)
                    prev_Z[r], prev_P[r] = Z1, P1
    return acc, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True,
                    help="name=path/to/model.pt (repeatable)")
    ap.add_argument("--state", default="R1")
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("--test-subset", default="")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lo", type=int, default=8)
    ap.add_argument("--hi", type=int, default=16)
    ap.add_argument("--nu", type=float, default=1e-3)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--stable-max", dest="stable_max", type=float, default=100.0)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(max(1, a.threads))

    cache = os.path.join(HERE, "data", CACHE_FMT.format(STATE=a.state))
    te = np.load(cache)["te"]
    if a.test_subset:
        with open(a.test_subset, encoding="utf-8") as fh:
            sub = np.asarray(json.load(fh)["indices"], dtype=int)
        idx = sub[:a.windows]
    else:
        idx = np.arange(min(a.windows, te.shape[0]))

    lo, hi = a.lo, a.hi
    nk = hi - lo + 1

    # truth and frozen controls on the same windows
    acc_truth = Acc(nk)
    acc_frozen = Acc(nk)
    for i in idx:
        seq = te[i]
        Zf, Pf = [], []
        for t in range(seq.shape[0]):
            Z, P = zk_pi(seq[t])
            Zf.append(Z)
            Pf.append(P)
        for t in range(1, seq.shape[0]):
            acc_truth.add_transition(Zf[t - 1], Pf[t - 1], Zf[t], Pf[t],
                                     lo, hi, a.nu, a.dt)
        acc_frozen.add_static(Zf[0], Pf[0], lo, hi, a.nu)

    out = {
        "state": a.state, "windows": len(idx), "indices": [int(i) for i in idx],
        "steps": a.steps, "lo": lo, "hi": hi, "nu": a.nu, "dt": a.dt,
        "truth": acc_truth.summary(), "frozen": acc_frozen.summary(),
        "models": {},
    }
    print("truth ", json.dumps(out["truth"]), flush=True)
    print("frozen", json.dumps(out["frozen"]), flush=True)

    for spec in a.arm:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(ck).to(a.device)
        acc, el = rollout_budget(model, ck, te, idx, a.steps, lo, hi,
                                 a.nu, a.dt, a.stable_max, a.batch, a.device)
        out["models"][name] = acc.summary()
        out["models"][name]["elapsed_s"] = round(el, 1)
        out["models"][name]["checkpoint"] = path
        print(name, json.dumps(out["models"][name]), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print("written", a.out)


if __name__ == "__main__":
    main()