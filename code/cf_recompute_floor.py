"""在新（能量分层）测试集上重算 DNS 参考统计与真值自由推演地板（M4/M5/平坦度/rho/step）。

口径逐行复刻 eval_truth_control.py / analyze_grid.py：
  - 参考谱 ek_ref / pz_ref：对全部窗口（tr+te）逐窗帧平均后再对窗平均；
  - 真值自由推演：从每个测试窗首帧用 SpectralNS2D 演化 steps 步；
    burn=steps//2 之后逐帧累加谱，窗口平均后再对存活窗平均；
  - M4 = mean |log ek - log ek_ref| on k in [max(2kf,2), min(0.8*knu, N/2)]；
  - M5 = mean |pz - pz_ref| / sqrt(mean(pz_ref^2)) on same band。
同时输出若干平坦度口径（tr/te/all/te second-half）供论文选择与审计。
仅 CPU。默认 torch 线程 4，避免与训练抢核。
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
from solver2d import SpectralNS2D, SolverConfig  # noqa: E402
from train import radial_flux_t, radial_spectrum_t  # noqa: E402


def _flat(f: torch.Tensor) -> float:
    x = f.flatten()
    x = x - x.mean()
    m2 = (x ** 2).mean()
    m4 = (x ** 4).mean()
    return float(m4 / (m2 * m2).clamp_min(1e-30))


def _rho_windows(seqs, max_lag):
    out = []
    for d in range(max_lag + 1):
        num = den = 0.0
        for seq in seqs:
            if len(seq) - d <= 0:
                continue
            xs = [s.flatten() - s.flatten().mean() for s in seq]
            for t in range(len(xs) - d):
                a, b = xs[t], xs[t + d]
                num += float((a * b).sum())
                den += float(a.norm() * b.norm()) + 1e-30
        out.append(num / max(den, 1e-30))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kf", type=int, default=4)
    ap.add_argument("--knu", type=int, default=21)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--windows", type=int, default=0, help="0=全部测试窗")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t_start = time.time()

    with np.load(a.state, allow_pickle=True) as z:
        cfg = SolverConfig(**z["meta"].item()["config"])
    with np.load(a.cache) as d:
        tr = np.asarray(d["tr"])
        te = np.asarray(d["te"])
    N = cfg.N
    kmax = N // 2
    lo, hi = max(2 * a.kf, 2), max(2 * a.kf + 1, min(int(0.8 * a.knu), kmax))
    band = slice(lo, hi + 1)
    scale = float(np.std(tr))
    print(f"cache={os.path.basename(a.cache)} tr={tr.shape} te={te.shape} scale={scale:.6f} "
          f"band=[{lo},{hi}]", flush=True)

    # reference spectra over all windows
    ea = np.zeros(kmax + 1); pa = np.zeros(kmax + 1); n_ref = 0
    with torch.no_grad():
        for seq in (tr, te):
            for i in range(seq.shape[0]):
                x = torch.from_numpy(seq[i] / scale).unsqueeze(1)
                ea += radial_spectrum_t(x).mean(0).numpy()[:kmax + 1]
                pa += radial_flux_t(x).mean(0).numpy()[:kmax + 1]
                n_ref += 1
    ek_ref, pz_ref = ea / n_ref, pa / n_ref
    e_phys = float(np.sum(ek_ref[1:kmax])) * scale ** 2
    print(f"reference: {n_ref} windows, E={e_phys:.4f}, elapsed {time.time()-t_start:.0f}s", flush=True)

    # flatness/rho/step reference stats (truth frames)
    def _stats_for(seq, second_half_only=False):
        wins, steps, flats, flat_win = [], [], [], []
        for i in range(seq.shape[0]):
            x = torch.from_numpy(seq[i] / scale).unsqueeze(1)
            ws = [x[t:t + 1] for t in range(x.shape[0])]
            wins.append(ws)
            for t in range(len(ws) - 1):
                af, bf = ws[t], ws[t + 1]
                steps.append(float((bf - af).abs().mean()) / (float(af.abs().mean()) + 1e-30))
            sl = range(len(ws) // 2, len(ws)) if second_half_only else range(len(ws))
            fw = [_flat(ws[t]) for t in sl]
            flats.extend(fw); flat_win.append(float(np.mean(fw)))
        rho = _rho_windows(wins, 8)[8]
        return {"step": float(np.mean(steps)),
                "rho8": float(rho),
                "flat_frame_mean": float(np.mean(flats)),
                "flat_window_mean": float(np.mean(flat_win)),
                "flat_window_std": float(np.std(flat_win)),
                "flat_min": float(np.min(flat_win)), "flat_max": float(np.max(flat_win))}

    ref_stats = {
        "train_all_frames": _stats_for(tr, False),
        "test_all_frames": _stats_for(te, False),
        "test_second_half": _stats_for(te, True),
    }
    print("ref stats:", json.dumps(ref_stats, indent=2), flush=True)

    # truth solver free rollout on test windows
    n_win = te.shape[0] if a.windows <= 0 else min(a.windows, te.shape[0])
    n_burn = a.steps // 2
    ek_a = np.zeros(kmax + 1); pz_a = np.zeros(kmax + 1)
    per_win = []
    n_ok = 0
    t0 = time.time()
    for i in range(n_win):
        f0 = np.fft.fft2(te[i, 0].astype(np.float64))
        f0[0, 0] = 0.0
        sim = SpectralNS2D(cfg)
        sim.omega_hat = f0.astype(np.complex128)
        se = np.zeros(kmax + 1); sp = np.zeros(kmax + 1); m = 0
        for t in range(a.steps + 1):
            if t:
                sim.step()
            if t >= n_burn and t > 0:
                fld = np.fft.ifft2(sim.omega_hat).real.astype(np.float32)
                x = torch.from_numpy(fld / scale)[None, None]
                with torch.no_grad():
                    se += radial_spectrum_t(x)[0].numpy()[:kmax + 1]
                    sp += radial_flux_t(x)[0].numpy()[:kmax + 1]
                m += 1
        if m:
            ek_i, pz_i = se / m, sp / m
            valid = (ek_ref[band] > 1e-8 * ek_ref.max()) & (ek_i[band] > 0)
            m4_i = float(np.mean(np.abs(np.log(ek_i[band][valid]) - np.log(ek_ref[band][valid]))))
            denom = float(np.sqrt(np.mean(pz_ref[band] ** 2)))
            m5_i = float(np.mean(np.abs(pz_i[band] - pz_ref[band])) / max(denom, 1e-30))
            per_win.append({"window": i, "M4": m4_i, "M5": m5_i, "frames": m})
            ek_a += ek_i; pz_a += pz_i; n_ok += 1
        if (i + 1) % 5 == 0:
            print(f"  rollout {i+1}/{n_win} elapsed {time.time()-t0:.0f}s", flush=True)

    ek_t, pz_t = ek_a / n_ok, pz_a / n_ok
    valid = (ek_ref[band] > 1e-8 * ek_ref.max()) & (ek_t[band] > 0)
    m4 = float(np.mean(np.abs(np.log(ek_t[band][valid]) - np.log(ek_ref[band][valid]))))
    denom = float(np.sqrt(np.mean(pz_ref[band] ** 2)))
    m5 = float(np.mean(np.abs(pz_t[band] - pz_ref[band])) / max(denom, 1e-30))
    out = {
        "cache": a.cache, "state": a.state, "n_rollout_windows": n_ok,
        "steps": a.steps, "burn": n_burn, "kf": a.kf, "knu": a.knu,
        "band_lo": lo, "band_hi": hi, "scale": scale,
        "ref_energy_phys": e_phys,
        "ref_stats": ref_stats,
        "M4_free_aggregate": m4, "M5_free_aggregate": m5,
        "M4_free_across_windows": {
            "mean": float(np.mean([r["M4"] for r in per_win])),
            "median": float(np.median([r["M4"] for r in per_win])),
            "std": float(np.std([r["M4"] for r in per_win])),
        },
        "M5_free_across_windows": {
            "mean": float(np.mean([r["M5"] for r in per_win])),
            "median": float(np.median([r["M5"] for r in per_win])),
            "std": float(np.std([r["M5"] for r in per_win])),
        },
        "per_window": per_win,
        "elapsed_s": time.time() - t_start,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"FLOOR {os.path.basename(a.cache)}: M4_free={m4:.4f} M5_free={m5:.4f} "
          f"(windows={n_ok}, elapsed={time.time()-t_start:.0f}s) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
