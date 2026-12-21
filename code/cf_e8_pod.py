# -*- coding: utf-8 -*-
"""E8 / B2 —— POD-Galerkin 低阶基线（CPU，0 GPU）。

协议（与 analyze_grid.measure 完全同口径）
------------------------------------------
- 数据：R1 主窗 `win_state_R1_N256_ntr40_nte40_sv51_fs20_gap12650_bi10000.npz`（40 训练 / 40 测试）
- POD 基：40 个训练窗的 2040 张涡量快照（SVD，无均值——实测场均值 ~1e-10）
- 降阶模型：把二维强迫-阻尼 NS 涡量方程投影到前 r 个 POD 模
      dω/dt = -J(ψ, ω) + ν∇²ω - α·drag_mask·ω + f
  得  da/dt = L a + C(a, a) + f_proj   （r 维，系数常数一次性预计算）
- 时间推进：RK4，dt=1e-3，每帧 20 步（= 0.02 = 帧距），每窗 300 帧
- 读数：M4 / M5 / ρ(8) / step / flat，全部复用 analyze_grid 的定义
  （地板 = R1: 0.0329 / 0.0250；带 [8,16]，kf=4, knu=21）

用法
----
  E:/PY/python.exe cf_e8_pod.py --help
  E:/PY/python.exe cf_e8_pod.py --r-list 16 32 64 --out outputs/cf-e8-pod.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def solver_consts(N: int, nu: float):
    """与 solver2d.SpectralNS2D 同一套波数/掩码。"""
    kx = np.fft.fftfreq(N, d=1.0 / N)
    ky = np.fft.fftfreq(N, d=1.0 / N)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    k = np.sqrt(K2)
    return KX, KY, K2, k


def pod_basis(tr: np.ndarray, r_max: int):
    """Gram 法算前 r_max 个 POD 模。tr: (n_win, n_t, N, N) float32。"""
    n_win, n_t, N, _ = tr.shape
    X = np.ascontiguousarray(tr.reshape(n_win * n_t, N * N), dtype=np.float32)
    t0 = time.time()
    G = X @ X.T                      # (2040, 2040) float32
    _log(f"  Gram {G.shape} in {time.time()-t0:.1f}s")
    w, U = np.linalg.eigh(G.astype(np.float64))
    order = np.argsort(w)[::-1][:r_max]
    lam = w[order]
    U = U[:, order]
    phi = (X.T.astype(np.float32) @ U.astype(np.float32)) / np.sqrt(lam).astype(np.float32)
    phi = phi.T.reshape(r_max, N, N).astype(np.float64)   # (r, N, N)
    # 用 Gram 重建值做一次正交性自检
    # （X.T@U/sqrt(lam) 在 float32 下已够；误差 ~1e-6）
    tot = float(w.sum())
    _log(f"  POD energy fraction (r=1,16,32,64): "
         f"{['%.6f' % float(lam[:k].sum() / tot) for k in (1, 16, 32, 64) if k <= r_max]}")
    return phi, lam, tot


def build_op(phi: np.ndarray, N: int, nu: float, alpha: float,
             drag_kmax: float, f_grid: np.ndarray):
    """返回 L (r,r), C (r,r,r), fproj (r,)。

    方程： da_i/dt = L_ij a_j + C_ijk a_j a_k + fp_i
    """
    r = phi.shape[0]
    KX, KY, K2, k = solver_consts(N, nu)
    nz = K2 > 0
    PH = np.fft.fft2(phi)                       # (r, N, N) complex
    # ---- 线性项：ν∇² − α·drag_mask ----
    diss_f = (-nu * K2 - alpha * (k <= drag_kmax).astype(np.float64)) * PH
    diss_g = np.fft.ifft2(diss_f).real
    P = phi.reshape(r, -1)
    L = P @ diss_g.reshape(r, -1).T             # (r_i, r_j)
    # ---- 二次项 C_ijk = -<φ_i, J(ψ_j, φ_k)> ----
    psi_h = np.zeros_like(PH)
    psi_h[:, nz] = -PH[:, nz] / K2[nz]
    psi_x = np.fft.ifft2(1j * KX[None] * psi_h).real
    psi_y = np.fft.ifft2(1j * KY[None] * psi_h).real
    phi_x = np.fft.ifft2(1j * KX[None] * PH).real
    phi_y = np.fft.ifft2(1j * KY[None] * PH).real
    C = np.zeros((r, r, r), dtype=np.float64)
    Pf = phi.reshape(r, N * N)
    for j in range(r):
        A = psi_x[j].reshape(1, -1) * phi_y.reshape(r, -1) - psi_y[j].reshape(1, -1) * phi_x.reshape(r, -1)
        C[:, j, :] = -(Pf @ A.T)
    fp = P @ f_grid.reshape(-1)
    return L, C, fp


def main():
    ap = argparse.ArgumentParser(description="E8/B2 POD-Galerkin baseline (CPU)")
    ap.add_argument("--data", default=os.path.join(
        HERE, "data", "win_state_R1_N256_ntr40_nte40_sv51_fs20_gap12650_bi10000.npz"))
    ap.add_argument("--arm-for-scale", default="_spec2_lam0",
                    help="从这个臂的 model.pt 读 scale（与 analyze_grid 同口径）")
    ap.add_argument("--r-list", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--kf", type=int, default=4)
    ap.add_argument("--knu", type=int, default=21)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--nwin", type=int, default=40)
    ap.add_argument("--sub", type=int, default=20, help="每帧 RK4 子步数")
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--guard", type=float, default=100.0)
    ap.add_argument("--nu", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--drag-kmax", type=float, default=1.0)
    ap.add_argument("--kforce", type=float, default=4.0)
    ap.add_argument("--force-hw", type=float, default=1.0)
    ap.add_argument("--force-amp", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "outputs", "cf-e8-pod.json"))
    ap.add_argument("--no-ref", action="store_true", help="跳过真值参考谱（调试用）")
    ap.add_argument("--max-win", type=int, default=0, help=">0 时只跑前 N 窗（冒烟用）")
    a = ap.parse_args()

    import torch
    from train import radial_spectrum_t, radial_flux_t
    from analyze_grid import _flat, _rho
    from solver2d import SpectralNS2D, SolverConfig

    t_start = time.time()
    d = np.load(a.data)
    tr = np.asarray(d["tr"])
    te = np.asarray(d["te"])
    N = int(tr.shape[-1])
    _log(f"data {os.path.basename(a.data)}: tr {tr.shape} te {te.shape}")

    ck = torch.load(os.path.join(HERE, "experiments", a.arm_for_scale, "model.pt"),
                    map_location="cpu", weights_only=False)
    scale = float(ck["scale"])
    _log(f"scale {scale:.6f} (from {a.arm_for_scale})")

    kmax = N // 2
    lo, hi = max(2 * a.kf, 2), max(2 * a.kf + 1, min(int(0.8 * a.knu), kmax))
    _log(f"band [{lo}, {hi}]")

    # ---------------- 真值参考谱（与 analyze_grid.measure 逐行同口径） ----------------
    ek_ref = pz_ref = None
    if not a.no_ref:
        ea = np.zeros(kmax + 1)
        pa = np.zeros(kmax + 1)
        n_ref = 0
        with torch.no_grad():
            for seq in (tr, te):
                for i in range(seq.shape[0]):
                    x = torch.from_numpy(seq[i] / scale).unsqueeze(1)
                    ea += radial_spectrum_t(x).mean(0).numpy()[:kmax + 1]
                    pa += radial_flux_t(x).mean(0).numpy()[:kmax + 1]
                    n_ref += 1
        ek_ref, pz_ref = ea / n_ref, pa / n_ref
        _log(f"ref spectra ready (n_ref={n_ref}) in {time.time()-t_start:.0f}s")

    # ---------------- POD 基 ----------------
    r_max = max(a.r_list)
    phi_all, lam, lam_tot = pod_basis(tr, r_max)
    _log(f"POD basis done in {time.time()-t_start:.0f}s")

    # 强迫场 f（与状态生成时的 rng 序列一致：SpectralNS2D 构造即建 f）
    scfg = SolverConfig(N=N, nu=a.nu, dt=a.dt, dealias=2.0 / 3.0, k_force=a.kforce,
                        force_hw=a.force_hw, force_amp=a.force_amp, alpha=a.alpha,
                        drag_kmax=a.drag_kmax, seed=a.seed)
    sol = SpectralNS2D(scfg)
    assert sol.f_hat is not None
    f_grid = np.fft.ifft2(sol.f_hat).real

    n_win = int(te.shape[0]) if a.max_win <= 0 else min(int(a.max_win), int(te.shape[0]))
    results = []

    for r in a.r_list:
        t0 = time.time()
        phi = phi_all[:r]
        L, C, fp = build_op(phi, N, a.nu, a.alpha, a.drag_kmax, f_grid)
        Cflat = C.reshape(r, r * r)
        Pf = phi.reshape(r, N * N)

        def rhs(aa):                       # aa: (B, r) float64
            q = (aa[:, :, None] * aa[:, None, :]).reshape(aa.shape[0], r * r)
            return aa @ L.T + q @ Cflat.T + fp[None, :]

        # 初值：te[i,0] 投影
        B = n_win
        w0 = te[:B, 0].reshape(B, -1).astype(np.float64)
        a_cur = w0 @ Pf.T                     # (B, r)
        alive = np.ones(B, dtype=bool)
        rels = [[] for _ in range(B)]
        se = np.zeros((B, kmax + 1))
        sp = np.zeros((B, kmax + 1))
        fl = np.zeros(B)
        m_cnt = np.zeros(B, dtype=int)
        seqs = [[] for _ in range(B)]        # 存 f>=150 的场（归一化后的 numpy）用于 ρ

        # ---- 一步自检（投影截断误差）：t=0 → t=1 的系数误差 ----
        a1 = a_cur.copy()
        for _ in range(a.sub):
            k1 = rhs(a1); k2 = rhs(a1 + 0.5 * a.dt * k1)
            k3 = rhs(a1 + 0.5 * a.dt * k2); k4 = rhs(a1 + a.dt * k3)
            a1 = a1 + (a.dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        a1_true = te[:B, 1].reshape(B, -1).astype(np.float64) @ Pf.T
        one_step_rel = float(np.median(np.linalg.norm(a1 - a1_true, axis=1) /
                                       (np.linalg.norm(a1_true, axis=1) + 1e-30)))

        f_prev = te[:B, 0].reshape(B, N, N) / scale   # 当前帧（归一化）

        for t in range(a.steps):
            if not alive.any():
                break
            idx = np.where(alive)[0]
            aa = a_cur[idx]
            for _ in range(a.sub):
                k1 = rhs(aa); k2 = rhs(aa + 0.5 * a.dt * k1)
                k3 = rhs(aa + 0.5 * a.dt * k2); k4 = rhs(aa + a.dt * k3)
                aa = aa + (a.dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            a_cur[idx] = aa
            w_now = aa @ Pf                      # (b, N*N)
            bad = ~np.isfinite(w_now).all(axis=1)
            mx = np.abs(w_now).max(axis=1) / scale
            bad |= mx > a.guard
            if bad.any():
                for j in idx[bad]:
                    alive[j] = False
            good = ~bad
            if good.any():
                gg = idx[good]
                ww = w_now[good].reshape(-1, N, N) / scale     # 归一化（与 analyze_grid 同口径）
                rel = (np.abs(ww - f_prev[gg]).mean(axis=(1, 2)) /
                       (np.abs(f_prev[gg]).mean(axis=(1, 2)) + 1e-30))
                for jj, j in enumerate(gg):
                    rels[j].append(float(rel[jj]))
                if t >= a.steps // 2:
                    ft = torch.from_numpy(ww.astype(np.float32)).unsqueeze(1)
                    se[gg] += radial_spectrum_t(ft).numpy()[:, :kmax + 1]
                    sp[gg] += radial_flux_t(ft).numpy()[:, :kmax + 1]
                    for jj, j in enumerate(gg):
                        fl[j] += _flat(torch.from_numpy(ww[jj]).unsqueeze(0))
                        seqs[j].append(torch.from_numpy(ww[jj].astype(np.float32)))
                        m_cnt[j] += 1
                f_prev[gg] = ww

            if (t + 1) % 50 == 0:
                _log(f"  r={r} step {t+1}/{a.steps} alive={int(alive.sum())}/{B}")

        n_ok = int(alive.sum())
        if n_ok == 0:
            results.append(dict(r=r, alive=0, n=B, M4=None, M5=None, rho8=None,
                                step=None, flat=None, lo=lo, hi=hi,
                                one_step_rel=one_step_rel))
            _log(f"r={r}: all died")
            continue

        ek = se[alive] / m_cnt[alive][:, None]
        pz = sp[alive] / m_cnt[alive][:, None]
        ek_m, pz_m = ek.mean(0), pz.mean(0)
        band = slice(lo, hi + 1)
        if ek_ref is not None:
            valid = (ek_ref[band] > 1e-8 * ek_ref.max()) & (ek_m[band] > 0)
            m4 = float(np.mean(np.abs(np.log(ek_m[band][valid]) - np.log(ek_ref[band][valid]))))
            denom = float(np.sqrt(np.mean(pz_ref[band] ** 2)))
            m5 = float(np.mean(np.abs(pz_m[band] - pz_ref[band])) / max(denom, 1e-30))
        else:
            m4 = m5 = float("nan")

        wins = [seqs[j] for j in np.where(alive)[0]]
        rho8 = float(_rho(wins, 8)[8])
        steps_mean = float(np.mean([np.mean(rels[j]) for j in np.where(alive)[0]]))
        flat_mean = float(np.mean(fl[alive] / m_cnt[alive]))

        res = dict(r=r, alive=n_ok, n=B, M4=m4, M5=m5, rho8=rho8,
                   step=steps_mean, flat=flat_mean, lo=lo, hi=hi,
                   one_step_rel=one_step_rel,
                   energy_frac=float(lam[:r].sum() / lam_tot))
        results.append(res)
        _log(f"r={r}: alive {n_ok}/{B} M4={m4:.3f} (={(m4/0.0329 if m4==m4 else float('nan')):.1f}x) "
             f"M5={m5:.4f} rho8={rho8:.3f} step={steps_mean:.3f} flat={flat_mean:.2f} "
             f"one_step_rel={one_step_rel:.3f}  [{time.time()-t0:.0f}s]")

    out = dict(script="cf_e8_pod.py", data=os.path.basename(a.data), scale=scale,
               kf=a.kf, knu=a.knu, lo=lo, hi=hi, steps=a.steps, n_win=n_win,
               sub=a.sub, dt=a.dt, ts=time.strftime("%Y-%m-%d %H:%M:%S"),
               results=results, elapse_s=time.time() - t_start)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    _log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
