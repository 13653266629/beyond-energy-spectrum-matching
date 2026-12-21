"""将 R3 的 12+12 窗口缓存扩展到 40 窗（20+20），从原缓存 ckpt 接续，不重算已有窗口。

原 R3 缓存：burn_in=2000, win_gap=3000, span=1000, 24 窗 → 轨迹到 step 72000；
ckpt 存于 step 60000。本脚本从 60000 接续到 120000，仅采集 i=24..39 的新窗口，
然后拼成 40 窗候选池（tr=前20/te=后20 仅作为占位，随后由 make_stratified_split.py
按初始能量重新分层 20/20）。
"""
import os
import time
import numpy as np

from solver2d import SpectralNS2D, SolverConfig

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
STATE = os.path.join(DATA, "state_R3_N256.npz")
BASE_CACHE = os.path.join(DATA, "win_state_R3_N256_ntr12_nte12_sv51_fs20_gap3000_bi2000.npz")
CKPT = BASE_CACHE + ".ckpt.npz"
EXTRA_DIR = os.path.join(DATA, "_r3_extra_wins")
EXTRA_CKPT = os.path.join(DATA, "_r3_extend.ckpt.npz")
POOL = os.path.join(DATA, "win_state_R3_N256_pool40_sv51_fs20_gap3000_bi2000.npz")

N_SAVE, STRIDE, GAP, BI = 51, 20, 3000, 2000
N_OLD, N_TOTAL = 24, 40


def main():
    os.makedirs(EXTRA_DIR, exist_ok=True)
    with np.load(STATE, allow_pickle=True) as z:
        meta = z["meta"].item()
    cfg = SolverConfig(**meta["config"])
    with np.load(BASE_CACHE) as d:
        old = np.concatenate([np.asarray(d["tr"]), np.asarray(d["te"])], axis=0)
        E_series = np.asarray(d["E_series"], dtype=float)
        diag_every = int(d["diag_every"])
    assert old.shape == (N_OLD, N_SAVE, cfg.N, cfg.N), old.shape

    sim = SpectralNS2D(cfg)
    with np.load(CKPT, allow_pickle=True) as z:
        sim.omega_hat = np.asarray(z["omega_hat"]).astype(np.complex128)
        start_s = int(z["step"])
    if os.path.exists(EXTRA_CKPT):
        with np.load(EXTRA_CKPT, allow_pickle=True) as z:
            sim.omega_hat = np.asarray(z["omega_hat"]).astype(np.complex128)
            start_s = int(z["step"])
        print(f"[resume] extra ckpt step={start_s}", flush=True)

    T_end = BI + (N_TOTAL - 1) * GAP + (N_SAVE - 1) * STRIDE
    print(f"R3 extend: start={start_s} end={T_end} new windows i={N_OLD}..{N_TOTAL-1}", flush=True)

    extra = {}
    for i in range(N_OLD, N_TOTAL):
        p = os.path.join(EXTRA_DIR, f"w{i:03d}.npy")
        if os.path.exists(p):
            extra[i] = np.load(p)
    print(f"已有额外窗口 {len(extra)}/{N_TOTAL - N_OLD}", flush=True)
    if len(extra) == N_TOTAL - N_OLD:
        # 16 个额外窗口已全部落盘：直接拼 40 窗候选池，不再重跑求解器
        allw = np.concatenate([old] + [extra[i][None, ...] for i in range(N_OLD, N_TOTAL)], axis=0)
        np.savez_compressed(POOL, tr=allw[:20], te=allw[20:], E_series=E_series,
                            diag_every=np.array(diag_every))
        print(f"wrote pool {POOL}: {allw.shape}", flush=True)
        return

    want = {}
    for i in range(N_OLD, N_TOTAL):
        base = BI + i * GAP
        for j in range(N_SAVE):
            want[base + j * STRIDE] = (i, j)
    frames = {i: np.zeros((N_SAVE, cfg.N, cfg.N), dtype=np.float32) for i in range(N_OLD, N_TOTAL)}
    for i, arr in extra.items():
        frames[i] = arr

    t0 = time.time()
    last_ck = start_s
    for s in range(start_s, T_end + 1):
        hit = want.get(s)
        if hit is not None:
            i, j = hit
            if i not in extra:
                frames[i][j] = np.fft.ifft2(sim.omega_hat).real.astype(np.float32)
                if j == N_SAVE - 1:
                    np.save(os.path.join(EXTRA_DIR, f"w{i:03d}.npy"), frames[i])
                    extra[i] = frames[i]
                    print(f"  saved window {i} at step {s} elapsed {time.time()-t0:.0f}s", flush=True)
        if s < T_end:
            sim.step()
        if s - last_ck >= 10000:
            tmp = EXTRA_CKPT + ".tmp"
            with open(tmp, "wb") as fh:
                np.savez(fh, omega_hat=sim.omega_hat, step=np.array(s))
            os.replace(tmp, EXTRA_CKPT)
            last_ck = s
            print(f"  ckpt step {s} elapsed {time.time()-t0:.0f}s", flush=True)

    assert len(extra) == N_TOTAL - N_OLD
    allw = np.concatenate([old] + [extra[i][None, ...] for i in range(N_OLD, N_TOTAL)], axis=0)
    np.savez_compressed(POOL, tr=allw[:20], te=allw[20:], E_series=E_series,
                        diag_every=np.array(diag_every))
    print(f"wrote pool {POOL}: {allw.shape}", flush=True)


if __name__ == "__main__":
    main()
