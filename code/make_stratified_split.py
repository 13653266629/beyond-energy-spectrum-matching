"""按初始涡量场总能量分层重新划分既有长轨迹窗口（P0-2 整改）。

设计（预先固定，不依赖任何模型结果）：
  1. 将既有 n_train+n_test 个互不重叠窗口按时间顺序切成 B 个连续块（默认 8 块）；
  2. 每块内按“窗口首帧涡量场总能量”升序排序，相邻两窗配成一对（能量最接近）；
  3. 每对用固定 RNG 随机分给训练/测试各一个；因此每块训练/测试各占一半，
     能量分布逐块匹配，同时任何两窗仍来自原缓存，保持原有 win_gap 间隔；
  4. 所有模型共享同一新训练集与同一新测试集；不修改原始缓存。

输出：新 npz（含 tr, te, 原 E_series/diag_every 供旧接口读取）+ JSON 划分报告。
"""
import argparse
import json
import os

import numpy as np

from solver2d import SolverConfig, SpectralNS2D


def window_initial_energy(w0: np.ndarray, k2: np.ndarray) -> float:
    w = np.fft.fft2(w0.astype(np.float64)).astype(np.complex128)
    n = w0.shape[0]
    nz = k2 > 0
    return float(0.5 * np.sum(np.abs(w[nz]) ** 2 / k2[nz]) / n ** 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-cache", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out-cache", required=True)
    ap.add_argument("--report-json", required=True)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261220)
    a = ap.parse_args()

    with np.load(a.state, allow_pickle=True) as z:
        meta = z["meta"].item()
    cfg = SolverConfig(**meta["config"])
    sim = SpectralNS2D(cfg)
    k2 = np.asarray(sim.k2)

    with np.load(a.in_cache) as d:
        tr_old = np.asarray(d["tr"])
        te_old = np.asarray(d["te"])
        E_series = np.asarray(d["E_series"], dtype=float)
        diag_every = int(d["diag_every"])
    n_tr, n_te = tr_old.shape[0], te_old.shape[0]
    n_all = n_tr + n_te
    allw = np.concatenate([tr_old, te_old], axis=0)
    assert n_all % a.blocks == 0, (n_all, a.blocks)
    per_block = n_all // a.blocks
    assert per_block % 2 == 0, per_block

    print(f"读取 {os.path.basename(a.in_cache)}: train {tr_old.shape} test {te_old.shape}")
    print("计算各窗口首帧总能量（FFT）...", flush=True)
    e_init = np.array([window_initial_energy(w[0], k2) for w in allw])
    e_mean = np.array([window_initial_energy(w.mean(axis=0), k2) for w in allw])
    # 附加：窗口时间平均场不一定等于平均能量，仅作报告参考；分层只用 e_init。
    rng = np.random.default_rng(a.seed)
    tr_idx, te_idx = [], []
    for b in range(a.blocks):
        idx = np.arange(b * per_block, (b + 1) * per_block)
        order = idx[np.argsort(e_init[idx], kind="mergesort")]
        for j in range(0, per_block, 2):
            i0, i1 = int(order[j]), int(order[j + 1])
            if rng.random() < 0.5:
                tr_idx.append(i0); te_idx.append(i1)
            else:
                tr_idx.append(i1); te_idx.append(i0)
    tr_idx = np.array(sorted(tr_idx), dtype=int)
    te_idx = np.array(sorted(te_idx), dtype=int)
    assert len(set(tr_idx) & set(te_idx)) == 0
    assert len(tr_idx) == n_tr and len(te_idx) == n_te

    tr = allw[tr_idx]
    te = allw[te_idx]
    # 原缓存窗口间距（由文件名不可靠，报告由调用方传/或由时间索引推导）；这里按已知轨迹
    # 报告最小窗口起点间隔占位为空，由 --win-gap 传入更好。保持泛用：只报告索引间隔。
    diff = np.abs(tr_idx[:, None] - te_idx[None, :])
    min_idx_sep = int(diff.min())

    e_tr, e_te = e_init[tr_idx], e_init[te_idx]
    rel = float(abs(e_te.mean() / e_tr.mean() - 1.0)) if e_tr.mean() else float("nan")
    # 能量分布的 KS 距离（不依赖 scipy：两样本 ECDF 最大差）
    grid = np.sort(np.concatenate([e_tr, e_te]))
    c1 = np.searchsorted(np.sort(e_tr), grid, side="right") / len(e_tr)
    c2 = np.searchsorted(np.sort(e_te), grid, side="right") / len(e_te)
    ks = float(np.max(np.abs(c1 - c2)))
    print(f"新划分: {len(tr_idx)} train / {len(te_idx)} test; 初始能量 train "
          f"{e_tr.mean():.6f}±{e_tr.std():.6f} vs test {e_te.mean():.6f}±{e_te.std():.6f}; "
          f"相对差 {rel*100:.3f}%; KS={ks:.3f}; 最小窗口索引差 {min_idx_sep}")

    os.makedirs(os.path.dirname(a.out_cache), exist_ok=True)
    np.savez_compressed(a.out_cache, tr=tr, te=te, E_series=E_series,
                        diag_every=np.array(diag_every),
                        stratified=np.array(True),
                        tr_orig_idx=tr_idx, te_orig_idx=te_idx,
                        E_init_all=e_init, E_init_tr=e_tr, E_init_te=e_te)
    rep = {
        "in_cache": a.in_cache,
        "state": a.state,
        "out_cache": a.out_cache,
        "blocks": a.blocks,
        "seed": a.seed,
        "n_train": int(len(tr_idx)), "n_test": int(len(te_idx)),
        "tr_orig_idx": tr_idx.tolist(), "te_orig_idx": te_idx.tolist(),
        "E_init_train": {k: float(v) for k, v in {
            "mean": e_tr.mean(), "std": e_tr.std(), "min": e_tr.min(), "max": e_tr.max()}.items()},
        "E_init_test": {k: float(v) for k, v in {
            "mean": e_te.mean(), "std": e_te.std(), "min": e_te.min(), "max": e_te.max()}.items()},
        "rel_mean_diff": rel,
        "ks_distance_E_init": ks,
        "min_train_test_window_index_sep": min_idx_sep,
    }
    with open(a.report_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"写出 {a.out_cache}")
    print(f"写出 {a.report_json}")


if __name__ == "__main__":
    main()
