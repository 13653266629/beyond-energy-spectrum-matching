"""计算（分层）划分后训练/测试窗口的逐帧总能量统计，并回写划分报告。"""
import argparse
import json

import numpy as np

from solver2d import SolverConfig, SpectralNS2D


def energy_of_frame(w: np.ndarray, k2: np.ndarray) -> float:
    wh = np.fft.fft2(w.astype(np.float64))
    nz = k2 > 0
    return float(0.5 * np.sum(np.abs(wh[nz]) ** 2 / k2[nz]) / w.shape[0] ** 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--report-json", required=True)
    a = ap.parse_args()
    with np.load(a.state, allow_pickle=True) as z:
        meta = z["meta"].item()
    sim = SpectralNS2D(SolverConfig(**meta["config"]))
    k2 = np.asarray(sim.k2)
    with np.load(a.cache) as d:
        tr, te = np.asarray(d["tr"]), np.asarray(d["te"])
    e_tr_w = np.array([np.mean([energy_of_frame(f, k2) for f in w]) for w in tr])
    e_te_w = np.array([np.mean([energy_of_frame(f, k2) for f in w]) for w in te])
    out = {
        "note": "window-mean total energy E averaged over all 51 frames (same definition as solver.energy())",
        "train": {"mean": float(e_tr_w.mean()), "std": float(e_tr_w.std()),
                  "min": float(e_tr_w.min()), "max": float(e_tr_w.max())},
        "test": {"mean": float(e_te_w.mean()), "std": float(e_te_w.std()),
                 "min": float(e_te_w.min()), "max": float(e_te_w.max())},
        "rel_mean_diff": float(abs(e_te_w.mean() / e_tr_w.mean() - 1.0)),
        "window_mean_E_train": e_tr_w.tolist(),
        "window_mean_E_test": e_te_w.tolist(),
    }
    with open(a.report_json, encoding="utf-8") as f:
        rep = json.load(f)
    rep["window_mean_E"] = out
    with open(a.report_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("train", "test", "rel_mean_diff")}, indent=2))


if __name__ == "__main__":
    main()
