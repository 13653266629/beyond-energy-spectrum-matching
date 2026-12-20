# -*- coding: utf-8 -*-
"""只评测、不重训：加载已保存的 model.pt，在指定的测试集上重算指标。

为什么需要它：
  ① 轴 B 的结论可能被**训练/测试段的能量偏移（14.7%）**污染 ——
     M4/M5 的"地板"也许不是模型能力，而是分布偏移。换测试子集重评就能判。
  ② 重训一个模型要 13 分钟；重评只要几十秒。判混淆问题时，这个差别很关键。

用法：
  python eval_model.py --model experiments/_axb_spec_3/model.pt
  python eval_model.py --model experiments/_axb_spec_3/model.pt \
      --test-subset data/test_subset_matched.json --tag "匹配子集"
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import metrics as M                                   # noqa: E402
from models import FNO2d                              # noqa: E402
from train import apply_constraint                    # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--test-subset", dest="test_subset", default="")
    ap.add_argument("--conserve", default="none")
    ap.add_argument("--roll-steps", dest="roll_steps", type=int, default=50)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu",
                    help="默认 cpu（开箱即用）；--device cuda 需宿主 cuFFT 正常，"
                         "auto 仅在 CUDA 设备数>0 时用 GPU")
    a = ap.parse_args()
    if a.device == "cpu" or (a.device == "auto" and
                             not (torch.cuda.is_available() and torch.cuda.device_count() > 0)):
        dev = "cpu"
    elif a.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
        raise SystemExit("CUDA 不可用（device_count==0）")
    else:
        dev = "cuda"

    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    cfg, scale = ck["config"], ck["scale"]

    # ---- 数据：按 config 里的参数重建缓存键，只读缓存，不重新生成
    cache_dir = os.path.join(HERE, "data")
    if cfg.get("from_state"):
        key = (f"win_{os.path.basename(cfg['from_state']).replace('.npz', '')}"
               f"_ntr{cfg['n_train']}_nte{cfg['n_test']}_sv{cfg['n_save']}"
               f"_fs{cfg['frame_stride']}_gap{cfg['win_gap']}_bi{cfg['burn_in']}.npz")
    else:
        print("只支持 --from-state 生成的数据集")
        return 1
    path = os.path.join(cache_dir, key)
    if not os.path.exists(path):
        print(f"缓存不存在：{path}")
        return 1
    d = np.load(path)
    te = d["te"]
    n_save = int(cfg["n_save"])
    n_roll = min(a.roll_steps, n_save - 1)

    if a.test_subset:
        import json
        with open(a.test_subset, encoding="utf-8") as fh:
            idx = np.asarray(json.load(fh)["indices"], dtype=int)
        idx = idx[(idx >= 0) & (idx < te.shape[0])]
        tag = a.tag or "匹配子集"
    else:
        idx = np.arange(te.shape[0])
        tag = a.tag or "全测试集"

    model = FNO2d(modes=cfg["modes"], width=cfg["width"], n_layers=4).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    t0 = time.time()
    preds = []
    for i in idx:
        x0 = torch.from_numpy(te[i, :n_roll] / scale).to(dev).unsqueeze(1)
        with torch.no_grad():
            y = apply_constraint(model(x0), x0, a.conserve)
        preds.append((y[:, 0] * scale).cpu().numpy())
    pred = np.stack(preds)
    gt = te[idx, 1:n_roll + 1].astype(np.float64)

    times = np.arange(1, n_roll + 1) * float(cfg.get("dt", 1e-3)) * int(cfg["frame_stride"])
    k_band = (2, max(3, int(cfg["N"]) // 3))
    per = [M.evaluate_all(pred[i].astype(np.float64), gt[i], times, k_band)
           for i in range(pred.shape[0])]
    m1 = float(np.median([p["M1_short_horizon"]["rel_l2_final"] for p in per]))
    m4_arr = np.array([p["M4_spectrum_deviation"]["band_mean"] for p in per])
    m5_arr = np.array([p["M5_flux_deviation"]["rel_dev"] for p in per])
    m4, m5 = float(np.median(m4_arr)), float(np.median(m5_arr))
    # 跨窗分位数：这是**样本不确定度**（同一模型在不同测试窗上的离散），
    # 不是**种子不确定度**（换随机种子重训的离散）。两者都要，但别混淆。
    q4 = np.percentile(m4_arr, [25, 75])
    q5 = np.percentile(m5_arr, [25, 75])
    print(f"{os.path.basename(os.path.dirname(a.model)):<20}"
          f"  {tag:<10}  conserve={a.conserve:<8}"
          f"  n={len(idx):>3}  M1={m1:.4f}  "
          f"M4={m4:.4f} [{q4[0]:.4f},{q4[1]:.4f}]  "
          f"M5={m5:.4f} [{q5[0]:.4f},{q5[1]:.4f}]"
          f"   {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
