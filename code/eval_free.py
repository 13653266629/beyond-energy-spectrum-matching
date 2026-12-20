# -*- coding: utf-8 -*-
"""自由推演统计评测 —— 补 L2（"单步评测不含长期行为"）的那一块。

**为什么问题要这样问。**
单步评测测的是"给定真值状态时，模型的瞬时保真度"；受真值约束的推演（rollout）测的是
"跟着真值能走多远" —— 但对混沌系统，轨迹必然去相关（M1 自然趋向 1~1.4），
所以那个口径既混入复合误差、又不反映物理。

真正对应"级联有没有被守住"的问法是：
    **让模型自己跑起来（不注入任何真值），看它自己的长期统计
      （时间平均的 E(k) 与 Π_Z(k)）是否落在真值的统计上。**
轨迹去不相关无所谓 —— 级联体现在**统计剖面的形状**上，不在某一条轨迹上。

判据沿用 M4/M5 的公式，但目标换成**真值的统计**：
默认直接用缓存的 4080 帧真值算（同一段轨迹、同一段时间，比标定更贴合），
也可用 `--ref-calib` 指定标定 JSON（若该 JSON 含曲线数组）。

    M4_free = mean_k |ln E_model(k) − ln E_ref(k)|      （惯性能区内）
    M5_free = mean_k |Π_model(k) − Π_ref(k)| / RMS(Π_ref)

用法：
  python eval_free.py --model experiments/_axb_spec_0/model.pt --free-steps 1000
  python eval_free.py --model ... --free-steps 200 --eval-windows 2      # 快速验证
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
                    help="参考态标定 JSON（含 Ek/Pi_Z 数组）。留空则从缓存真值帧直接算")
    ap.add_argument("--free-steps", dest="free_steps", type=int, default=300,
                help="自由推演步数；判据协议的默认值是 300")
    ap.add_argument("--burn-frac", dest="burn_frac", type=float, default=0.5,
                    help="前百分之多少算瞬态、不纳入统计")
    ap.add_argument("--eval-windows", dest="eval_windows", type=int, default=0)
    ap.add_argument("--kf", type=int, default=4, help="强迫波数（定惯性能区窗口）")
    ap.add_argument("--knu", type=int, default=21, help="耗散波数 k_ν（定窗口上界）")
    ap.add_argument("--tag", default="")
    ap.add_argument("--stable-max", dest="stable_max", type=float, default=100.0,
                    help="自由推演的稳定性守卫：|ω|max 超过此值即判该窗发散。"
                         "真值约 26，故 100 已远超物理范围。**这个阈值必须报出来**，"
                         "因为它直接决定了'多少窗口存活'这个数字")
    a = ap.parse_args()

    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    cfg, scale = ck["config"], ck["scale"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if not cfg.get("from_state"):
        print("只支持 --from-state 生成的数据集")
        return 1
    key = (f"win_{os.path.basename(cfg['from_state']).replace('.npz', '')}"
           f"_ntr{cfg['n_train']}_nte{cfg['n_test']}_sv{cfg['n_save']}"
           f"_fs{cfg['frame_stride']}_gap{cfg['win_gap']}_bi{cfg['burn_in']}.npz")
    path = os.path.join(HERE, "data", key)
    if not os.path.exists(path):
        print(f"缓存不存在：{path}")
        return 1
    d = np.load(path)
    tr, te = d["tr"], d["te"]
    kmax = int(cfg["N"]) // 2
    lo, hi = max(2 * a.kf, 2), max(2 * a.kf + 1, min(int(0.8 * a.knu), kmax))

    # ---- 参考统计：优先用标定 JSON 的曲线数组；否则从缓存真值帧直接算
    if a.ref_calib:
        ref = json.load(open(a.ref_calib, encoding="utf-8"))
        ek_ref = np.asarray(ref["Ek"], dtype=np.float64)[:kmax + 1]
        pz_ref = np.asarray(ref["Pi_Z"], dtype=np.float64)[:kmax + 1]
        src = os.path.basename(a.ref_calib)
    else:
        ek_acc = np.zeros(kmax + 1)
        pz_acc = np.zeros(kmax + 1)
        n_win = 0                      # ← 除以**窗数**，不是帧数
        with torch.no_grad():
            for seq in (tr, te):
                for i in range(seq.shape[0]):
                    x = torch.from_numpy(seq[i] / scale).to(dev).unsqueeze(1)
                    # radial_spectrum_t 已对帧取平均 → 每个窗口贡献 1 个样本
                    ek_acc += radial_spectrum_t(x).mean(0).cpu().numpy()[:kmax + 1]
                    pz_acc += radial_flux_t(x).mean(0).cpu().numpy()[:kmax + 1]
                    n_win += 1
        ek_ref, pz_ref = ek_acc / n_win, pz_acc / n_win
        src = f"缓存真值帧（{n_win} 窗）"
        # ⚠️ 自检：参考谱的总能量必须与真值对得上。
        # 曾经这里除以帧数而非窗数，参考谱被压低 51 倍，导致 M4_free 虚高到 5.27。
        # 这类"单位错了"的错误不会报错，只会给出一个荒谬但看似正常的数字。
        e_ref_norm = float(np.sum(ek_ref[1:kmax]))
        e_phys = e_ref_norm * scale ** 2
        if not (0.5 < e_phys < 3.0):
            print(f"⚠️ 参考谱自检失败：由参考谱反推的总能量 E={e_phys:.4f}"
                  f"（应在 0.5~3.0 之间，R1 实测 1.16）。分母可能算错了。")
            return 1
        print(f"      参考谱自检通过：E={e_phys:.4f}（R1 标定值 1.1644）")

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
                # 自由推演最容易在这里炸：显式守卫，绝不让它污染平均。
                # 阈值按物理量级定（真值 |ω|max≈26），而不是随便取个大数 ——
                # 否则"缓慢增长但已越界"的模型会被当成正常样本混进统计。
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
              f"{a.tag:<10} **全部窗口发散或被守卫拦下** —— 无法自由推演")
        return 1

    ek, pz = ek_acc / n_ok, pz_acc / n_ok
    band = slice(lo, hi + 1)
    valid = (ek_ref[band] > 1e-8 * ek_ref.max()) & (ek[band] > 0)
    m4 = float(np.mean(np.abs(np.log(ek[band][valid]) - np.log(ek_ref[band][valid])))) \
        if valid.any() else float("nan")
    denom = float(np.sqrt(np.mean(pz_ref[band] ** 2)))
    m5 = float(np.mean(np.abs(pz[band] - pz_ref[band])) / max(denom, 1e-30))

    name = os.path.basename(os.path.dirname(a.model))
    print(f"{name:<20} {a.tag:<10} {a.free_steps}步×{n_ok}/{len(idx)}窗"
          f"（发散 {n_blow}） k∈[{lo},{hi}]  参考={src}  "
          f"**M4_free={m4:.4f}  M5_free={m5:.4f}**  {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
