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

from models import FNO2d, CNN2d                     # noqa: E402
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
    ap.add_argument("--test-subset", dest="test_subset", default="",
                    help="JSON（含 indices）；只在匹配子集上自由推演，并以同子集真值统计作主参考")
    ap.add_argument("--kf", type=int, default=4, help="强迫波数（定惯性能区窗口）")
    ap.add_argument("--knu", type=int, default=21, help="耗散波数 k_ν（定窗口上界）")
    ap.add_argument("--tag", default="")
    ap.add_argument("--stable-max", dest="stable_max", type=float, default=100.0,
                    help="自由推演的稳定性守卫：|ω|max 超过此值即判该窗发散。"
                         "真值约 26，故 100 已远超物理范围。**这个阈值必须报出来**，"
                         "因为它直接决定了'多少窗口存活'这个数字")
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu",
                    help="默认 cpu（开箱即用）；--device cuda 需宿主 cuFFT 正常，"
                         "auto 仅在 CUDA 设备数>0 时用 GPU")
    ap.add_argument("--batch-windows", dest="batch_windows", type=int, default=8,
                    help="同时 rollout 的窗口数；批内各窗独立，仅用于加速 CPU/GPU 前向")
    ap.add_argument("--json-out", dest="json_out", default="",
                    help="可选：把本次评测汇总写成 JSON")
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

    if not cfg.get("from_state"):
        print("只支持 --from-state 生成的数据集")
        return 1
    key = (f"win_{os.path.basename(cfg['from_state']).replace('.npz', '')}"
           f"_ntr{cfg['n_train']}_nte{cfg['n_test']}_sv{cfg['n_save']}"
           f"_fs{cfg['frame_stride']}_gap{cfg['win_gap']}_bi{cfg['burn_in']}.npz")
    path = cfg.get("data_cache") or os.path.join(HERE, "data", key)
    if not os.path.isabs(path):
        path = os.path.join(HERE, "data", path) if not os.path.exists(path) else path
    if not os.path.exists(path):
        print(f"缓存不存在：{path}")
        return 1
    d = np.load(path)
    tr, te = d["tr"], d["te"]
    kmax = int(cfg["N"]) // 2
    lo, hi = max(2 * a.kf, 2), max(2 * a.kf + 1, min(int(0.8 * a.knu), kmax))

    # ---- 测试窗索引：--test-subset（能量匹配子集）优先于 --eval-windows
    if a.test_subset:
        with open(a.test_subset, encoding="utf-8") as fh:
            sub = np.asarray(json.load(fh)["indices"], dtype=int)
        sub = sub[(sub >= 0) & (sub < te.shape[0])]
        idx = sub[:a.eval_windows] if a.eval_windows > 0 else sub
    else:
        idx = np.arange(te.shape[0] if a.eval_windows <= 0
                        else min(a.eval_windows, te.shape[0]))

    def calc_ref(win_indices):
        ek_a = np.zeros(kmax + 1)
        pz_a = np.zeros(kmax + 1)
        n_w = 0
        with torch.no_grad():
            for i in win_indices:
                x = torch.from_numpy(te[i] / scale).to(dev).unsqueeze(1)
                ek_a += radial_spectrum_t(x).mean(0).cpu().numpy()[:kmax + 1]
                pz_a += radial_flux_t(x).mean(0).cpu().numpy()[:kmax + 1]
                n_w += 1
        return ek_a / max(n_w, 1), pz_a / max(n_w, 1)

    # ---- 参考统计：优先用标定 JSON 的曲线数组；否则从缓存真值帧直接算。
    #      给了 --test-subset 时，主参考 = 同子集的真值统计；同时保留全 80 窗参考
    #      以便和原报告口径对照（模型 rollout 本身只跑子集）。
    refs = {}
    if a.ref_calib:
        ref = json.load(open(a.ref_calib, encoding="utf-8"))
        ek_ref = np.asarray(ref["Ek"], dtype=np.float64)[:kmax + 1]
        pz_ref = np.asarray(ref["Pi_Z"], dtype=np.float64)[:kmax + 1]
        refs["primary"] = (ek_ref, pz_ref, os.path.basename(a.ref_calib))
    elif a.test_subset:
        # 全 80 窗参考（train+test，同原口径）——仅用于辅助对照
        ek_f = np.zeros(kmax + 1)
        pz_f = np.zeros(kmax + 1)
        n_f = 0
        with torch.no_grad():
            for seq in (tr, te):
                for i in range(seq.shape[0]):
                    x = torch.from_numpy(seq[i] / scale).to(dev).unsqueeze(1)
                    ek_f += radial_spectrum_t(x).mean(0).cpu().numpy()[:kmax + 1]
                    pz_f += radial_flux_t(x).mean(0).cpu().numpy()[:kmax + 1]
                    n_f += 1
        refs["full"] = (ek_f / n_f, pz_f / n_f, f"全 80 窗真值")
        ek_s, pz_s = calc_ref(idx)
        refs["primary"] = (ek_s, pz_s, f"匹配子集 {len(idx)} 窗真值")
        src = refs["primary"][2]
        e_phys = float(np.sum(ek_s[1:kmax])) * scale ** 2
        print(f"      匹配子集参考谱自检：E={e_phys:.4f}")
    else:
        ek_ref, pz_ref = calc_ref(np.arange(te.shape[0]))
        # 原口径是 train+test 共 80 窗；单算 te 的行为仅作 --test-subset 时用，
        # 这里保持原 eval_free 语义：tr+te 都进参考。
        ek_t = np.zeros(kmax + 1)
        pz_t = np.zeros(kmax + 1)
        n_t = 0
        with torch.no_grad():
            for i in range(tr.shape[0]):
                x = torch.from_numpy(tr[i] / scale).to(dev).unsqueeze(1)
                ek_t += radial_spectrum_t(x).mean(0).cpu().numpy()[:kmax + 1]
                pz_t += radial_flux_t(x).mean(0).cpu().numpy()[:kmax + 1]
                n_t += 1
        n_win = tr.shape[0] + te.shape[0]
        ek_ref = (ek_t + ek_ref * te.shape[0]) / n_win
        pz_ref = (pz_t + pz_ref * te.shape[0]) / n_win
        refs["primary"] = (ek_ref, pz_ref, f"缓存真值帧（{n_win} 窗）")
        src = refs["primary"][2]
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

    if cfg.get("arch", "fno") == "cnn":
        model = CNN2d(width=cfg.get("width", 32)).to(dev)
    else:
        model = FNO2d(modes=cfg["modes"], width=cfg["width"], n_layers=4).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    n_burn = int(a.free_steps * a.burn_frac)
    ek_acc = np.zeros(kmax + 1)
    pz_acc = np.zeros(kmax + 1)
    n_ok, n_blow = 0, 0
    t0 = time.time()
    bw = max(1, int(a.batch_windows))
    for s0 in range(0, len(idx), bw):
        chunk = list(idx[s0:s0 + bw])
        B = len(chunk)
        # [B,1,N,N]；FNO2d 逐样本独立，批处理只影响速度不影响结果
        f = torch.from_numpy(
            np.stack([te[i, :1] for i in chunk], axis=0) / scale).to(dev)
        se_all = np.zeros((B, kmax + 1))
        sp_all = np.zeros((B, kmax + 1))
        m_all = np.zeros(B, dtype=int)
        blew = np.zeros(B, dtype=bool)
        pos = np.arange(B)
        with torch.no_grad():
            for t in range(a.free_steps):
                if pos.size == 0:
                    break
                f2 = model(f)
                finite = torch.isfinite(f2).flatten(1).all(1)
                amax = f2.abs().flatten(1).max(1).values
                ok = finite & (amax <= a.stable_max)
                ok_np = ok.cpu().numpy()
                if not bool(ok_np.all()):
                    blew[pos[~ok_np]] = True
                    pos = pos[ok_np]
                    f2 = f2[ok_np]
                    if pos.size == 0:
                        break
                f = f2
                if t >= n_burn:
                    se_all[pos] += radial_spectrum_t(f).cpu().numpy()[:, :kmax + 1]
                    sp_all[pos] += radial_flux_t(f).cpu().numpy()[:, :kmax + 1]
                    m_all[pos] += 1
        for r in range(B):
            if blew[r] or m_all[r] == 0:
                n_blow += 1
                continue
            ek_acc += se_all[r] / m_all[r]
            pz_acc += sp_all[r] / m_all[r]
            n_ok += 1
        print(f"      [rollout] {min(s0 + bw, len(idx))}/{len(idx)} 窗 "
              f"存活 {n_ok}  已用 {time.time()-t0:.0f}s", flush=True)

    if n_ok == 0:
        print(f"{os.path.basename(os.path.dirname(a.model)):<20} "
              f"{a.tag:<10} **全部窗口发散或被守卫拦下** —— 无法自由推演")
        return 1

    ek, pz = ek_acc / n_ok, pz_acc / n_ok
    band = slice(lo, hi + 1)

    def score(r_ek, r_pz):
        valid = (r_ek[band] > 1e-8 * r_ek.max()) & (ek[band] > 0)
        m4 = float(np.mean(np.abs(np.log(ek[band][valid]) - np.log(r_ek[band][valid])))) \
            if valid.any() else float("nan")
        denom = float(np.sqrt(np.mean(r_pz[band] ** 2)))
        m5 = float(np.mean(np.abs(pz[band] - r_pz[band])) / max(denom, 1e-30))
        return m4, m5

    name = os.path.basename(os.path.dirname(a.model))
    r_ek, r_pz, label = refs.pop("primary")
    m4, m5 = score(r_ek, r_pz)
    print(f"{name:<20} {a.tag:<10} {a.free_steps}步×{n_ok}/{len(idx)}窗"
          f"（发散 {n_blow}） k∈[{lo},{hi}]  参考={label}  "
          f"**M4_free={m4:.4f}  M5_free={m5:.4f}**  {time.time() - t0:.0f}s")
    for key, (r_ek, r_pz, label) in refs.items():
        if key == "full":
            m4f, m5f = score(r_ek, r_pz)
            print(f"     [辅助] 参考={label}  **M4_free={m4f:.4f}  M5_free={m5f:.4f}**")
    if a.json_out:
        m4f = m5f = None
        if "full" in refs:
            m4f, m5f = score(refs["full"][0], refs["full"][1])
        rec = {
            "model": a.model, "name": name, "tag": a.tag,
            "free_steps": a.free_steps, "n_windows": int(len(idx)),
            "n_surviving": int(n_ok), "n_blown": int(n_blow),
            "survival_fraction": float(n_ok / max(len(idx), 1)),
            "band": [lo, hi], "reference": label,
            "M4_free": m4, "M5_free": m5,
            "M4_free_fullref": m4f, "M5_free_fullref": m5f,
            "test_subset": a.test_subset,
            "elapsed_s": round(time.time() - t0, 1),
        }
        os.makedirs(os.path.dirname(os.path.abspath(a.json_out)), exist_ok=True)
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
