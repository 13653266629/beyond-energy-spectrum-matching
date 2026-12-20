"""零成本探针：模型的一步，等效于真值走几帧？

假设（待验）
------------
统计口径的 PF 学到的是「快速搅动 + 总能量几乎不动」——优化器选了最省事的达成方式：**跨大一步**。
若成立，则模型的时间尺度应当**整体被压缩**：模型走 1 步 ≈ 真值走 k 步（k>1）。

怎么零成本验证
--------------
不改任何训练、不跑求解器。**只读真值数据**，算两条曲线：

  ① 步长曲线  S(Δ) = mean|f_{t+Δ} − f_t| / mean|f_t|   （Δ = 1..8 帧）
  ② 时间自相关 rho(Δ)                                   （Δ = 1..16 帧，按窗口分组）

然后把模型的两个读数（步长÷真值、rho(8)）"反查"到真值的 Δ 轴上：

  · 模型步长 4.4x 真值（Δ=1）→ 真值要到 Δ = ? 才有同样的步长？
  · 模型 rho(8) = −0.23      → 真值要到 Δ = ? 才掉到 −0.23？

**两个估计若给出同一个 k，则"模型跑快 k 倍"这个解释就同时被两条独立证据支持。**
若两者给出的 k 差很远，说明不是单纯的"跑快"，需要另找机制。

用法
----
  python probe_timescale.py --arms _pfs_wf0.3 _pfs_T2 _axb_spec_0
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DATA = os.path.join(HERE, "data",
                    "win_state_R1_N256_ntr40_nte40_sv51_fs20_gap12650_bi10000.npz")


def load_scale(arm: str) -> float:
    ck = torch.load(os.path.join(HERE, "experiments", arm, "model.pt"),
                    map_location="cpu", weights_only=False)
    return float(ck["scale"])


def step_curve(te: np.ndarray, scale: float, max_lag: int) -> dict:
    """真值步长曲线：S(Δ) = mean|f_{t+Δ}-f_t| / mean|f_t|，对 (窗, t) 平均。"""
    out = {}
    n_win = te.shape[0]
    for d in range(1, max_lag + 1):
        num, den = 0.0, 0.0
        for i in range(n_win):
            x = torch.from_numpy(te[i] / scale)          # [T, N, N]
            T = x.shape[0]
            if T - d <= 0:
                continue
            f0 = x[:T - d]
            f1 = x[d:]
            num += float((f1 - f0).abs().mean()) * (T - d)
            den += float(f0.abs().mean()) * (T - d)
        out[d] = num / max(den, 1e-30)
    return out


def rho_curve(te: np.ndarray, scale: float, max_lag: int) -> dict:
    """真值 rho(Δ)。**按窗口分组**，绝不首尾相接。"""
    out = {}
    n_win = te.shape[0]
    xs_all = []
    for i in range(n_win):
        x = torch.from_numpy(te[i] / scale)
        xs_all.append([a.flatten() - a.flatten().mean() for a in x])
    for d in range(0, max_lag + 1):
        num, den = 0.0, 0.0
        for xs in xs_all:
            for t in range(len(xs) - d):
                a, b = xs[t], xs[t + d]
                num += float((a * b).sum())
                den += float(a.norm() * b.norm()) + 1e-30
        out[d] = num / max(den, 1e-30)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True,
                    help="取第一个臂的 scale；其余只用来在图上标出模型读数")
    ap.add_argument("--json", type=str, default="logs/grid_frontier.json",
                    help="模型读数（step / rho8）来源")
    ap.add_argument("--max-lag", dest="max_lag", type=int, default=16)
    a = ap.parse_args()

    scale = load_scale(a.arms[0])
    te = np.load(DATA)["te"]
    print(f"真值窗口 {te.shape}（每帧 = 20 求解器步）· scale = {scale:.6g}")
    print()

    S = step_curve(te, scale, 8)
    R = rho_curve(te, scale, a.max_lag)

    print("=== 真值自己的两条曲线（Δ 以「帧」为单位；1 帧 = 20 求解器步）===")
    print(f"{'Δ(帧)':>6}{'≈求解器步':>12}{'S(Δ) 步长':>14}{'ρ(Δ)':>10}")
    print("-" * 44)
    for d in range(1, a.max_lag + 1):
        s = f"{S[d]:.5f}" if d <= 8 else "—"
        print(f"{d:>6}{d * 20:>12}{s:>14}{R[d]:>10.3f}")
    print()

    # 反查：模型读数落在真值的哪个 Δ 上
    rows = json.load(open(a.json, encoding="utf-8"))
    by = {r["arm"]: r for r in rows}
    tr_step = next(r["step"] for r in rows if r["arm"] == "[真值·相邻帧]")
    ref = next(r for r in rows if r["arm"] == "[真值·相邻帧]")

    print("=== 反查：模型的一步，等效于真值走几帧？===")
    print(f"{'臂':<22}{'步长÷真值':>11}{'ρ(8)':>9}{'k_步长':>10}{'k_ρ':>10}{'一致?':>9}")
    print("-" * 74)
    for arm in a.arms:
        r = by.get(arm)
        if r is None or r.get("step") is None:
            print(f"{arm:<22}{'（无读数）':>11}")
            continue
        ratio = r["step"] / tr_step
        rho8 = r["rho8"]
        # k_步长：真值步长曲线里最接近 ratio 倍的 Δ（用 Δ=1 为基准归一）
        target = S[1] * ratio
        k_s = min(S, key=lambda d: abs(S[d] - target))
        # k_ρ：真值 ρ 曲线里最接近模型 ρ(8) 的 Δ
        k_r = min(R, key=lambda d: abs(R[d] - rho8))
        agree = "✅" if abs(k_s - k_r) <= 2 else "⚠ 差得远"
        print(f"{arm:<22}{ratio:>11.2f}{rho8:>9.3f}{k_s:>10}{k_r:>10}{agree:>9}")
    print("-" * 74)
    print("k = 模型一步在真值时间轴上的等效帧数。两个 k 若接近 ⇒ 支持「模型跑快 k 倍」。")
    print("⚠️ 若两个 k 差得远，或 k 接近 1，则「跨大一步」不是根因，别再往帧距上花钱。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
