"""时间维诊断：自由推演的**去相关速度** vs 真值。

为什么必须做
------------
M1–M5 全是**瞬时空间量**（能谱、通量、L2），**没有一个测时间相关性**。
统计口径 PF 只约束"访问到的状态的边缘统计"，对"状态之间怎么连"完全不管。
于是存在一类指标看不见的退化解：**每步跨得太大**——落点仍是统计典型态，但时间结构已经错。

`diag_free_activity.py` 已经看到苗头：统计口径的两个臂 step_rel = 0.22/0.30，
而基准与轨迹 PF 只有 0.034/0.025（真值一个帧距 = 0.055）。
**过活跃本身不等于错**——它与真值的差要落到时间相关函数上才算数。本脚本测的就是它。

测什么
------
场的时间自相关（对空间做内积、再对时间/窗口取平均）：
    ρ(Δ) = ⟨ f_t · f_{t+Δ} ⟩ / ( ‖f_t‖ · ‖f_{t+Δ}‖ )   （>0.5 视为仍相关）
模型的一步 = 一个帧距（frame_stride=20 步），**与真值的相邻帧同物理时间**，可直接比。

判读
----
- 若模型的 ρ(Δ) 掉得比真值**快得多** → 时间结构错（"空间对、时间错"），必须写进限制；
- 若与真值同量级 → 过活跃只是步长大，时间统计仍对，问题降级。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from models import FNO2d                                        # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _rho(windows: list[list[torch.Tensor]], max_lag: int) -> list[float]:
    """windows: **每个窗口一个帧列表**；返回 ρ(Δ) for Δ=0..max_lag。

    ⚠️ **必须按窗口分开算，绝不能把窗口首尾相接。**
    第一版就是接成一个长列表的，后果是跨窗口的"假配对"混进统计——
    Δ 越大占比越高（51 帧/窗时 Δ=8 就有约 12%），把 ρ 系统性拉低。
    更阴的是这个偏差**对真值和模型不对称**：真值每窗 51 帧、模型每窗 150 帧，
    于是真值被压低得更多 → 会**高估模型的时间保真度**。
    （估计量用"比之和"而非"比的平均"，与 train.py 的 compute_ref_rho / rollout_rho 一致。）
    """
    out = []
    for d in range(max_lag + 1):
        num, den = 0.0, 0.0
        for seq in windows:
            if len(seq) - d <= 0:
                continue
            xs = []
            for f in seq:
                a = f.flatten()
                xs.append(a - a.mean())
            for t in range(len(xs) - d):
                a, b = xs[t], xs[t + d]
                num += float((a * b).sum())
                den += float(a.norm() * b.norm()) + 1e-30
        out.append(num / max(den, 1e-30))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--free-steps", dest="free_steps", type=int, default=200)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--max-lag", dest="max_lag", type=int, default=8)
    ap.add_argument("--guard", type=float, default=100.0)
    a = ap.parse_args()

    ck0 = torch.load(os.path.join(HERE, "experiments", a.arms[0], "model.pt"),
                     map_location="cpu", weights_only=False)
    c0 = ck0["config"]
    key = (f"win_{os.path.basename(c0['from_state']).replace('.npz', '')}"
           f"_ntr{c0['n_train']}_nte{c0['n_test']}_sv{c0['n_save']}"
           f"_fs{c0['frame_stride']}_gap{c0['win_gap']}_bi{c0['burn_in']}.npz")
    te = np.load(os.path.join(HERE, "data", key))["te"]
    scale = float(ck0["scale"])

    print("=" * 92)
    print("时间维诊断：自由推演的去相关速度（模型一步 = 一个帧距 = 20 求解器步）")
    print("=" * 92)
    print(f"{'模型':<26}{'mean|f|':>10}{'std(f)':>10}   ρ(Δ) for Δ=0.." + str(a.max_lag))
    print("-" * 92)

    # ---- 真值：直接对缓存帧算（帧距 = 20 步，与模型一步同物理时间）
    tr_win = []
    for i in range(min(a.windows, te.shape[0])):
        x = torch.from_numpy(te[i] / scale).to(DEV).unsqueeze(1)   # [T,1,N,N]
        tr_win.append([x[t:t + 1] for t in range(min(a.free_steps, x.shape[0]))])
    allx = torch.cat([f for w in tr_win for f in w])
    r = _rho(tr_win, a.max_lag)
    print(f"{'[真值 · 相邻帧]':<26}{float(allx.abs().mean()):>10.4f}{float(allx.std()):>10.4f}   "
          + "  ".join(f"{v:+.3f}" for v in r))

    # ---- 模型
    for arm in a.arms:
        ck = torch.load(os.path.join(HERE, "experiments", arm, "model.pt"),
                        map_location=DEV, weights_only=False)
        cfg = ck["config"]
        model = FNO2d(modes=cfg["modes"], width=cfg["width"], n_layers=4).to(DEV)
        model.load_state_dict(ck["model"])
        model.eval()
        sc = float(ck["scale"])
        m_win = []
        for i in range(min(a.windows, te.shape[0])):
            f = torch.from_numpy(te[i:i + 1, :1] / sc).to(DEV)
            blew = False
            seq = []
            with torch.no_grad():
                for t in range(a.free_steps):
                    f = model(f)
                    if not bool(torch.isfinite(f).all()) or float(f.abs().max()) > a.guard:
                        blew = True
                        break
                    seq.append(f)
            if blew or len(seq) < 4:
                continue
            # 丢掉前 1/4，避免初始瞬态
            m_win.append(seq[len(seq) // 4:])
        if sum(len(w) for w in m_win) < a.max_lag + 2:
            print(f"{arm:<26}{'—':>10}{'—':>10}   全部发散/样本不足")
            continue
        allf = torch.cat([f for w in m_win for f in w])
        r = _rho(m_win, a.max_lag)
        print(f"{arm:<26}{float(allf.abs().mean()):>10.4f}{float(allf.std()):>10.4f}   "
              + "  ".join(f"{v:+.3f}" for v in r))

    print("-" * 92)
    print("判读：ρ(Δ) 从 1 掉到 0.5 所需的 Δ 就是**去相关时间**。")
    print("      模型若明显比真值掉得快 → 「空间对、时间错」，必须写进限制。")
    print(f"      注意 max_lag={a.max_lag} 只覆盖 {a.max_lag * 20} 步；真值慢涨落是 10 万步量级，本脚本看不到它。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
