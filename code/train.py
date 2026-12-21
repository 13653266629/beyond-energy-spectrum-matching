"""M0.5 / M2 · 训练 → 自回归推演 → 五指标评测 的最小可跑闭环。

这一步是 M0 里唯一需要 GPU 的部分，torch 装好之后才谈得上"完成"。
它要回答的问题只有一个：**流水线通不通**。真正的科学结论属于 M2/M4。

与方案的一个偏差（必须写明）
--------------------------
方案第 2 节把"模型训练"列入 M0 范围外。但 M0.5 的验收标准写的是
"训练一个最小 FNO（20 epoch）"，两者矛盾。这里按 M0.5 的验收标准执行，
规模压到最小（N=64），目的在于打通链路，而不是产出结论。

**约束轴（--conserve）**：同一网络、不同推理期约束，共五档 ——
  none / global_e / global_z / global_ez / band_e。
  前四档是"全局总量"约束（后处理投影），**band_e 是"谱约束"**（逐波数把 E(k) 投回初值）。
  全局 vs 谱这一对，正是论文"状态 vs 过程"那条区分在约束设计里的对应物。
  推演后会自动算 **Kendall τ**（E(k) 偏差与 Π(k) 偏差的排序一致性）——这是 H1/H3 的直接判据。

  注意它的粗糙之处：训练数据带 ν=1e-3，真值的 E 本身会缓慢衰减，
  而投影强行要求 E 完全不变 —— 这是一个**故意不完美的约束**，
  恰好代表了"只盯住全局总量"这类方法的典型做法。结论要按此解读。

用法
----
  python train.py --N 64 --epochs 40
  python train.py --N 64 --epochs 40 --conserve none,global_e   # 只跑其中两档
  # 默认 --conserve all 会跑全部五档并给出 Kendall τ 排序一致性
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import metrics as M                       # noqa: E402
from models import FNO2d, CNN2d             # noqa: E402
from solver2d import SolverConfig, SpectralNS2D, generate_trajectory  # noqa: E402

import torch                              # noqa: E402
import torch.nn.functional as F           # noqa: E402


def augment_isotropic(seq: np.ndarray) -> np.ndarray:
    """旋转 90°×k 与镜像，共 8 倍增广。

    在周期方域上的各向同性湍流里，旋转与镜像都是方程的**严格对称**：
    它们不改变 E、Z，也不改变能谱与谱通量，只是把同一物理换个朝向。
    因此这是零成本的合法增广——比调超参划算得多。
    """
    out = []
    for k in range(4):
        r = np.rot90(seq, k, axes=(-2, -1))
        out.append(r)
        out.append(np.flip(r, axis=-1))
    return np.concatenate(out, axis=0).copy()


def gather_batch(seq: np.ndarray, ws: np.ndarray, js: np.ndarray, transform: int,
                 dev: str, scale: float) -> torch.Tensor:
    """按 (窗口号, 帧号) 索引取一小批，做各向同性变换，规范化后送到设备。

    **为什么必须这样取批，而不是先把整份数据搬上 GPU：**
    原实现是 `tr[:, :-1].to(dev)` —— 那在 N=64 上没事，但 M1 的数据集是
    256² × 51 帧 × 40 窗 = 2.1 GB；开增广再 ×8 就是 **17 GB**，内存和显存都会炸。
    现在数据全程以 float32 numpy 留在内存里，每个 batch 只复制 B×256²（2 MB）上设备。

    transform 取 0..7：4 个旋转 × 2 个镜像。各向同性下是严格对称，**不改变 E 与 Z**，
    所以是零成本的合法增广。同一样本的 x 与 y 必须用**同一个** transform，否则标签就错了。
    """
    blk = np.ascontiguousarray(seq[ws, js])            # [B, N, N]
    t = torch.from_numpy(blk).unsqueeze(1)             # [B, 1, N, N]
    if transform:
        if transform & 4:
            t = torch.flip(t, dims=[-1])
        k = transform & 3
        if k:
            t = torch.rot90(t, k, dims=[-2, -1])
    return (t / scale).to(dev, non_blocking=True)


def rollout_loss(model: FNO2d, x0: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """pushforward：展开 pf_k 步，逐步累加损失。

    注意：这里**不能**加 @torch.no_grad()（曾经顺手从 rollout 复制过来导致
    "does not require grad" 报错）——它必须保留计算图才能反传。
    """
    f = x0
    tot = 0.0
    for k in range(targets.shape[1]):
        f = model(f)
        tot = tot + F.mse_loss(f, targets[:, k])
    return tot / targets.shape[1]


@torch.no_grad()
def compute_ref_rho(tr: np.ndarray, dev: str, scale: float, max_lag: int = 6,
                    chunk: int = 4, cache: str = "") -> torch.Tensor:
    """真值的时间自相关 ρ(Δ)，Δ = 0..max_lag，返回 [max_lag+1]。落盘缓存。

    口径（与 diag_free_temporal.py 完全一致）：对空间先去均值，再做内积并除以两端范数，
    最后对 (窗口, t) 取平均。**一帧 = frame_stride 个求解器步；模型的一步也是同一长度，
    所以两个 ρ 可以直接比。**

    为什么要它：M1–M5 全是瞬时空间量，**没有一条约束时间**。实测统计口径的 PF
    会把步长顶到真值的 4–7 倍、时间自相关快一个量级（甚至在 Δ≈4 过零转负）。
    这一项就是用来把时间维拉进目标的。
    """
    if cache and os.path.exists(cache):
        return torch.from_numpy(np.load(cache)["rho"]).to(dev)
    nB, nT = tr.shape[0], tr.shape[1]
    num = np.zeros(max_lag + 1)
    den = np.zeros(max_lag + 1)
    with torch.no_grad():
        for s in range(0, nB, chunk):
            blk = np.ascontiguousarray(tr[s:s + chunk])
            x = torch.from_numpy(blk).to(dev) / scale            # [b, nT, N, N]
            b, nT_ = x.shape[0], x.shape[1]
            xf = x.reshape(b * nT_, -1)
            xf = xf - xf.mean(1, keepdim=True)                   # 空间去均值
            nrm = xf.norm(dim=1).reshape(b, nT_)
            xr = xf.reshape(b, nT_, -1)
            for d in range(max_lag + 1):
                if nT_ - d <= 0:
                    continue
                a = xr[:, :nT_ - d]
                c = xr[:, d:]
                num[d] += float((a * c).sum(dim=2).sum())
                den[d] += float((nrm[:, :nT_ - d] * nrm[:, d:]).sum())
    rho = (num / np.maximum(den, 1e-30)).astype(np.float32)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, rho=rho)
    return torch.from_numpy(rho).to(dev)


def rollout_rho(frames: list[torch.Tensor], max_lag: int) -> torch.Tensor:
    """从自由展开的帧序列算模型自己的 ρ(Δ)，[max_lag+1]。**必须保留计算图。**

    与 compute_ref_rho 同一口径。frames 含初值（长度为 K+1）。
    注意：**不能加 @torch.no_grad()** —— 这一项要能回传，否则就是"值对、梯度零"。
    """
    flat = [f.reshape(f.shape[0], -1) for f in frames]
    flat = [f - f.mean(1, keepdim=True) for f in flat]
    nrm = [f.norm(dim=1) for f in flat]
    K1 = len(flat)
    out = []
    for d in range(max_lag + 1):
        if K1 - d <= 0:
            out.append(torch.zeros((), device=frames[0].device))
            continue
        num = 0.0
        den = 0.0
        for t in range(K1 - d):
            num = num + (flat[t] * flat[t + d]).sum(dim=1)
            den = den + nrm[t] * nrm[t + d] + 1e-30
        out.append(((num / den).mean()) / (K1 - d))
    return torch.stack(out)


def rollout_step(frames: list[torch.Tensor]) -> torch.Tensor:
    """展开序列的**平均相邻帧相对变化**（可微，标量）。

    与 `compute_ref_step` / `diag_free_activity.py` 同口径：单帧变化 =
    `|f_{t+1}−f_t|.mean() / |f_t|.mean()`，再对 t 与 batch 取平均。R1 真值 ≈ 0.0746。

    **它是 ρ(Δ) 的补充，不是替代**——两者堵的是两个不同的出口：
      · 单加 `w_time`：ρ→1 的最省事满足是「场不动」，实测步长被压到 **0.16×（冻结）**；
      · 单加 `w_flux`：优化器跨大一步，实测步长 **4.4×、ρ 过零转负**；
      · **本项是唯一一个把「不动」与「乱抖」同时罚的标量**（因为它未归一化）。

    ⚠️ **本项自己的退化解**：可以让场做**小幅随机游走**——步长对、但方向无记忆（ρ 快速衰减）。
      所以**必须与 `w_time` 配对**，不能单独用。

    ⚠️ 不能加 @torch.no_grad()。
    """
    tot = None
    for k in range(len(frames) - 1):
        a, b = frames[k], frames[k + 1]
        rel = (b - a).abs().mean(dim=(1, 2, 3)) / (a.abs().mean(dim=(1, 2, 3)) + 1e-30)
        tot = rel if tot is None else tot + rel
    return (tot / (len(frames) - 1)).mean()


def rollout_flat(frames: list[torch.Tensor]) -> torch.Tensor:
    """展开序列的**平均平坦度**（可微）：`F = ⟨(ω−⟨ω⟩)⁴⟩ / ⟨(ω−⟨ω⟩)²⟩²`。

    真值 R1 实测 **7.80**（tr+te 全帧口径；同口径「后半帧」为 8.25）；高斯场恰为 3。
    ⚠️ 旧文档里的 6.31 是「只取 10 窗」的低估，已更正。**M1–M5 全部看不见它**（都是二阶/L2 量）。
    实测：轨迹口径的 PF 保住间歇性（6.47/6.97），统计口径一致做坏它（1.95–5.39）。

    ⚠️ **本项的退化解与"冻结盆地"是共存的**：冻结场的 F 就等于真值帧的 F，所以
    **单加这一项拦不住冻结**。要拦冻结必须靠**拉长 ρ 的滞后**（真值 ρ(8)=0.878 太接近 1，
    lag≤6 时"冻结"只被罚 (1−0.918)²≈0.007）。**两项必须配对使用。**

    ⚠️ 不能加 @torch.no_grad()。
    """
    vals = []
    for f in frames:
        x = f.reshape(f.shape[0], -1)
        x = x - x.mean(dim=1, keepdim=True)
        m2 = (x ** 2).mean(dim=1)
        m4 = (x ** 4).mean(dim=1)
        # 先乘再 clamp：`m2.clamp_min(1e-30)**2` 会在 float32 下溢成 0（1e-60 < 1.18e-38）
        vals.append(m4 / (m2 * m2).clamp_min(1e-30))
    return torch.stack(vals).mean()


@torch.no_grad()
def compute_ref_flat(tr: np.ndarray, dev: str, scale: float,
                     chunk: int = 8, cache: str = "") -> torch.Tensor:
    """真值的平均平坦度（标量）。只在 tr 上算（不用 te，避免泄漏），落盘缓存。"""
    if cache and os.path.exists(cache):
        return torch.tensor(float(np.load(cache)["flat"]), device=dev)
    vals = []
    with torch.no_grad():
        for s in range(0, tr.shape[0], chunk):
            blk = np.ascontiguousarray(tr[s:s + chunk])
            x = torch.from_numpy(blk).to(dev) / scale          # [b, nT, N, N]
            x = x.reshape(-1, x.shape[-2] * x.shape[-1])
            x = x - x.mean(dim=1, keepdim=True)
            m2 = (x ** 2).mean(dim=1)
            m4 = (x ** 4).mean(dim=1)
            vals.append(m4 / (m2 * m2).clamp_min(1e-30))
    flat = float(torch.cat(vals).mean())
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, flat=flat)
    return torch.tensor(flat, device=dev)


@torch.no_grad()
def compute_ref_step(tr: np.ndarray, dev: str, scale: float,
                     cache: str = "") -> torch.Tensor:
    """真值的**相邻帧相对变化**（一阶时间统计的绝对幅度），标量。

    口径与 `truth_ref` / `diag_free_activity.py` **逐式一致**：对每个窗口的每一对相邻帧算
    `|f_{t+1}−f_t|.mean() / |f_t|.mean()`，再对全部取值取平均。R1 实测 ≈ **0.0746**（帧距 20 步）。
    只用 tr（不用 te，避免泄漏），落盘缓存。

    **为什么单独要它**：`ρ(Δ)` 是**归一化**相关，而 `ρ=1` 的最省事满足方式是「场不动」
    （这正是 ⑨/⑩ 实测到的冻结盆地）。步长是**未归一化**的一阶时间统计：
    **冻结把它压到 0，抖动把它顶到真值的 4–7 倍。**
    **⇒ ρ 管「多步记忆」，步长管「一步幅度」，两者互补，缺一不可。**
    """
    if cache and os.path.exists(cache):
        return torch.tensor(float(np.load(cache)["step"]), device=dev)
    vals = []
    with torch.no_grad():
        for i in range(tr.shape[0]):
            x = torch.from_numpy(np.ascontiguousarray(tr[i])).to(dev) / scale   # [T, N, N]
            for t in range(x.shape[0] - 1):
                a, b = x[t], x[t + 1]
                vals.append(float((b - a).abs().mean()) / (float(a.abs().mean()) + 1e-30))
    step = float(np.mean(vals))
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, step=step)
    return torch.tensor(step, device=dev)


def stat_rollout_loss(model: FNO2d, x0: torch.Tensor, ref_spec: torch.Tensor,
                      ref_flux: torch.Tensor, K: int, lo: int, hi: int,
                      w_flux: float = 1.0, w_mse: float = 0.0,
                      targets: torch.Tensor | None = None,
                      ref_rho: torch.Tensor | None = None, w_time: float = 0.0,
                      rho_lag: int = 6,
                      ref_flat: torch.Tensor | None = None,
                      w_flat: float = 0.0,
                      ref_step: torch.Tensor | None = None,
                      w_step: float = 0.0) -> torch.Tensor:
    """**统计口径**的 pushforward：只要求自由展开 K 步后的**时间平均统计**落在真值上。

    与 rollout_loss（轨迹 MSE）的根本区别：
      · rollout_loss 要求模型**逐步贴住真值**。在混沌系统里，K 一大就退化成
        "输出条件均值"——这一点已被实测证实：K=20 的自由推演反而恶化 +119.8%。
      · 本函数**不比较轨迹**。模型可以走出任何一条与真值无关的轨迹，
        只要它的 E(k) 与 Π_Z(k) 时间平均落在同一套统计上。

    **为什么这是唯一可能碰到 Π(k) 的一条路**：前三条轴（约束位置 / 单步辅助损失 /
    轨迹 PF）都只盯"某个具体的场或某个瞬时统计"，而本函数把**评测指标本身**
    当成训练目标。所以它是分离命题的**存在性检验**：
      · 若连它都买不到 Π(k) → 分离非常硬；
      · 若能买到 → 说明分离是"目标设计问题"，同样重要。

    ⚠️ **它是"给主队主场"的检验**：lo/hi 刻意取与 eval_free 相同的波段
    （eval_free: lo=max(2·kf,2)，hi=max(2·kf+1, min(0.8·k_ν, kmax))）。
    这是有意的——**把最好的条件给它，看它能不能做到。**

    ⚠️ 不能加 @torch.no_grad()（必须保留图）。改这一项后**必须跑
    test_instrument_consistency.py 的梯度测试**（"值对、梯度零"类错误只有它能抓）。
    """
    f = x0
    frames = [x0]
    acc_e = None
    acc_p = None
    tot_mse = 0.0
    for k in range(K):
        f = model(f)
        frames.append(f)
        e = radial_spectrum_t(f)                       # [B, N//2+1]
        acc_e = e if acc_e is None else acc_e + e
        if w_flux > 0:
            p = radial_flux_t(f)
            acc_p = p if acc_p is None else acc_p + p
        if w_mse > 0 and targets is not None:
            tot_mse = tot_mse + F.mse_loss(f, targets[:, k])
    B = acc_e.shape[0]
    loss = spectral_log_loss(acc_e / K, ref_spec.expand(B, -1), lo, hi)
    if w_flux > 0:
        loss = loss + w_flux * flux_dev_loss(acc_p / K, ref_flux.expand(B, -1), lo, hi)
    if w_mse > 0 and targets is not None:
        loss = loss + w_mse * (tot_mse / K)
    # ---- 时间维：模型的 ρ(Δ) 要对齐真值的 ρ(Δ)
    # 这一项是**唯一**约束"状态之间怎么连"的损失；前几项全都只看被访问到的状态的边缘统计。
    if w_time > 0 and ref_rho is not None:
        lag = min(rho_lag, K)
        rho_m = rollout_rho(frames, lag)
        loss = loss + w_time * ((rho_m - ref_rho[:lag + 1]) ** 2).mean()
    # ---- 第四条维度：间歇性（平坦度）
    # 必须与 w_time 配对（见 rollout_flat 的注释：单加这一项拦不住"冻结盆地"）。
    if w_flat > 0 and ref_flat is not None:
        flat_m = rollout_flat(frames)
        loss = loss + w_flat * ((flat_m - ref_flat) ** 2)
    # ---- 一阶时间统计：相邻帧变化的**绝对幅度**（未归一化）
    # 与 w_time 互补：ρ 是归一化量（"不动"天然满足 ρ=1），本项未归一化（冻结→0、抖动→4–7×）。
    # **它是唯一同时罚到"不动"与"乱抖"两个退化解的标量**，但自己有一个"小幅随机游走"的
    # 退化解（步长对、方向无记忆）⇒ **必须与 w_time 配对**。
    if w_step > 0 and ref_step is not None:
        step_m = rollout_step(frames)
        loss = loss + w_step * ((step_m - ref_step) ** 2)
    return loss


@torch.no_grad()
def compute_ref_stats(tr: np.ndarray, dev: str, scale: float,
                      cache: str = "", chunk: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """从**训练数据**算真值的时间平均 E(k) 与 Π_Z(k)，返回各 [1, N//2+1]。

    约定与 eval_free.py 的参考完全对齐：**先对每个窗口的帧取平均，再对窗口取平均**
    ——等价于对全部帧取平均（因为每窗帧数相同）。曾因"除以帧数而非窗数"把参考谱
    压低 51 倍、M4_free 虚高到 5.27，所以这里按同一个口径写。

    ⚠️ **只用 tr，不用 te。** eval_free 的参考取 tr+te（那是评测，用全量真值合理），
    但这里是**训练目标**——把测试帧掺进训练目标就成了泄漏。两者估计的是同一个
    物理量，差异只来自参考态 ~10 万步的慢涨落。
    （实测佐证：R1 上本函数给 E=1.2310，与数据生成日志里"训练段 E=1.2316"一致，
    而训练/测试段整体均值是 1.1644 —— 差的正是那次慢涨落相位。）

    分块计算：radial_flux_t 内部要算 Jacobian + 三次 FFT，一次全上会炸显存。
    默认 chunk=2（窗）≈102 帧/块 —— 实测安全；改大之前先算一下
    chunk×nT 帧的 complex64 FFT 占用（256² 下 1020 帧就是 535 MB，再加
    flux 的中间量会到数 GB）。

    整个计算是确定性的（只依赖数据），故落盘缓存 —— 实测一次约 3 分钟，
    多臂实验里白等不起。
    """
    nB, nT = tr.shape[0], tr.shape[1]
    if cache and os.path.exists(cache):
        d = np.load(cache)
        print(f"      参考统计用缓存 {os.path.basename(cache)}")
        return (torch.from_numpy(d["spec"]).to(dev),
                torch.from_numpy(d["flux"]).to(dev))
    acc_e = None
    acc_p = None
    with torch.no_grad():
        for s in range(0, nB, chunk):
            blk = np.ascontiguousarray(tr[s:s + chunk])
            t = torch.from_numpy(blk).unsqueeze(2).to(dev) / scale   # [b, nT, 1, N, N]
            b = t.shape[0]
            flat = t.reshape(-1, 1, t.shape[-2], t.shape[-1])
            e = radial_spectrum_t(flat)
            p = radial_flux_t(flat)
            e = e.reshape(b, nT, -1).mean(dim=1)                     # 先对帧平均
            p = p.reshape(b, nT, -1).mean(dim=1)
            acc_e = e.sum(0, keepdim=True) if acc_e is None else acc_e + e.sum(0, keepdim=True)
            acc_p = p.sum(0, keepdim=True) if acc_p is None else acc_p + p.sum(0, keepdim=True)
    ref_e, ref_p = acc_e / nB, acc_p / nB
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, spec=ref_e.cpu().numpy(), flux=ref_p.cpu().numpy())
        print(f"      参考统计已缓存 -> {os.path.basename(cache)}")
    return ref_e, ref_p


# --------------------------------------------------------------- 数据

def make_sequences(cfg: SolverConfig, n_traj: int, steps: int, n_save: int,
                   seed0: int, tag: str = "", cache: str = "") -> tuple[np.ndarray, float]:
    """生成 n_traj 条轨迹，每条 n_save 帧。返回 ([n_traj, n_save, N, N], 耗时秒)。

    带磁盘缓存：数据生成是整个流水线里最贵的一步（N=64 一百条约 5 分钟，
    N=256 是它的 40 倍）。缓存后重复实验只付训练成本，这是能否快速迭代的分水岭。
    """
    if cache and os.path.exists(cache):
        d = np.load(cache)
        print(f"    使用缓存 {os.path.basename(cache)}  shape={d['seq'].shape}")
        return d["seq"], 0.0

    out = []
    t0 = time.time()
    for i in range(n_traj):
        c = replace(cfg, seed=seed0 + i)
        traj = generate_trajectory(c, n_steps_total=steps, n_save=n_save, k0=4.0)
        out.append(traj["fields"].astype(np.float32))
        if (i + 1) % max(n_traj // 4, 1) == 0:
            el = time.time() - t0
            print(f"    生成 {tag} {i + 1}/{n_traj}  已用 {el:.0f}s  "
                  f"预计总 {el / (i + 1) * n_traj:.0f}s")
    seq = np.stack(out)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, seq=seq)
        print(f"    已缓存 -> {cache}")
    return seq, (time.time() - t0)


# ------------------------------------------------- 从定常态快照生成数据

def _slow_fluctuation_report(E_arr: np.ndarray, n_train: int, win_gap: int,
                            diag_every: int) -> None:
    """慢涨落自检：采样跨度够不够、训练段与测试段是否同分布。

    这是"评测是否统计可信"的唯一依据，所以**缓存命中时也要跑**（E_series 存在缓存里）。
    曾经有个版本在缓存命中时直接 return，把自检跳过了 —— 结果只能事后手工复算，
    等于把最重要的质量控制放在了缓存之外。
    """
    if E_arr.size < 16:
        print("    E(t) 样本太少，无法判断跨度是否足够。")
        return
    print(f"    E(t)：均值 {E_arr.mean():.4f}  标准差 {E_arr.std():.4f}"
          f"（±{E_arr.std() / E_arr.mean() * 100:.2f}%）"
          f"  范围 [{E_arr.min():.4f}, {E_arr.max():.4f}]")

    # 判据一：前半段 vs 后半段的相关性。
    # 刻意不用"自相关首次过零"——过零点捕到的是**快**涨落（R1 实测约 700 步），
    # 会报出"覆盖了 2.9 个周期"这种虚假的安心感。要防的是**慢**涨落。
    if E_arr.size >= 16:
        x = E_arr - E_arr.mean()

        def _ac(frac: int) -> float:
            lag = max(1, (E_arr.size - 1) // frac)
            a, b = x[:-lag], x[lag:]
            return float(np.dot(a, b) / (np.sqrt(float(np.dot(a, a) * np.dot(b, b))) + 1e-30))

        ac4, ac2 = _ac(4), _ac(2)
        print(f"    慢涨落自相关：滞后 跨度/4 → {ac4:+.2f}；滞后 跨度/2 → {ac2:+.2f}")
        if ac2 > 0.5:
            print("    ⚠️ 前后半段仍高度相关 → 跨度未覆盖一个完整的低频涨落周期。")
        elif abs(ac2) < 0.35:
            print("    ✅ 前后半段已基本去相关 → 采样跨度足够。")
        else:
            print("    △ 前后半段中等相关，跨度勉强够用。")

    # 判据二（更要紧）：训练段与测试段必须同分布。
    # 若两段落在慢涨落的不同相位，模型就在偏冷的状态上训练、偏热的状态上测试，
    # 误差被系统性放大 —— 而这个偏差与"守恒 vs 保真"毫无关系，会污染全部结论。
    cut = int(round(n_train * win_gap / diag_every))
    cut = max(1, min(cut, E_arr.size - 1))
    a, b = E_arr[:cut], E_arr[cut:]
    rel = abs(b.mean() / a.mean() - 1.0) if a.mean() != 0 else float("nan")
    print(f"    训练段 E={a.mean():.4f}±{a.std():.4f}   "
          f"测试段 E={b.mean():.4f}±{b.std():.4f}   均值相对差 {rel * 100:.2f}%")
    if rel < 0.05:
        print("    ✅ 训练段与测试段同分布（均值差 < 5%）。")
    else:
        print(f"    ⚠️ 两段能量均值差 {rel * 100:.1f}%")
        print("    → 这是该系统**固有的慢涨落**造成的相位差（实测相关时间约 10 万步量级：")
        print("      结构函数在大尺度处饱和于 2·Var(E)，是定常过程而非随机漫走）。")
        print("      它**不是系统偏差** —— 换个切分点，失衡大小会完全不同（实测 6 个 20 万步")
        print("      块均值为 1.15/1.29/1.19/1.69/1.30/1.09，测试段恰好覆盖了那次大涨落）。")
        print("      影响：所有模型在同一测试集上比较，**排序不受影响**，但绝对误差会被放大。")
        print("      要求：另跑一次**能量匹配子集**（analyze_split_balance.py → --test-subset）")
        print("      作为稳健性检验，并在论文里如实报告这个相位差。")


def make_windows_from_state(state_path: str, n_train: int, n_test: int, n_save: int,
                            frame_stride: int, win_gap: int, burn_in: int = 0,
                            cache: str = "",
                            ckpt_every: int = 20000) -> tuple[np.ndarray, np.ndarray, float]:
    """从参考态的定常态快照出发，跑一条长轨迹，切成互不重叠的窗口。

    返回 (训练窗口 [n_train, n_save, N, N], 测试窗口 [n_test, n_save, N, N], 耗时)。

    **为什么可以这样切，而不必给 N 个不同初值各自 spin-up：**
    强迫是确定性的（sin(4y)），阻尼与粘性都是耗散的 → 系统有唯一吸引子。
    从任意初值出发最终都收敛到同一个统计定常态。所以"N 个不同初值"给出的
    不过是同一吸引子的 N 段不同时间序列；直接取一条长轨迹的不同时间段
    在统计上等价，而且便宜得多（不是一点点，是 N 倍）。

    **泄漏防护（三条，缺一不可）：**
    ① 窗口不重叠：要求 win_gap > 单窗跨度，不满足直接报错，不静默放过；
    ② 训练窗口在前、测试窗口在后，时间上自然隔开；
    ③ 增广只作用在训练集（由调用方保证 —— 用在测试集会让多个测试样本
       变成同一份数据的副本，人为压低误差棒）。

    **断点续跑（给定 cache 时生效）：**
    - 每个窗口收齐即落盘 `cache.wins/wNNN.npy`（窗口彼此独立，天然可续，不重算）；
    - 每 ckpt_every 步原子写一次求解器状态到 `cache.ckpt.npz`（含 omega_hat、步数、E_series）。
    被中断后以同一 cache 重跑即自动接续。成本教训：2026-09-26 标定因无断点白丢 2.5 h；
    若这里没有断点，早十分钟按暂停就会白丢 2.2 h。
    """
    span = (n_save - 1) * frame_stride
    if win_gap <= span:
        raise SystemExit(
            f"--win-gap({win_gap}) 必须严格大于单窗跨度({span})，"
            f"否则训练与测试窗口会重叠 —— 这是数据泄漏，不允许静默通过")
    n_win = n_train + n_test
    total = (n_win - 1) * win_gap + span
    diag_every = 100
    # 检查点必须落在 diag_every 的整数倍上，否则续跑会在 E_series 里插进重复样本
    ckpt_every = max(diag_every, (ckpt_every // diag_every) * diag_every)

    # ---- 缓存命中：直接返回，但**自检照跑**
    if cache and os.path.exists(cache):
        d = np.load(cache)
        print(f"    使用缓存 {os.path.basename(cache)}  "
              f"训练 {d['tr'].shape} / 测试 {d['te'].shape}")
        if "stratified" in d:
            print("    [能量分层划分缓存] train/test 按窗口首帧总能量逐块配对；"
                  "跳过按时间段的慢涨落报告（见 stratified_split_*.json）")
        else:
            _slow_fluctuation_report(np.asarray(d["E_series"], dtype=float),
                                     n_train, win_gap, int(d["diag_every"]))
        return d["tr"], d["te"], 0.0

    with np.load(state_path, allow_pickle=True) as z:
        meta = z["meta"].item()
        w0 = np.asarray(z["omega_hat"]).astype(np.complex128)
    cfg = SolverConfig(**meta["config"])
    print(f"    快照 {os.path.basename(state_path)}："
          f"E={meta['snapshot_E']:.4f} Z={meta['snapshot_Z']:.4f} nu={cfg.nu:g}")
    print(f"    长轨迹 {total + burn_in:,} 步（含 burn-in {burn_in:,}）→ 切 {n_win} 个窗口"
          f"（每窗 {n_save} 帧 × 步距 {frame_stride} = {span} 步；窗间距 {win_gap} 步 → 不重叠）")

    sim = SpectralNS2D(cfg)
    sim.omega_hat = w0

    T = burn_in + total
    want: dict[int, tuple[int, int]] = {}
    for i in range(n_win):
        base = burn_in + i * win_gap
        for j in range(n_save):
            want[base + j * frame_stride] = (i, j)
    frames = np.zeros((n_win, n_save, cfg.N, cfg.N), dtype=np.float32)

    win_dir = (cache + ".wins") if cache else ""
    ckpt = (cache + ".ckpt.npz") if cache else ""
    if win_dir:
        os.makedirs(win_dir, exist_ok=True)

    def _wpath(ii: int) -> str:
        return os.path.join(win_dir, f"w{ii:03d}.npy")

    start_s, E_series = 0, []
    if ckpt and os.path.exists(ckpt):
        # 必须用 with 显式关闭句柄。Windows 下 np.load 会让文件保持打开状态，
        # 之后 os.replace 覆盖同一路径就会报 WinError 5（拒绝访问）——
        # 这个坑是实测撞出来的（第一次跑通续跑逻辑，紧接着写检查点就失败）。
        with np.load(ckpt, allow_pickle=True) as zz:
            sim.omega_hat = np.asarray(zz["omega_hat"]).astype(np.complex128)
            start_s = int(zz["step"])
            E_series = [float(v) for v in zz["E_series"]]
        print(f"    [ckpt] 从检查点接续：已完成 {start_s:,}/{T:,} 步"
              f"（配置未变，续跑与不中断等价）", flush=True)
    n_loaded = 0
    if win_dir:
        for ii in range(n_win):
            if os.path.exists(_wpath(ii)):
                frames[ii] = np.load(_wpath(ii))
                n_loaded += 1
        if n_loaded:
            print(f"    已从磁盘读回 {n_loaded} 个已完成的窗口（不重算）")

    t0 = time.time()
    for s in range(start_s, T + 1):
        if s % diag_every == 0:
            E_series.append(sim.energy())
        hit = want.get(s)
        if hit is not None:
            frames[hit[0], hit[1]] = np.fft.ifft2(sim.omega_hat).real
            if hit[1] == n_save - 1 and win_dir:
                np.save(_wpath(hit[0]), frames[hit[0]])   # 收齐即落盘
        if s < T:
            sim.step()
        step_done = s + 1 - start_s
        # 每 10% 或每 ckpt_every 步（取小者）打一条：长跑必须有进度可看，
        # 否则 15 小时的任务九十几分钟才出一行，出问题也发现不了。
        print_every = max(1, min(max(1, (T - start_s) // 10), ckpt_every))
        if step_done > 0 and step_done % print_every == 0:
            el = time.time() - t0
            print(f"      切片 {s + 1:,}/{T:,}  已用 {el:.0f}s  预计剩余 "
                  f"{el / step_done * (T - s - 1):.0f}s  E={sim.energy():.4e}", flush=True)
        if ckpt and step_done > 0 and s + 1 < T and (s + 1) % ckpt_every == 0:
            tmp = ckpt + ".tmp"
            with open(tmp, "wb") as fh:
                np.savez(fh, omega_hat=sim.omega_hat, step=np.array(s + 1),
                         E_series=np.array(E_series, dtype=float))
            os.replace(tmp, ckpt)     # 原子：被杀也不会留下半个文件

    wall = time.time() - t0
    tr, te = frames[:n_train], frames[n_train:]
    E_arr = np.array(E_series)
    _slow_fluctuation_report(E_arr, n_train, win_gap, diag_every)

    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, tr=tr, te=te, E_series=E_arr,
                            diag_every=diag_every)
        print(f"    已缓存 -> {cache}")
        # ⚠️ **不要在 run 里做批量删除。**
        # 实测：本环境的删除护栏是在**沙箱层拦截**的，`shutil.rmtree(ignore_errors=True)`
        # 也拦不住 —— 被拦时进程直接终止，`ignore_errors` 根本来不及生效。
        # 代价已经付过两次：v2 与 v3 都在"缓存写完之后"被打断，训练与产物一行没执行。
        # 所以这里只**报告**残留，交给人工/独立命令清理（分片约 1 GB，无害）。
        left = []
        if win_dir and os.path.isdir(win_dir):
            left.append(f"分片目录（{len(os.listdir(win_dir))} 个文件）")
        if ckpt and os.path.exists(ckpt):
            left.append("求解器检查点")
        if left:
            print(f"    过程产物保留在磁盘：{'、'.join(left)}")
            print(f"      （缓存已自足，这些只是中间产物；不受沙箱删除护栏影响，"
                  f"请手动清理）")
        else:
            print("    无过程产物残留")
    return tr, te, wall


# ------------------------------------------------------- 不变量（torch）

def energy_t(f: torch.Tensor) -> torch.Tensor:
    """与 metrics.py 完全一致的归一化：E = 0.5·Σ|ω̂|²/k² / N⁴，返回 [B]。"""
    N = f.shape[-1]
    w = torch.fft.fft2(f, dim=(-2, -1))
    kx = torch.fft.fftfreq(N, 1.0 / N, device=f.device)
    K2 = kx[:, None] ** 2 + kx[None, :] ** 2
    nz = K2 > 0
    return 0.5 * (w[..., nz].abs() ** 2 / K2[nz]).sum(-1) / N ** 4


def enstrophy_t(f: torch.Tensor) -> torch.Tensor:
    """与 metrics.py 一致：Z = 0.5·Σ_{k≠0}|ω̂|² / N⁴。

    **必须排除零模。** metrics._invariants 走 `_put()`，会先把 ω̂[0,0] 置零再算；
    energy_t 也用 `nz = K2 > 0` 排除零模。若这里把 DC 算进去，模型输出一旦带上
    非零均值（FNO 完全可能），`global_z` / `global_ez` 投影钉住的就是**另一个量**，
    和 M2 实际测的指标对不上 —— 那会让"约束了却没用"这类结论变成假象。

    这是审计抓出来的真错：在带 DC 的合成场上，两种定义差 **77%**。
    """
    N = f.shape[-1]
    w = torch.fft.fft2(f, dim=(-2, -1))
    kx = torch.fft.fftfreq(N, 1.0 / N, device=f.device)
    K2 = kx[:, None] ** 2 + kx[None, :] ** 2
    nz = K2 > 0
    return 0.5 * (w[..., nz].abs() ** 2).sum(-1) / N ** 4


# --------------------------------------------------------------- 推演

_SHELL_IDX: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _shell_maps(N: int, dev) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """每个 (kx,ky) 模态所属的整数波数壳层、它的 k²、以及它是否落在壳层范围内。

    **坑一**：正方形角落的 |k| 最大到 √2·(N/2) ≈ 181，而径向谱只有 N/2+1 = 129 个 bin。
    metrics.py 的约定是**把超范围的模态丢掉**，这里必须一致，否则模型侧和指标侧的
    能谱定义就对不上（那会让"保真度"的比较失去意义）。

    **坑二**：index_add_ 要求 source 与目标同维，所以逐模态能量必须是 [B, N*N] 而不是 [N*N]。

    壳层划分与网格绑定 → 缓存，别每次重算。
    """
    if N not in _SHELL_IDX:
        kx = torch.fft.fftfreq(N, 1.0 / N)
        K2 = (kx[:, None] ** 2 + kx[None, :] ** 2).flatten()
        kabs = torch.sqrt(K2)
        raw = torch.round(kabs).long()
        # 与 solver2d.radial_spectrum / spectral_flux 的 F08 修复一致：
        # 按严格物理半径 |k| <= N/2 判界，不能只用 round(|k|)（Nyquist 角落会被误收）。
        in_range = kabs <= N // 2
        _SHELL_IDX[N] = (raw.clamp(max=N // 2), K2, in_range)
    idx, K2, in_range = _SHELL_IDX[N]
    return idx.to(dev), K2.to(dev), in_range.to(dev)


def _mode_energy(w: torch.Tensor, K2: torch.Tensor, in_range: torch.Tensor,
                 N: int) -> torch.Tensor:
    """逐模态能量 [B, N*N]，归一化与 metrics.py 一致；超范围模态置 0。"""
    B = w.shape[0]
    valid = (K2 > 0) & in_range
    em = torch.zeros(B, K2.numel(), device=w.device, dtype=w.real.dtype)
    em[:, valid] = 0.5 * (w.reshape(B, -1)[:, valid].abs() ** 2) / K2[valid] / N ** 4
    return em


# ---- 确定性的「按壳层累加」（2026-10-07 加入）----
_SHELL_ONEHOT: dict = {}


def _shell_sum(values: torch.Tensor, idx: torch.Tensor, K: int) -> torch.Tensor:
    """把 [B, tot] 按 idx 累加为 [B, K] —— **确定性**实现。

    ⚠️ 不用 index_add_：CUDA 的实现走 atomicAdd，**非确定**
       （2026-10-07 实测：同一输入跑 5 次，结果逐位不同）。
    ⚠️ 也不用 cumsum（同样非确定，已在 radial_flux_t 里注明）。
    ⇒ 用 one-hot 矩阵乘：matmul 在该场景下**实测确定**，且 one-hot 可缓存
      （只依赖 tot/K/device/dtype）。数值差 ~4e-5（float32 累加顺序差异），
      耗时 0.5 ms/次（vs index_add_ 的 0.05 ms）—— 相对单臂 30 min 可忽略。

    **必须可微**（谱损失要用）：matmul 的梯度同样是确定的 ⇒ 满足。
    与 radial_spectrum_t 的注释同一精神：**"值对、梯度零"这类错误只有梯度测试能抓**。
    """
    key = (values.shape[1], K, str(values.device), values.dtype)
    oh = _SHELL_ONEHOT.get(key)
    if oh is None:
        oh = torch.zeros(values.shape[1], K, device=values.device, dtype=values.dtype)
        oh.scatter_(1, idx.view(-1, 1).long(), 1.0)
        _SHELL_ONEHOT[key] = oh
    return values @ oh


def radial_spectrum_t(f: torch.Tensor) -> torch.Tensor:
    """逐壳层能谱 E(k)，返回 [B, N//2+1]。

    **绝对不能加 @torch.no_grad()。** 它同时被两处使用：
      - 推理期的 band_e 投影（在 @torch.no_grad() 的 rollout 内调用，安全）；
      - 训练期的谱损失（**必须可微**）。
    曾经加了装饰器，后果是：谱损失的值照常打印、backward 照常执行，
    但那一项的梯度恒为 0 —— 换任何 λ 训练轨迹都逐位相同（实测 λ=0.3/1/3
    的每行损失分量完全一样）。**这类"值对、梯度零"的错误，只有梯度测试能抓。**
    """
    N = f.shape[-1]
    w = torch.fft.fft2(f, dim=(-2, -1))
    idx, K2, in_range = _shell_maps(N, f.device)
    em = _mode_energy(w, K2, in_range, N)
    return _shell_sum(em, idx, N // 2 + 1)


@torch.no_grad()
def project_band_e(f: torch.Tensor, spec0: torch.Tensor) -> torch.Tensor:
    """把 f 的**逐壳层**能谱 E(k) 精确投影回 spec0 → 这是"谱约束"。

    它比全局约束强得多：全局约束只钉住总和（1 个数），谱约束要求**每个波数上的
    能量**都对。本文的核心区分是"状态 vs 过程"，这条正是它在约束设计里的对应物。
    """
    N = f.shape[-1]
    B = f.shape[0]
    w = torch.fft.fft2(f, dim=(-2, -1))
    idx, K2, in_range = _shell_maps(N, f.device)
    em = _mode_energy(w, K2, in_range, N)
    cur = _shell_sum(em, idx, N // 2 + 1)
    scale_shell = torch.sqrt(spec0 / cur.clamp_min(1e-30))
    scale_shell[:, 0] = 1.0                      # 零模无能量定义，放行
    scale_mode = scale_shell.gather(1, idx.unsqueeze(0).expand(B, -1))
    # 超范围（角落）模态不参与投影，保持原样
    scale_mode = torch.where(in_range.unsqueeze(0), scale_mode,
                             torch.ones_like(scale_mode))
    scale_mode = torch.nan_to_num(scale_mode, nan=1.0, posinf=1.0)
    w = (w.reshape(B, -1) * scale_mode).reshape(w.shape)
    return torch.fft.ifft2(w, dim=(-2, -1)).real


def flux_hat_t(f: torch.Tensor) -> torch.Tensor:
    """Ĵ(ψ, ω)，带去混叠。与 solver2d._jacobian_hat 同定义，**可微**。

    J(ψ,ω) = ∂ψ/∂x·∂ω/∂y − ∂ψ/∂y·∂ω/∂x，ψ̂ = −ω̂/k²（k=0 处置零）。
    去混叠用的 kcut 与求解器一致（dealias × N/2 = N/3）。
    """
    N = f.shape[-1]
    B = f.shape[0]
    w = torch.fft.fft2(f, dim=(-2, -1))                   # [B,1,N,N]
    kx = torch.fft.fftfreq(N, 1.0 / N, device=f.device)
    KX = kx[:, None].expand(N, N)
    KY = kx[None, :].expand(N, N)
    K2 = (KX ** 2 + KY ** 2).reshape(-1)                  # [N*N]
    nz = K2 > 0
    wf = w.reshape(B, -1)
    psi = torch.zeros_like(wf)
    psi[:, nz] = -wf[:, nz] / K2[nz]
    psi = psi.reshape(w.shape)
    ikx = (1j * KX)[None, None]
    iky = (1j * KY)[None, None]
    psi_x = torch.fft.ifft2(psi * ikx, dim=(-2, -1)).real
    psi_y = torch.fft.ifft2(psi * iky, dim=(-2, -1)).real
    w_x = torch.fft.ifft2(w * ikx, dim=(-2, -1)).real
    w_y = torch.fft.ifft2(w * iky, dim=(-2, -1)).real
    jac = psi_x * w_y - psi_y * w_x
    jh = torch.fft.fft2(jac, dim=(-2, -1))
    mask = (torch.sqrt(KX ** 2 + KY ** 2) <= (2.0 / 3.0) * (N / 2.0)).to(jh.real.dtype)
    return jh * mask


def radial_flux_t(f: torch.Tensor) -> torch.Tensor:
    """逐壳层拟涡能通量 Π_Z(k)，**可微**。返回 [B, N//2+1]。

    Π_Z(k) := (1/N⁴)·Σ_{|k'|≤k} Re[ω̂*_{k'}·Ĵ_{k'}]

    **必须是和评测指标同一个量。** 通量损失若与 M5 的定义不一致，
    "专攻通量的模型"就不是在专攻我们测的东西，整个实验失去意义。
    已由 test_instrument_consistency.py 与 metrics._flux 逐点比对齐。
    """
    N = f.shape[-1]
    B = f.shape[0]
    w = torch.fft.fft2(f, dim=(-2, -1))
    jh = flux_hat_t(f)
    integrand = (torch.conj(w) * jh).real.reshape(B, -1) / N ** 4
    idx, _k2, in_range = _shell_maps(N, f.device)
    band = _shell_sum(integrand * in_range.to(integrand.dtype), idx, N // 2 + 1)
    # ⚠️ 不能用 torch.cumsum：CUDA 的 cumsum_cuda_kernel **没有确定性实现**
    #    （2026-10-06 实测：torch.use_deterministic_algorithms(True) 会对此发警告，
    #      同 seed 重跑的 model.pt md5 因此不同）。
    #    ⇒ 用上三角矩阵乘法替代前缀和：matmul 在确定性模式下有确定性实现。
    #    张量只有 N//2+1 列（256² 时 = 129），129² 的开销可忽略；梯度等价。
    # 🔴 2026-12-18 更正：10-06 那版写成了 tril，算出来是**后缀和**
    #      out[k] = Σ_{j≥k} band[j] = band[-1] − Π(k−1)（ΣΠ≈0 时 ≈ −Π(k−1)），
    #      即整体反号 + 错位一个壳层（E2 的 float64 独立实现抓出来的）。
    #      test_instrument_consistency.py 那次 FAIL（相对差 1.00）确认了这一点。
    #      前缀和 = band @ triu（检查：(band @ U)[k] = Σ_j band[j]·[j≤k]）。
    Kc = band.shape[1]
    _U = torch.triu(torch.ones(Kc, Kc, device=band.device, dtype=band.dtype))
    return band @ _U


def spectral_log_loss(pred_spec: torch.Tensor, true_spec: torch.Tensor,
                      lo: int, hi: int) -> torch.Tensor:
    """逐壳层对数能谱偏差（只在真值能量高于动态范围下限的壳层上平均）。

    动态范围下限不能省：真值落到机器噪声的壳层上，比值的对数会给出巨大的假梯度。
    与 metrics._valid_shells 的取舍一致（rel=1e-8）。
    """
    a = pred_spec[:, lo:hi + 1]
    b = true_spec[:, lo:hi + 1]
    floor = (1e-8 * b.max(dim=1, keepdim=True).values).clamp_min(1e-300)
    m = (b > floor).to(a.dtype)
    d = (torch.log(a.clamp_min(floor)) - torch.log(b.clamp_min(floor))).abs()
    return (d * m).sum() / m.sum().clamp_min(1.0)


def flux_dev_loss(pred_flux: torch.Tensor, true_flux: torch.Tensor,
                  lo: int, hi: int) -> torch.Tensor:
    """通量偏差损失，归一化与 metrics.flux_deviation（M5）**完全一致**：
    mean|ΔΠ| / sqrt(mean(Π_true²))。

    用真值 RMS 而不是 Σ|Π|：通量沿波数有正负抵消，用绝对值之和会在
    分子分母同时趋零时给出天文数字（这个坑在指标单元测试里已经踩过）。
    """
    a = pred_flux[:, lo:hi + 1]
    b = true_flux[:, lo:hi + 1]
    denom = torch.sqrt((b ** 2).mean(dim=1, keepdim=True)).clamp_min(1e-30)
    return ((a - b).abs() / denom).mean()


@torch.no_grad()
def apply_constraint(pred: torch.Tensor, ref: torch.Tensor, mode: str) -> torch.Tensor:
    """把约束施加到**单步**预测上；ref 是该步的输入（约束要钉住的参考状态）。

    与 rollout 里的逐级投影对应，但单步评测下每一步都从真值出发，
    所以参考量取自**输入帧**，而不是推演初值。
    """
    if mode == "none":
        return pred
    if mode in ("global_e", "global_ez"):
        e0 = energy_t(ref)
        e = energy_t(pred)
        pred = pred * torch.sqrt(e0 / e.clamp_min(1e-30)).view(-1, 1, 1, 1)
    if mode in ("global_z", "global_ez"):
        z0 = enstrophy_t(ref)
        z = enstrophy_t(pred)
        pred = pred * torch.sqrt(z0 / z.clamp_min(1e-30)).view(-1, 1, 1, 1)
    if mode == "band_e":
        pred = project_band_e(pred, radial_spectrum_t(ref))
    return pred


@torch.no_grad()
def rollout(model: FNO2d, f0: torch.Tensor, n_steps: int,
            conserve: str = "none") -> torch.Tensor:
    """自回归推演，conserve 指定"约束加在哪里"（这是 M2 的实验自变量）：

      none       不加约束
      global_e   每步把**总能量**投影回初值（全局总量约束）
      global_z   每步把**总拟涡能**投影回初值
      global_ez  两者都投影
      band_e     每步把**逐波数能谱 E(k)** 投影回初值（谱约束）
                 ← 本文最关心的那一档：全局 vs 谱

    注意：这些约束都是**推演时的后处理**。训练期软惩罚与网络内部约束是另外两档，
    尚未实现（见 SPEC.md 的 M2 待办）。
    """
    model.eval()
    f = f0
    frames = [f]
    e0 = energy_t(f0) if conserve in ("global_e", "global_ez") else None
    z0 = enstrophy_t(f0) if conserve in ("global_z", "global_ez") else None
    s0 = radial_spectrum_t(f0) if conserve == "band_e" else None
    for _ in range(n_steps):
        f = model(f)
        if conserve in ("global_e", "global_ez"):
            e = energy_t(f)
            f = f * torch.sqrt(e0 / e.clamp_min(1e-30)).view(-1, 1, 1, 1)
        if conserve in ("global_z", "global_ez"):
            z = enstrophy_t(f)
            f = f * torch.sqrt(z0 / z.clamp_min(1e-30)).view(-1, 1, 1, 1)
        if conserve == "band_e":
            f = project_band_e(f, s0)
        frames.append(f)
    return torch.stack(frames, dim=1)      # [B, T, 1, N, N]


# --------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser(description="最小训练闭环")
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--nu", type=float, default=1e-3)
    ap.add_argument("--dt", type=float, default=5e-4)
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--train-steps", type=int, default=800)
    ap.add_argument("--n-save", type=int, default=21)
    ap.add_argument("--n-test", type=int, default=5)
    ap.add_argument("--test-steps", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--modes", type=int, default=16)
    ap.add_argument("--arch", type=str, default="fno", choices=["fno", "cnn"],
                    help="backbone: fno (default) or cnn (E7/B1 non-spectral control)")
    ap.add_argument("--conserve", type=str, default="all",
                    help="约束模式，逗号分隔；'all' 展开为全部五档。"
                         "可选 none / global_e / global_z / global_ez / band_e。"
                         "M2 的 H1/H3 需要 ≥4 个模型才谈得上排序检验")
    ap.add_argument("--roll-steps", type=int, default=0,
                    help="推演步数；0 表示用满测试序列长度")
    ap.add_argument("--augment", action="store_true",
                    help="旋转/镜像增广 ×8（各向同性湍流下是严格对称，零成本）")
    ap.add_argument("--pf-epochs", type=int, default=0,
                    help="pushforward 微调轮数；0 表示不做")
    ap.add_argument("--pf-k", type=int, default=6,
                    help="pushforward 展开步数")
    ap.add_argument("--pf-batch", dest="pf_batch", type=int, default=0,
                    help="pushforward 阶段的 batch；0 表示沿用 --batch。"
                         "**256² 上必须调小**：PF 把 K 步展开的整张图留在显存里，"
                         "峰值 ≈ 152 MB × batch × K。实测 batch=8/K=6 是 7309 MB，"
                         "**超过本机 6.44 GB、溢出到共享内存，慢 5×**；"
                         "batch=4 只要 3713 MB 且快 4.9×（probe_pf_vram.py）")
    ap.add_argument("--pf-ckpt", dest="pf_ckpt", action="store_true",
                    help="pushforward 阶段用梯度检查点（激活重算换显存）。"
                         "**数值上与原实现逐位等价**，只是多花约 20%% 时间。"
                         "batch=8/K=6 时 7309→5648 MB")
    ap.add_argument("--pf-amp", dest="pf_amp", action="store_true",
                    help="pushforward 阶段用 bf16 混合精度。省显存也更快，"
                         "但会引入数值噪声——**先小规模对照再定**。"
                         "与 --pf-ckpt 合用：batch=8/K=6 → 3506 MB / 949 ms")
    ap.add_argument("--pf-lr-scale", dest="pf_lr_scale", type=float, default=0.3,
                    help="PF 阶段学习率 = --lr × 此系数。**微调不宜过大**——"
                         "主训练结束时 cosine 已把 lr 退到 0，PF 若用大 lr 会把"
                         "已收敛的权重冲掉（实测 0.3× 时 PF 损失 12 轮只降 11%%）")
    ap.add_argument("--pf-objective", dest="pf_objective",
                    choices=["mse", "stats"], default="mse",
                    help="PF 的优化目标。mse=轨迹 MSE（原实现，要求逐步贴住真值）；"
                         "**stats=统计口径**（只要求自由展开后的时间平均 E(k)/Π_Z(k) "
                         "落在真值上，**不比较轨迹**）。stats 是分离命题的存在性检验："
                         "前三条轴都只盯瞬时量，只有它把**评测指标本身**当训练目标")
    ap.add_argument("--pf-w-flux", dest="pf_w_flux", type=float, default=1.0,
                    help="stats 目标里 Π_Z(k) 项的权重。0 = 只优化能谱（做消融用）")
    ap.add_argument("--pf-w-mse", dest="pf_w_mse", type=float, default=0.0,
                    help="stats 目标里额外加一个轨迹 MSE 锚的权重（0 = 纯统计目标，"
                         "这是最干净的检验；>0 = 混合，用来看锚是否会拖走统计收益）")
    ap.add_argument("--pf-stat-band", dest="pf_stat_band", type=str, default="8,16",
                    help="stats 目标的波数带 lo,hi。**必须与 eval_free 的评测带一致**"
                         "（eval_free: lo=max(2·kf,2)，hi=max(2·kf+1, min(0.8·k_ν, kmax))）。"
                         "R1(kf=4,knu=21) -> 8,16；R2(kf=5,knu=21) -> 10,16")
    ap.add_argument("--pf-w-time", dest="pf_w_time", type=float, default=0.0,
                    help="**时间维权重**：把模型的 ρ(Δ) 对齐真值的 ρ(Δ)（平方误差）。"
                         "0 = 关（原行为）。这是**唯一约束『状态之间怎么连』的损失项**——"
                         "其余各项（E(k)/Π(k)/轨迹）全都只看被访问状态的边缘统计。"
                         "实测不加它时，统计 PF 的步长被顶到真值的 4–7 倍、ρ 在 Δ≈4 过零转负。"
                         "**目的是检验『空间—时间取舍』能否被打破。**")
    ap.add_argument("--pf-rho-lag", dest="pf_rho_lag", type=int, default=6,
                    help="ρ(Δ) 的最大滞后（帧）。上限受 K 限制；太大会把显存和噪声都推高。"
                         "**这是拦住『冻结盆地』的关键旋钮**：真值 ρ(8)=0.878 太接近 1，"
                         "lag 太小时『场不动』只被罚 (1−ρ_truth)² ≈ 0.007，拦不住。"
                         "要真正排除冻结，应把 lag 拉到接近 K。")
    ap.add_argument("--pf-w-flat", dest="pf_w_flat", type=float, default=0.0,
                    help="**间歇性（平坦度）权重**：把展开序列的平均平坦度对齐真值"
                         "（`F = ⟨(ω−⟨ω⟩)⁴⟩/⟨(ω−⟨ω⟩)²⟩²`；真值 7.80，高斯 3）。"
                         "**M1–M5 全部看不见这一维**；实测统计口径会把它从 7.80 压到 1.95–5.39。"
                         "⚠️ **必须与 --pf-w-time 配对使用**——冻结场的平坦度天然等于真值帧的，"
                         "单加这一项拦不住冻结。")
    ap.add_argument("--pf-w-step", dest="pf_w_step", type=float, default=0.0,
                    help="**一阶时间统计权重**：把展开序列的平均**相邻帧相对变化**对齐真值"
                         "（真值 ≈ 7.4%%）。与 --pf-w-time 互补：ρ(Δ) 是**归一化**量，"
                         "『场不动』天然满足 ρ=1；步长**未归一化**，冻结把它压到 0、抖动把它顶到 4–7 倍。"
                         "**本项是唯一同时罚到『不动』与『乱抖』两个退化解的标量**。"
                         "⚠️ 它自己有一个『小幅随机游走』的退化解（步长对、方向无记忆）"
                         "⇒ **必须与 --pf-w-time 配对使用，不能单独用**。")
    ap.add_argument("--no-cache", action="store_true", help="禁用数据缓存")
    ap.add_argument("--data-cache", dest="data_cache", type=str, default="",
                    help="显式指定窗口缓存 npz（如能量分层重新划分后的 strat 缓存）；"
                         "为空时沿用按配置名自动拼出的默认缓存路径")
    ap.add_argument("--from-state", dest="from_state", type=str, default="",
                    help="从参考态的定常态快照生成数据。**这是 M2 起的正确做法**；"
                         "不给则退回衰减湍流，只适合验证流水线，见 SPEC.md 第 0 节")
    ap.add_argument("--frame-stride", dest="frame_stride", type=int, default=20,
                    help="相邻保存帧之间的步数。R1 的强迫尺度翻转时间 τ_f≈0.164，"
                         "τ_f/8 对应 20 步（dt=0.001）")
    ap.add_argument("--win-gap", dest="win_gap", type=int, default=2000,
                    help="相邻窗口起点间隔（步），必须严格大于 (n_save-1)*frame-stride，"
                         "否则训练/测试窗口重叠即数据泄漏")
    ap.add_argument("--burn-in", dest="burn_in", type=int, default=10000,
                    help="切片前先跑多少步弃置，让快照的瞬时偏移回到统计均值邻域"
                         "（R1 快照比均值高约 7.9%%）")
    ap.add_argument("--data-ckpt-every", dest="data_ckpt_every", type=int, default=20000,
                    help="数据生成的求解器检查点间隔（步）。配合 --no-cache 关闭")
    ap.add_argument("--test-subset", dest="test_subset", type=str, default="",
                    help="只在这批测试窗上评测（JSON，含 indices 字段）。"
                         "用于稳健性检验：参考态有相关时间 ~10 万步的慢涨落，"
                         "训练段与测试段的均值天然不在同一相位，"
                         "能量匹配子集可用来验证排序结论不是被相位失衡驱动的")
    ap.add_argument("--skip-eval", dest="skip_eval", action="store_true",
                    help="训练并保存 model.pt 后跳过训练期 onestep 监控评测（仅写轻量 metrics.json）。"
                         "用于 P0-2 全量重训提速：主判决读数统一由 analyze_grid/eval_free 的"
                         "300 步自由推演产生，论文明确不以 onestep 读数作方向判断。")
    # ---- 轴 B：训练目标轴（论文主图的证据来源）
    ap.add_argument("--w-spectral", dest="w_spectral", type=float, default=0.0,
                    help="谱损失权重：额外惩罚逐壳层 log E(k) 的偏差。"
                         "**这是轴 B 的核心档**——专攻 E(k)，再看 Π(k) 会不会跟着对")
    ap.add_argument("--w-flux", dest="w_flux", type=float, default=0.0,
                    help="通量损失权重：额外惩罚 Π_Z(k) 的偏差（对称检验："
                         "专攻 Π(k) 的模型，能谱是否还保持正确）")
    ap.add_argument("--loss-band", dest="loss_band", type=str, default="4,24",
                    help="谱损失/通量损失作用的波数区间 lo,hi")
    ap.add_argument("--eval-mode", dest="eval_mode",
                    choices=["rollout", "onestep"], default="rollout",
                    help="评测方式。rollout=自回归推演（默认，会把复合误差混进来）；"
                         "onestep=单步（每步都从真值出发，测瞬时保真度）。"
                         "**判定分离命题时优先用 onestep** —— 它去掉推演发散这个混淆")
    ap.add_argument("--deterministic", dest="deterministic", action="store_true", default=True,
                    help="开启 cuDNN 确定性（默认开；保证同 seed 可复现）")
    ap.add_argument("--no-deterministic", dest="deterministic", action="store_false",
                    help="关闭确定性（**仅用于复现 2026-10-06 之前的旧臂**）")
    ap.add_argument("--seed", type=int, default=0,
                    help="随机种子（初始化 + 数据顺序）。默认 0。"
                         "**跨种子误差棒必须用它** —— 跨窗误差棒比跨种子小得多，"
                         "拿前者判模型间显著性会系统性高估")
    ap.add_argument("--init-from", dest="init_from", type=str, default="",
                    help="从已保存的 model.pt 载入权重（在它之上做 PF 微调或续训）。"
                         "**配合 --epochs 0 可跳过主训练，只跑 PF** —— 这样试 PF 超参"
                         "不必每次重训 11 分钟，且能保证各 PF 臂从**同一个已收敛模型**出发")
    ap.add_argument("--out", type=str, default="")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("警告：CUDA 不可用，将用 CPU 训练（慢 50–100×）。")
    out_dir = a.out or os.path.join(HERE, "experiments",
                                    f"{time.strftime('%Y-%m-%d')}_train_N{a.N}")
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)

    # 若指定了快照，先从它读配置。这样下面的表头打印的就是真实的网格与参数，
    # 而不是命令行默认值 —— 否则日志第一行会给出误导性的 N。
    _meta = None
    if a.from_state:
        with np.load(a.from_state, allow_pickle=True) as _z:
            _meta = _z["meta"].item()
        a.N = _meta["config"]["N"]
        a.nu = _meta["config"]["nu"]
        a.dt = _meta["config"]["dt"]

    print("=" * 76)
    print(f"最小训练闭环  N={a.N}  nu={a.nu}  epochs={a.epochs}  device={dev}")
    print("=" * 76)

    cfg = SolverConfig(N=a.N, nu=a.nu, dt=a.dt)
    cache_dir = os.path.join(HERE, "data")
    t0 = time.time()

    if a.from_state:
        # ---- 正确路径：从参考态定常态快照生成
        cfg = SolverConfig(**_meta["config"])
        stride = a.frame_stride
        d_interval = stride * a.dt
        k_band = (2, max(3, a.N // 3))
        print(f"数据源：定常态快照（正确）  训练 {a.n_train} 窗 + 测试 {a.n_test} 窗，"
              f"每窗 {a.n_save} 帧，帧距 {stride} 步，Δ={d_interval:g}")
        wc = "" if a.no_cache else os.path.join(
            cache_dir,
            f"win_{os.path.basename(a.from_state).replace('.npz', '')}"
            f"_ntr{a.n_train}_nte{a.n_test}_sv{a.n_save}"
            f"_fs{a.frame_stride}_gap{a.win_gap}_bi{a.burn_in}.npz")
        if getattr(a, "data_cache", ""):
            wc = a.data_cache
        tr, te, _ = make_windows_from_state(
            a.from_state, a.n_train, a.n_test, a.n_save,
            a.frame_stride, a.win_gap, a.burn_in, wc, a.data_ckpt_every)
        t_tr = t_te = 0.0
    else:
        # ---- 旧路径：衰减湍流。保留是为了能单独验证流水线（快、便宜），
        #      但它不是本项目的物理问题 —— 必须显式警告，不许静默使用。
        print("!" * 76)
        print("警告：未指定 --from-state —— 数据源是【衰减湍流（无强迫）】。")
        print("      这只适合验证流水线，**不可用于 M2 之后的科学结论**：")
        print("      级联与谱通量只在统计定常的强迫湍流里有稳定定义。见 SPEC.md 第 0 节。")
        print("!" * 76)
        stride = max(1, a.train_steps // (a.n_save - 1))
        d_interval = stride * a.dt
        k_band = (2, max(3, a.N // 3))
        tc = "" if a.no_cache else os.path.join(
            cache_dir,
            f"seq_N{a.N}_nu{a.nu:g}_nt{a.n_train}_st{a.train_steps}_sv{a.n_save}.npz")
        te_c = "" if a.no_cache else os.path.join(
            cache_dir, f"seq_N{a.N}_nu{a.nu:g}_nt{a.n_test}_st{a.test_steps}"
                       f"_sv{a.test_steps // stride + 1}_test.npz")
        tr, t_tr = make_sequences(cfg, a.n_train, a.train_steps, a.n_save, 1000,
                                  "train", tc)
        te, t_te = make_sequences(cfg, a.n_test, a.test_steps,
                                  a.test_steps // stride + 1, 9000, "test", te_c)
    print(f"[1/4] 数据就绪   生成 {t_tr:.0f}s + {t_te:.0f}s   "
          f"shape 训练 {tr.shape} / 测试 {te.shape}")

    scale = float(np.std(tr))
    # 数据全程留在内存（float32 numpy），**不预先把增广结果物化**、也不整体搬上 GPU。
    # 见 gather_batch 的说明：256² 下那样做会需要 17 GB。
    n_pair = tr.shape[1] - 1
    n_sample = tr.shape[0] * n_pair
    pair_w = np.repeat(np.arange(tr.shape[0]), n_pair)
    pair_j = np.tile(np.arange(n_pair), tr.shape[0])
    print(f"      训练样本 {n_sample} 对（batch 内按需增广"
          f"{'，含旋转/镜像 ×8' if a.augment else '，未开增广'}），scale={scale:.4f}")

    # 种子必须可配：跨种子误差棒是 L3 的核心（换一次训练，两个模型的差距还在吗）
    torch.manual_seed(a.seed)
    # 🔴 可复现性（2026-10-06 加入）：
    #   此前只设了 manual_seed，未设 cuDNN 确定性 ⇒ **同 seed 重跑不可复现**。
    #   实测：同 config + 同 seed 的两次运行，M5 相差 4 倍（5.4× vs 21.3×），
    #   而 6 个不同 seed 的跨度只有 1.7 倍 —— 差异来自 cuDNN 卷积 backward 的非确定性。
    #   ⇒ 默认开启确定性；用 --no-deterministic 可恢复旧行为（⚠️ 旧臂全部是非确定性的，与之比较须注明）。
    if getattr(a, "deterministic", True):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # TF32（Ada/Ampere 默认开）的 matmul 走的是低精度非确定路径 ⇒ 一并关掉。
        # 这同时改善**可复现性**与**数值精度**，代价是 matmul 稍慢。
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        print("      [可复现] cuDNN 确定性已开启（cudnn.deterministic=True · benchmark=False）")
    else:
        print("      [可复现] ⚠️ 确定性已关闭 —— 同 seed 重跑**不可复现**（仅用于复现旧臂）")
    if getattr(a, "arch", "fno") == "cnn":
        model = CNN2d(width=a.width, depth=6).to(dev)
    else:
        model = FNO2d(modes=a.modes, width=a.width, n_layers=4).to(dev)
    if a.init_from:
        _ck = torch.load(a.init_from, map_location=dev)
        _sd = _ck["model"] if isinstance(_ck, dict) and "model" in _ck else _ck
        model.load_state_dict(_sd)
        print(f"      权重载入 <- {os.path.basename(a.init_from)}"
              f"{'（跳过主训练，只跑 PF）' if a.epochs == 0 else ''}")
    n_par = model.n_params()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs))
    n_batch = (n_sample + a.batch - 1) // a.batch
    rng = np.random.default_rng(a.seed)

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None

    # ---- 轴 B：损失项配置
    lo_l, hi_l = (int(x) for x in a.loss_band.split(","))
    if a.w_spectral > 0 or a.w_flux > 0:
        print(f"      损失项（轴 B）：L2 + {a.w_spectral:g}·logE(k) "
              f"+ {a.w_flux:g}·Π_Z(k)，作用波段 k∈[{lo_l},{hi_l}]")
    else:
        print("      损失项：纯 L2（轴 B 未启用）")

    for ep in range(1, a.epochs + 1):
        order = rng.permutation(n_sample)
        tot = 0.0
        acc_comp = {"l2": 0.0, "spec": 0.0, "flux": 0.0}
        for b in range(n_batch):
            sel = order[b * a.batch:(b + 1) * a.batch]
            tf = int(rng.integers(0, 8)) if a.augment else 0
            xs = gather_batch(tr, pair_w[sel], pair_j[sel], tf, dev, scale)
            ys = gather_batch(tr, pair_w[sel], pair_j[sel] + 1, tf, dev, scale)
            opt.zero_grad(set_to_none=True)
            pred = model(xs)
            l2 = F.mse_loss(pred, ys)
            loss = l2
            if a.w_spectral > 0:
                ls = spectral_log_loss(radial_spectrum_t(pred),
                                       radial_spectrum_t(ys), lo_l, hi_l)
                loss = loss + a.w_spectral * ls
                acc_comp["spec"] += float(ls) * len(sel)
            if a.w_flux > 0:
                lf = flux_dev_loss(radial_flux_t(pred),
                                   radial_flux_t(ys), lo_l, hi_l)
                loss = loss + a.w_flux * lf
                acc_comp["flux"] += float(lf) * len(sel)
            loss.backward()
            opt.step()
            tot += float(loss) * len(sel)
            acc_comp["l2"] += float(l2) * len(sel)
        sched.step()
        if ep % max(1, a.epochs // 8) == 0 or ep == 1:
            extra = ""
            if a.w_spectral > 0:
                extra += f"  logE={acc_comp['spec'] / n_sample:.4f}"
            if a.w_flux > 0:
                extra += f"  Π_dev={acc_comp['flux'] / n_sample:.4f}"
            print(f"      epoch {ep:>3}/{a.epochs}  loss={tot / n_sample:.3e}"
                  f"  l2={acc_comp['l2'] / n_sample:.3e}{extra}"
                  f"  lr={sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s",
                  flush=True)
    # ---- pushforward 微调：直接优化"展开 K 步"的误差
    # 长推演不稳的标准解法。单步训练学得很好但一推就炸，
    # 正是因为训练目标与部署目标（自回归长推演）不一致。
    if a.pf_epochs > 0:
        K = max(1, a.pf_k)
        nB, nT = tr.shape[0], tr.shape[1]
        if nT < K + 2:
            print(f"      跳过 pushforward：序列长度 {nT} 不足以展开 {K} 步")
        else:
            model.train()
            # ---- 显存策略：PF 把 K 步展开的整张图留在显存里，峰值 ≈ 152 MB×batch×K。
            #      256² 下 batch=8/K=6 是 7309 MB，超出 6.44 GB 卡 → 溢出到共享内存、慢 5×。
            #      实测（probe_pf_vram.py）三条独立杠杆：降 batch、梯度检查点、bf16。
            pfb = a.pf_batch if a.pf_batch > 0 else a.batch
            if a.pf_ckpt:
                model.ckpt = True
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            opt2 = torch.optim.Adam(model.parameters(), lr=a.lr * a.pf_lr_scale)
            tpf = time.time()
            nb = (nB + pfb - 1) // pfb
            stats_mode = (a.pf_objective == "stats")
            ref_spec = ref_flux = None
            if stats_mode:
                slo, shi = (int(v) for v in a.pf_stat_band.split(","))
                _rk = (f"refstats_{os.path.basename(a.from_state).replace('.npz', '')}"
                       f"_ntr{a.n_train}_sv{a.n_save}_fs{a.frame_stride}"
                       f"_gap{a.win_gap}_bi{a.burn_in}.npz")
                ref_spec, ref_flux = compute_ref_stats(
                    tr, dev, scale, cache=os.path.join(HERE, "data", _rk))
                ref_rho = None
                if a.pf_w_time > 0:
                    _rk2 = (f"refrho_lag{a.pf_rho_lag}_"
                            f"{os.path.basename(a.from_state).replace('.npz', '')}"
                            f"_ntr{a.n_train}_sv{a.n_save}_fs{a.frame_stride}"
                            f"_gap{a.win_gap}_bi{a.burn_in}.npz")
                    ref_rho = compute_ref_rho(tr, dev, scale, a.pf_rho_lag,
                                              cache=os.path.join(HERE, "data", _rk2))
                    print(f"      [时间维] w_time={a.pf_w_time:g}  lag={a.pf_rho_lag}"
                          f"  真值 ρ(Δ) = "
                          + " ".join(f"{float(v):+.3f}" for v in ref_rho), flush=True)
                ref_flat = None
                if a.pf_w_flat > 0:
                    _rk3 = (f"refflat_{os.path.basename(a.from_state).replace('.npz', '')}"
                            f"_ntr{a.n_train}_sv{a.n_save}_fs{a.frame_stride}"
                            f"_gap{a.win_gap}_bi{a.burn_in}.npz")
                    ref_flat = compute_ref_flat(tr, dev, scale,
                                                cache=os.path.join(HERE, "data", _rk3))
                    print(f"      [间歇性] w_flat={a.pf_w_flat:g}  真值平坦度 = "
                          f"{float(ref_flat):.3f}（高斯=3；M1–M5 看不见这一维）", flush=True)
                ref_step = None
                if a.pf_w_step > 0:
                    _rk4 = (f"refstep_{os.path.basename(a.from_state).replace('.npz', '')}"
                            f"_ntr{a.n_train}_sv{a.n_save}_fs{a.frame_stride}"
                            f"_gap{a.win_gap}_bi{a.burn_in}.npz")
                    ref_step = compute_ref_step(tr, dev, scale,
                                                cache=os.path.join(HERE, "data", _rk4))
                    print(f"      [步长] w_step={a.pf_w_step:g}  真值相邻帧变化 = "
                          f"{float(ref_step) * 100:.3f}%"
                          f"（未归一化的一阶时间统计；与 w_time 配对才堵得住两个退化解）",
                          flush=True)
                print(f"      [统计 PF] 真值参考统计由**训练数据**算出"
                      f"（{nB} 窗帧平均）；损失带 k∈[{slo},{shi}]"
                      f"（须与 eval_free 一致）  w_flux={a.pf_w_flux:g}"
                      f"  w_mse={a.pf_w_mse:g}", flush=True)
                e_phys = float(ref_spec[0, 1:].sum()) * scale ** 2
                print(f"      参考谱自检：由参考谱反推总能量 E={e_phys:.4f}"
                      f"（R1 标定值 1.1644）"
                      f"{'  ⚠️ 越界，分母可能算错' if not (0.5 < e_phys < 3.0) else ''}",
                      flush=True)
            print(f"      [pushforward] 目标={a.pf_objective}  k={K}  batch={pfb}"
                  f"  lr={a.lr * a.pf_lr_scale:.2e}"
                  f"{' (梯度检查点)' if a.pf_ckpt else ''}"
                  f"{' (bf16)' if a.pf_amp else ''}  每轮 {nb} 批", flush=True)
            for ep in range(1, a.pf_epochs + 1):
                order = rng.permutation(nB)
                acc = 0.0
                for bi in range(nb):
                    wsel = order[bi * pfb:(bi + 1) * pfb]
                    t0i = int(rng.integers(0, nT - 1 - K))
                    tf = int(rng.integers(0, 8)) if a.augment else 0
                    wi = np.full(wsel.shape, t0i)
                    x0 = gather_batch(tr, wsel, wi, tf, dev, scale)
                    # 同一 transform 施加到 x0 与全部 target 帧，否则时序标签会错位
                    tg = torch.stack(
                        [gather_batch(tr, wsel, wi + 1 + k, tf, dev, scale)
                         for k in range(K)], dim=1)          # [b,K,1,N,N]
                    opt2.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=(a.pf_amp and dev == "cuda")):
                        if stats_mode:
                            loss = stat_rollout_loss(
                                model, x0, ref_spec, ref_flux, K, slo, shi,
                                w_flux=a.pf_w_flux, w_mse=a.pf_w_mse,
                                targets=tg if a.pf_w_mse > 0 else None,
                                ref_rho=ref_rho, w_time=a.pf_w_time,
                                rho_lag=a.pf_rho_lag,
                                ref_flat=ref_flat, w_flat=a.pf_w_flat,
                                ref_step=ref_step, w_step=a.pf_w_step)
                        else:
                            loss = rollout_loss(model, x0, tg)
                    loss.backward()
                    opt2.step()
                    acc += float(loss) * len(wsel)
                if ep % max(1, a.pf_epochs // 4) == 0 or ep == 1:
                    print(f"      [pushforward k={K}] epoch {ep:>3}/{a.pf_epochs}"
                          f"  loss={acc / nB:.3e}  {time.time() - tpf:.0f}s", flush=True)
            pf_peak = (torch.cuda.max_memory_allocated() / 1e6) if dev == "cuda" else 0.0
            print(f"      pushforward 完成 {time.time() - tpf:.0f}s（k={K}）"
                  f"  PF 峰值显存 {pf_peak:.0f} MB"
                  f"{'  ⚠️ 超出本机预算，已溢出到共享内存' if pf_peak > 5300 else ''}",
                  flush=True)
            if a.pf_ckpt:
                model.ckpt = False
            model.eval()

    train_s = time.time() - t0
    peak = (torch.cuda.max_memory_allocated() / 1e6) if dev == "cuda" else 0.0
    print(f"[2/4] 训练完成       {train_s:.0f}s   参数 {n_par:,}   峰值显存 {peak:.0f} MB")

    # ---- 推演与评测
    n_roll = min(a.roll_steps, te.shape[1] - 1) if a.roll_steps > 0 else te.shape[1] - 1
    if a.eval_mode == "onestep":
        # 单步模式预测的是第 1..n_roll 帧 → 序列长度是 n_roll，时间轴必须跟着对齐
        # （推演模式含初始帧，长度才是 n_roll+1）
        times = np.arange(1, n_roll + 1) * d_interval
    else:
        times = np.arange(n_roll + 1) * d_interval
    torch.save({"model": model.state_dict(), "config": vars(a), "scale": scale},
               os.path.join(out_dir, "model.pt"))
    print(f"      模型已保存 -> model.pt   推演 {n_roll} 步（t={times[-1]:.2f}）")
    if getattr(a, "skip_eval", False):
        # P0-2 全量重训：训练期 onestep 监控评测很慢（每臂 ~18 min CPU 指标计算），
        # 且论文明确 onestep 读数只作监控、不作方向判断；主读数由 analyze_grid /
        # eval_free 的 300 步自由推演给出（strat_evaluate.py 统一评测）。
        with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
            json.dump({"config": vars(a), "n_params": n_par,
                       "peak_vram_MB": peak, "scale": scale,
                       "d_interval": d_interval, "train_s": train_s,
                       "data_s": {"train": t_tr, "test": t_te},
                       "eval_skipped": True,
                       "eval_note": "training-time onestep monitoring skipped; "
                                    "use analyze_grid.py free-rollout evaluation",
                       "results": {}}, fh, indent=2, ensure_ascii=False)
        print(f"[3/4] SKIP training-time onestep monitoring (--skip-eval); "
              f"主读数由 strat_evaluate.py / analyze_grid.py 给出")
        print(f"[4/4] 产物 -> {os.path.relpath(out_dir, HERE)}")
        print(f"      总墙钟 {time.time() - t0 + train_s + t_tr + t_te:.0f}s")
        return 0
    ALL_MODES = ["none", "global_e", "global_z", "global_ez", "band_e"]
    if a.conserve.strip().lower() == "all":
        modes_to_run = list(ALL_MODES)
    else:
        modes_to_run = [m.strip() for m in a.conserve.split(",") if m.strip()]
        bad = [m for m in modes_to_run if m not in ALL_MODES]
        if bad:
            raise SystemExit(f"未知的 --conserve 取值 {bad}；可选 {ALL_MODES}")
    print(f"      约束模式 {len(modes_to_run)} 档：{', '.join(modes_to_run)}")
    results = {}
    # 测试窗索引：默认全部；给了 --test-subset 就只用子集（稳健性检验）
    if a.test_subset:
        with open(a.test_subset, encoding="utf-8") as fh:
            idx_test = np.asarray(json.load(fh)["indices"], dtype=int)
        idx_test = idx_test[(idx_test >= 0) & (idx_test < a.n_test)]
        print(f"      测试集限定为能量匹配子集：{idx_test.size} / {a.n_test} 个窗"
              f"（用于检验排序是否被慢涨落的相位失衡驱动）")
    else:
        idx_test = np.arange(a.n_test)
    if a.eval_mode == "onestep":
        print("      评测模式：**单步**（每步从真值出发）—— 去掉自回归复合误差这个混淆")
    for mode in modes_to_run:
        preds = []
        if a.eval_mode == "onestep":
            # 把每个测试窗的相邻帧对一次性喂进网络。
            # 这样 M4/M5 衡量的是"给定真实状态时模型的瞬时保真度"，
            # 而不是"它能不能连推 50 步"—— 后者把复合误差混了进来。
            for i in idx_test:
                x0 = torch.from_numpy(te[i, :n_roll] / scale).to(dev).unsqueeze(1)
                # no_grad 必须包在**调用处**：mode="none" 时 apply_constraint
                # 原样返回输入，若 model(x0) 建了图，张量就会带着 grad_fn 一路传到 numpy()
                with torch.no_grad():
                    y = apply_constraint(model(x0), x0, mode)
                preds.append((y[:, 0] * scale).cpu().numpy())      # [n_roll, N, N]
            gt = te[idx_test, 1:n_roll + 1].astype(np.float64)
        else:
            for i in idx_test:
                f0 = torch.from_numpy(te[i:i + 1, :1] / scale).to(dev)   # [1,1,N,N]
                seq = rollout(model, f0, n_roll, conserve=mode)   # [1, T, 1, N, N]
                preds.append((seq[0, :, 0] * scale).cpu().numpy())  # -> [T, N, N]
            gt = te[idx_test, :n_roll + 1].astype(np.float64)
        pred = np.stack(preds)                          # [n_eval, T, N, N]
        # 逐条轨迹算指标再取中位数（多轨迹分布，不报单条曲线）。
        # 用 pred.shape[0] 而不是 a.n_test —— 用了 --test-subset 时两者不等。
        per = [M.evaluate_all(pred[i].astype(np.float64), gt[i], times, k_band)
               for i in range(pred.shape[0])]
        med = {
            "M1_rel_l2_final": float(np.median([p["M1_short_horizon"]["rel_l2_final"] for p in per])),
            "M2_rel_change_E": float(np.median([p["M2_invariant_drift"]["pred"]["rel_change_E"] for p in per])),
            "M2_rel_change_Z": float(np.median([p["M2_invariant_drift"]["pred"]["rel_change_Z"] for p in per])),
            "M4_band_mean": float(np.median([p["M4_spectrum_deviation"]["band_mean"] for p in per])),
            "M5_rel_dev": float(np.median([p["M5_flux_deviation"]["rel_dev"] for p in per])),
            "M3_peak_k": float(np.median([p["M3_drift_spectrum"]["peak_k"] for p in per])),
        }
        gt_med = {
            "M2_rel_change_E": float(np.median([p["M2_invariant_drift"]["truth"]["rel_change_E"] for p in per])),
            "M2_rel_change_Z": float(np.median([p["M2_invariant_drift"]["truth"]["rel_change_Z"] for p in per])),
        }
        results[mode] = {"per_traj": per, "median": med, "truth": gt_med}
        print(f"[3/4] 推演+评测 {mode:>8s}  M1={med['M1_rel_l2_final']:.4f}  "
              f"M4={med['M4_band_mean']:.4f}  M5={med['M5_rel_dev']:.4f}  "
              f"ΔE={med['M2_rel_change_E']:+.4f} (真值 {gt_med['M2_rel_change_E']:+.4f})")

    # ---- 落盘
    slim = {m: {"median": r["median"], "truth": r["truth"]} for m, r in results.items()}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"config": vars(a), "n_params": n_par,
                   "peak_vram_MB": peak, "scale": scale,
                   "d_interval": d_interval, "train_s": train_s,
                   "data_s": {"train": t_tr, "test": t_te},
                   "results": slim}, fh, indent=2, ensure_ascii=False)

    # ---- 主对比表：所有约束模式并排。H1/H3 要的就是这张排序，不是单个数字。
    print("-" * 84)
    print(f"{'指标':<22}" + "".join(f"{m:>13}" for m in modes_to_run))
    rows = [("M1 末端相对误差", None, "M1_rel_l2_final"),
            ("M2 E 相对变化", "M2_rel_change_E", "M2_rel_change_E"),
            ("M2 Z 相对变化", "M2_rel_change_Z", "M2_rel_change_Z"),
            ("M4 能谱偏差", None, "M4_band_mean"),
            ("M5 通量偏差", None, "M5_rel_dev")]
    for label, truth_key, key in rows:
        line = f"{label:<22}"
        if truth_key:
            tv = results[modes_to_run[0]]["truth"].get(truth_key)
            line += f"{tv:>13.4g}" if isinstance(tv, float) else f"{'—':>13}"
        else:
            line += f"{'—':>13}"
        line += "".join(f"{results[m]['median'][key]:>13.4g}" for m in modes_to_run)
        print(line)
    print("-" * 84)

    # ---- 排序一致性检验：H1 / H3 的直接判据
    # 核心问法：把约束挪到别处，能谱偏差的**排序**和通量偏差的**排序**一致吗？
    # 若完全一致（τ→+1），说明"E(k) 好 ⇒ Π(k) 好"，分离命题不成立，应如实报负结果；
    # 若不一致甚至反号，则支持"状态对不等于过程对"。
    if len(modes_to_run) >= 3:
        m4 = {m: results[m]["median"]["M4_band_mean"] for m in modes_to_run}
        m5 = {m: results[m]["median"]["M5_rel_dev"] for m in modes_to_run}
        r4 = sorted(modes_to_run, key=lambda m: m4[m])
        r5 = sorted(modes_to_run, key=lambda m: m5[m])
        print(f"  E(k) 偏差排序（小→大）: {' < '.join(r4)}")
        print(f"  Π(k) 偏差排序（小→大）: {' < '.join(r5)}")
        conc = disc = 0
        for i in range(len(modes_to_run)):
            for j in range(i + 1, len(modes_to_run)):
                a, b = modes_to_run[i], modes_to_run[j]
                s4, s5 = (m4[a] - m4[b]), (m5[a] - m5[b])
                if s4 * s5 > 0:
                    conc += 1
                elif s4 * s5 < 0:
                    disc += 1
        n_pair = conc + disc
        tau = (conc - disc) / n_pair if n_pair else float("nan")
        print(f"  Kendall τ（两种偏差的排序一致性）= {tau:+.3f}"
              f"   一致 {conc} / 不一致 {disc}（共 {n_pair} 对）")
        if tau > 0.5:
            print("  → 排序高度一致：**本次运行不支持分离命题**，应如实报告负结果。")
        elif tau < 0:
            print("  → 排序显著不一致：**支持分离命题**（E(k) 好 ≠ Π(k) 好）。")
        else:
            print("  → 排序相关性弱：结论待定，需要更多模型或更长推演。")
    print("-" * 84)
    # 误差随时程的增长：定位发散起点比单一末端数字有用得多
    # 序列长度随评测模式变化（推演含初始帧 n_roll+1；单步只有 n_roll），
    # 所以上界必须从实际序列取，不能写死 n_roll
    L_ser = len(results[modes_to_run[0]]["per_traj"][0]["M1_short_horizon"]["rel_l2_series"])
    hs = sorted({h for h in (2, 5, 10, 20, 50, L_ser - 1) if 1 <= h <= L_ser - 1})
    print("M1 相对误差随推演步数（中位数）：")
    for tag_mode in [m for m in modes_to_run]:
        series = np.array([r["M1_short_horizon"]["rel_l2_series"]
                           for r in results[tag_mode]["per_traj"]])
        vals = "  ".join(f"{h}步:{np.median(series[:, h]):.3f}" for h in hs)
        print(f"  {tag_mode:<10s} {vals}")
    print(f"  （参考：全零预测的 M1 = 1.000；超过 1 说明比预测零场还差）")
    print(f"[4/4] 产物 -> {os.path.relpath(out_dir, HERE)}")
    print(f"      总墙钟 {time.time() - t0 + train_s + t_tr + t_te:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
