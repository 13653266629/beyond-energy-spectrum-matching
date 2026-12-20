"""
二维不可压 Navier-Stokes 伪谱求解器（涡量-流函数形式）
================================================================
用途：为「方向 04」的研究方案生成高保真真值数据，并实现核心测量仪器
      —— 守恒量漂移 + 能谱 + 谱通量（能量 / 拟涡能）。

设计约束（对应 RTX 4050 / 6GB 与有限的每周工时）：
  - 纯 NumPy，CPU 上跑，不占显存；数据生成与模型训练互不争抢。
  - N=128 为工作分辨率；N=256 仅用于参考真值。
  - 每步只做少量 FFT 与谱乘，单步成本与 N^2 log N 同阶。

数值方案：
  - 周期域 [0, 2π)^2，均匀网格
  - 涡量方程 ∂ω/∂t + J(ψ, ω) = ν∇²ω - α·D(ω) + f
    * J(ψ, ω) 为雅可比式非线性项，2/3 规则去混叠
    * f 为确定性强迫（固定相位），使系统可达统计定常态
    * D 为大尺度阻尼掩码（只作用在低波数），用于移除逆向级联堆积的能量
  - 时间推进：经典 RK4

诊断量：
  E   = 0.5 · Σ|ω̂|²/k² / N⁴            能量
  Z   = 0.5 · Σ|ω̂|² / N⁴               拟涡能
  P   = 0.5 · Σ k²|ω̂|² / N⁴            高阶拟涡能（拟涡能耗散率 ε_ω = 2νP）
  E(k)                                  径向能谱
  Π_E(k), Π_Z(k)                        能量 / 拟涡能谱通量

标定判据（run_forced_calibration 会打印）：
  C1  非线性项全局守恒：Σ_k Π_Z(k) ≈ 0
  C2  拟涡能通量平台 ≈ 耗散率：⟨Π_Z⟩_peak / ⟨2νP⟩ ∈ [0.8, 1.2]
  C3  能量通量量级：|⟨Π_E⟩| / ⟨Π_Z⟩ < 5%（幅值判据，不要求严格为负）
  C4  能谱斜率：惯性能区 E(k) ~ k^-3（带对数修正，拟合应落在 -3.5 ~ -2.5；仅报告项）
  C5  统计定常：E 时间序列在平均窗口内半窗相对差 < 5%
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, asdict

import numpy as np


# ---------------------------------------------------------------- 求解器

@dataclass
class SolverConfig:
    N: int = 128              # 网格边长（N x N）
    nu: float = 5e-4          # 运动粘性（涡量扩散系数）
    dt: float = 1e-3          # 时间步长
    dealias: float = 2.0 / 3  # 去混叠截断比例

    # 强迫：在 [k_force-hw, k_force+hw] 环带上加确定性随机相位强迫
    k_force: float = 4.0      # 强迫波数中心（<=0 表示不强迫）
    force_hw: float = 1.0     # 环带半宽
    force_amp: float = 0.0    # 强迫幅度（按 mean(|f|²) 归一）

    # 大尺度阻尼：作用于 k <= drag_kmax 的模态
    alpha: float = 0.0        # 阻尼系数
    drag_kmax: float = 2.0    # 阻尼作用的最大波数

    seed: int = 0


class SpectralNS2D:
    """周期域二维不可压 Navier-Stokes，涡量形式伪谱求解器。"""

    def __init__(self, cfg: SolverConfig):
        self.cfg = cfg
        N = cfg.N
        self.N = N

        # 波数（整数圆频率，对应周期域 [0, 2π)^2）
        kx = np.fft.fftfreq(N, d=1.0 / N)
        ky = np.fft.fftfreq(N, d=1.0 / N)
        self.kx, self.ky = np.meshgrid(kx, ky, indexing="ij")
        self.k2 = self.kx ** 2 + self.ky ** 2
        self.k = np.sqrt(self.k2)

        # 2/3 规则去混叠掩码
        kcut = cfg.dealias * N / 2.0
        self.kcut = kcut
        self.mask = (self.k <= kcut).astype(np.float64)

        # 强迫掩码（环带）
        if cfg.k_force > 0 and cfg.force_amp > 0:
            self.force_mask = ((self.k >= cfg.k_force - cfg.force_hw) &
                               (self.k <= cfg.k_force + cfg.force_hw)).astype(np.float64)
        else:
            self.force_mask = np.zeros_like(self.k)

        # 大尺度阻尼掩码
        self.drag_mask = (self.k <= cfg.drag_kmax).astype(np.float64)

        self.omega_hat = np.zeros((N, N), dtype=np.complex128)
        self.rng = np.random.default_rng(cfg.seed)
        self.t = 0.0
        self.steps = 0

        self.f_hat = self._build_forcing()

    # ------------------------------------------------------------ 强迫

    def _build_forcing(self) -> np.ndarray | None:
        """构造确定性强迫：随机实数场 -> FFT -> 只保留环带 -> 归一化。

        做法保证 f 为实函数（实场的 FFT 天然满足 Hermitian 对称，而环带
        掩码在 k -> -k 下不变，因此掩码后仍满足）。
        """
        if self.cfg.force_amp <= 0 or self.cfg.k_force <= 0:
            return None
        N = self.N
        g = self.rng.standard_normal((N, N))
        g = g - g.mean()
        f_hat = np.fft.fft2(g) * self.force_mask
        f_hat[0, 0] = 0.0
        # 归一化到 mean(|f|²) = force_amp²
        cur = np.sqrt(np.sum(np.abs(f_hat) ** 2) / N ** 4)
        if cur > 0:
            f_hat = f_hat / cur * self.cfg.force_amp
        return f_hat.astype(np.complex128)

    # ---------------------------------------------------------- 初值

    def set_random_initial_condition(self, k0: float = 4.0, width: float = 2.0,
                                     e_total: float = 1.0) -> None:
        """在 k0 附近的环带里放随机相位、给定能谱的初值。

        能谱取窄带高斯，使初始场具有良好的各向同性统计。
        """
        N, k = self.N, self.k
        amp = np.exp(-0.5 * ((k - k0) / width) ** 2)
        phase = self.rng.uniform(0, 2 * np.pi, size=(N, N))
        w_hat = amp * np.exp(1j * phase)

        # 去掉零模，并归一化到目标拟涡能（Z = 0.5 * mean(|ω|²)）
        w_hat[0, 0] = 0.0
        cur = 0.5 * np.sum(np.abs(w_hat) ** 2) / N ** 4
        if cur > 0:
            w_hat *= np.sqrt(e_total / cur)
        self.omega_hat = w_hat.astype(np.complex128)

    # ------------------------------------------------------ 基本量

    @property
    def psi_hat(self) -> np.ndarray:
        """流函数：ω = ∇²ψ  =>  ψ̂ = -ω̂ / k²（零模置零）。"""
        out = np.zeros_like(self.omega_hat)
        nz = self.k2 > 0
        out[nz] = -self.omega_hat[nz] / self.k2[nz]
        return out

    def velocity_hat(self) -> tuple[np.ndarray, np.ndarray]:
        """u = -∂ψ/∂y, v = ∂ψ/∂x。"""
        psi = self.psi_hat
        u_hat = -1j * self.ky * psi
        v_hat = 1j * self.kx * psi
        return u_hat, v_hat

    def velocity(self) -> tuple[np.ndarray, np.ndarray]:
        u_hat, v_hat = self.velocity_hat()
        return np.fft.ifft2(u_hat).real, np.fft.ifft2(v_hat).real

    # ---------------------------------------------------------- 右端项

    def _jacobian_hat(self, omega_hat: np.ndarray) -> np.ndarray:
        """Ĵ(ψ, ω)，带去混叠。"""
        psi_h = np.zeros_like(omega_hat)
        nz = self.k2 > 0
        psi_h[nz] = -omega_hat[nz] / self.k2[nz]

        psi_x = np.fft.ifft2(1j * self.kx * psi_h).real
        psi_y = np.fft.ifft2(1j * self.ky * psi_h).real
        w_x = np.fft.ifft2(1j * self.kx * omega_hat).real
        w_y = np.fft.ifft2(1j * self.ky * omega_hat).real

        jac = psi_x * w_y - psi_y * w_x          # J(ψ, ω)
        return np.fft.fft2(jac) * self.mask       # 去混叠

    def _rhs(self, omega_hat: np.ndarray) -> np.ndarray:
        """dω̂/dt = -FFT[J(ψ, ω)] + (ν∇² - α·drag) ω̂ + f̂。"""
        jac_hat = self._jacobian_hat(omega_hat)
        diss = (-self.cfg.nu * self.k2 -
                self.cfg.alpha * self.drag_mask) * omega_hat
        out = -jac_hat + diss
        if self.f_hat is not None:
            out = out + self.f_hat
        out[0, 0] = 0.0
        return out

    # ------------------------------------------------------ 时间推进

    def step(self) -> None:
        """经典 RK4 单步。"""
        dt = self.cfg.dt
        w0 = self.omega_hat
        k1 = self._rhs(w0)
        k2_ = self._rhs(w0 + 0.5 * dt * k1)
        k3 = self._rhs(w0 + 0.5 * dt * k2_)
        k4 = self._rhs(w0 + dt * k3)
        self.omega_hat = w0 + (dt / 6.0) * (k1 + 2 * k2_ + 2 * k3 + k4)
        self.omega_hat[0, 0] = 0.0
        self.t += dt
        self.steps += 1

    def run(self, n_steps: int) -> None:
        for _ in range(n_steps):
            self.step()

    # ---------------------------------------------------------- 诊断

    def energy(self) -> float:
        w = self.omega_hat
        nz = self.k2 > 0
        acc = np.sum(np.abs(w[nz]) ** 2 / self.k2[nz])
        return 0.5 * acc / self.N ** 4

    def enstrophy(self) -> float:
        return 0.5 * np.sum(np.abs(self.omega_hat) ** 2) / self.N ** 4

    def palinstrophy(self) -> float:
        return 0.5 * np.sum(self.k2 * np.abs(self.omega_hat) ** 2) / self.N ** 4

    def energy_dissipation(self) -> float:
        """粘性对能量的耗散率 = 2νZ（注意：不是 2νP，2νP 是拟涡能耗散率）。"""
        return 2.0 * self.cfg.nu * self.enstrophy()

    def drag_dissipation(self) -> float:
        """大尺度阻尼对能量的耗散率 = 2α·E_{k≤k_drag}。"""
        if self.cfg.alpha <= 0:
            return 0.0
        w = self.omega_hat
        m = (self.drag_mask > 0) & (self.k2 > 0)
        e_low = 0.5 * np.sum(np.abs(w[m]) ** 2 / self.k2[m]) / self.N ** 4
        return 2.0 * self.cfg.alpha * e_low

    def drag_enstrophy_dissipation(self) -> float:
        """大尺度阻尼对拟涡能的耗散率 = 2α·Z_{k≤k_drag}。"""
        if self.cfg.alpha <= 0:
            return 0.0
        m = self.drag_mask > 0
        z_low = 0.5 * np.sum(np.abs(self.omega_hat[m]) ** 2) / self.N ** 4
        return 2.0 * self.cfg.alpha * z_low

    def injection_rates(self) -> tuple[float, float]:
        """强迫的注入率 (ε_E, ε_Z) = (dE/dt, dZ/dt) 由 f 贡献的部分。

        E = 0.5 Σ|ω̂|²/k²/N⁴  =>  dE/dt|_f = Σ Re[ω̂* f̂]/k²/N⁴
        Z = 0.5 Σ|ω̂|²/N⁴     =>  dZ/dt|_f = Σ Re[ω̂* f̂]/N⁴
        """
        if self.f_hat is None:
            return 0.0, 0.0
        r = np.real(np.conj(self.omega_hat) * self.f_hat) / self.N ** 4
        nz = self.k2 > 0
        e_in = float(np.sum(r[nz] / self.k2[nz]))
        z_in = float(np.sum(r))
        return e_in, z_in

    def radial_spectrum(self) -> tuple[np.ndarray, np.ndarray]:
        """径向能谱 E(k)，按整数波数半径分箱（Σ_k E(k) = E）。

        分箱用 np.bincount 向量化。原来的 Python 循环要对每个 k 做一次
        (N,N) 布尔比较，N=256 时单次调用约 19 ms，标定里被调用 2500 次
        —— 这是纯浪费。改成 bincount 后是一次遍历，快约一个数量级。
        """
        w = self.omega_hat
        nz = self.k2 > 0
        ek = np.zeros_like(self.k2)
        ek[nz] = 0.5 * np.abs(w[nz]) ** 2 / self.k2[nz] / self.N ** 4

        kmax = int(self.N / 2)
        kr = np.round(self.k).ravel().astype(np.int64)
        # 2026-12-20 审计 F08：按严格半径 |k|<=N/2 判界，避免 Nyquist 角落模态混入
        inb = (kr >= 1) & (self.k.ravel() <= kmax)
        E = np.bincount(kr[inb], weights=ek.ravel()[inb], minlength=kmax + 1)
        return np.arange(kmax + 1), E

    def spectral_flux(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """非线性谱通量。

        Π(k) := (1/N⁴) · Σ_{|k'|≤k} Re[ ω̂*_{k'} · Ĵ_{k'} ]
          拟涡能通量 Π_Z：直接用上式
          能量通量   Π_E：上式再按 1/k'² 加权

        约定：Π(k) 为"由 |k'|≤k 的集合流向 |k'|>k 的集合"的净通量。
          - 二维湍流：拟涡能正向级联 => k > k_f 处 Π_Z > 0，惯性能区为平台
          - 能量逆向级联     => k > k_f 处 Π_E < 0
        自检：Σ_k Re[ω̂* Ĵ] = 0（非线性项只搬运不创造），故 Π_Z(全范围) ≈ 0。
        """
        w = self.omega_hat
        jac_hat = self._jacobian_hat(w)

        integrand = np.real(np.conj(w) * jac_hat) / self.N ** 4
        contrib_z = integrand
        contrib_e = np.zeros_like(integrand)
        nz = self.k2 > 0
        contrib_e[nz] = integrand[nz] / self.k2[nz]

        kr = np.round(self.k).ravel().astype(np.int64)
        kmax = int(self.N / 2)
        # 2026-12-20 审计 F08：严格半径判界（排除 Nyquist 角落模态与 k=0）
        inb = (kr >= 1) & (self.k.ravel() <= kmax)
        z_band = np.bincount(kr[inb], weights=contrib_z.ravel()[inb],
                             minlength=kmax + 1)
        e_band = np.bincount(kr[inb], weights=contrib_e.ravel()[inb],
                             minlength=kmax + 1)
        ks = np.arange(kmax + 1)
        return ks, np.cumsum(e_band), np.cumsum(z_band)

    def diagnostics(self) -> dict:
        return {
            "t": self.t,
            "steps": self.steps,
            "energy": self.energy(),
            "enstrophy": self.enstrophy(),
            "palinstrophy": self.palinstrophy(),
            "enstrophy_dissipation": 2.0 * self.cfg.nu * self.palinstrophy(),
            "omega_rms": float(np.sqrt(np.mean(np.fft.ifft2(self.omega_hat).real ** 2))),
            "isfinite": bool(np.all(np.isfinite(self.omega_hat))),
        }


# ------------------------------------------------------------ 数据工厂

def generate_trajectory(cfg: SolverConfig, n_steps_total: int, n_save: int,
                        k0: float = 4.0) -> dict:
    """生成一条轨迹：以等间隔保存 n_save 帧。

    返回 dict(fields=[n_save, N, N] 涡量场, times=[n_save], cfg=..., final=...)
    """
    sim = SpectralNS2D(cfg)
    sim.set_random_initial_condition(k0=k0, e_total=1.0)
    save_every = max(1, n_steps_total // (n_save - 1))
    fields, times = [], []
    for i in range(n_steps_total + 1):
        if i % save_every == 0:
            fields.append(np.fft.ifft2(sim.omega_hat).real.astype(np.float32))
            times.append(sim.t)
        if i < n_steps_total:
            sim.step()
    return {
        "fields": np.stack(fields[:n_save]),
        "times": np.asarray(times[:n_save]),
        "cfg": asdict(cfg),
        "final": sim.diagnostics(),
    }


# --------------------------------------------------- 强迫稳态标定（M0 核心）

def run_forced_calibration(N: int = 128, nu: float = 5e-4, dt: float = 1e-3,
                           k_force: float = 4.0, force_amp: float = 1.0,
                           alpha: float = 0.5, drag_kmax: float = 2.0,
                           n_spin: int = 6000, n_avg: int = 8000,
                           avg_stride: int = 20, seed: int = 0,
                           verbose: bool = True,
                           ckpt: str = "", ckpt_every: int = 20000) -> dict:
    """把二维强迫湍流跑到统计定常态，并标定谱通量仪器。

    标定判据见文件头的 C1–C9。返回一个包含全部标定量的 dict。

    **断点续跑**（ckpt / ckpt_every）：
    长跑动辄 5 小时，一旦关机、断电或误杀就得从零重来。2026-09-26 实际发生过一次
    （两个任务各跑到 24% 被杀，约 2.5 小时算力作废），故补上本能力。
    给定 ckpt 路径后，每 ckpt_every 步原子写一次完整状态；下次以同一 ckpt 启动即自动接续。
    求解器是确定性的（零场起、确定性强迫），所以续跑结果与不中断**完全等价**。
    配置不一致时会直接报错拒绝续跑——绝不允许用错配置拼出一条混合轨迹。
    """
    cfg = SolverConfig(N=N, nu=nu, dt=dt, k_force=k_force, force_amp=force_amp,
                       alpha=alpha, drag_kmax=drag_kmax, seed=seed)
    sim = SpectralNS2D(cfg)

    # ---------- 断点续跑：尝试加载
    kmax_pre = int(N / 2)
    stage, start_i = "spin", 0
    acc_z = np.zeros(kmax_pre + 1)
    acc_e = np.zeros(kmax_pre + 1)
    acc_ek = np.zeros(kmax_pre + 1)
    acc = {kk: 0.0 for kk in
           ("E", "Z", "P", "eps_w", "eps_E", "drag", "drag_z",
            "e_in", "z_in", "omega_rms")}
    n_avg_samples = 0
    spin_hist: list = []
    tail_hist: list = []

    if ckpt and os.path.exists(ckpt):
        with np.load(ckpt, allow_pickle=True) as z:
            meta = z["meta"].item()
            if (meta["cfg"] != asdict(cfg) or meta["n_spin"] != n_spin
                    or meta["n_avg"] != n_avg or meta["avg_stride"] != avg_stride):
                raise SystemExit(
                    "断点与本次配置不一致，拒绝续跑（避免拼出混合轨迹）：\n"
                    f"  断点 cfg={meta['cfg']}\n"
                    f"       n_spin={meta['n_spin']} n_avg={meta['n_avg']}"
                    f" avg_stride={meta['avg_stride']}\n"
                    f"  本次 cfg={asdict(cfg)}\n"
                    f"       n_spin={n_spin} n_avg={n_avg} avg_stride={avg_stride}\n"
                    f"要确实重跑，先删除 {ckpt}")
            sim.omega_hat = np.asarray(z["omega_hat"]).astype(np.complex128)
            stage = str(meta["stage"])
            start_i = int(meta["step"])
            n_avg_samples = int(meta["n_avg_samples"])
            spin_hist = list(meta["spin_hist"])
            tail_hist = list(meta["tail_hist"])
            acc = {k: float(v) for k, v in meta["acc"].items()}
            acc_z = np.asarray(z["acc_z"], dtype=float)
            acc_e = np.asarray(z["acc_e"], dtype=float)
            acc_ek = np.asarray(z["acc_ek"], dtype=float)
        if verbose:
            print(f"    [ckpt] 已从断点接续：阶段={stage}，该阶段已完成 {start_i} 步"
                  f"（配置校验通过）", flush=True)

    def save_ckpt(stage_now: str, step_now: int) -> None:
        """原子写检查点：先写 .tmp 再 os.replace，中途被杀也不会留下半个文件。"""
        if not ckpt:
            return
        tmp = ckpt + ".tmp"
        meta = {"cfg": asdict(cfg), "n_spin": n_spin, "n_avg": n_avg,
                "avg_stride": avg_stride, "stage": stage_now,
                "step": step_now, "n_avg_samples": n_avg_samples,
                "spin_hist": spin_hist, "tail_hist": tail_hist, "acc": acc}
        with open(tmp, "wb") as fh:
            np.savez(fh, meta=np.array(meta, dtype=object),
                     omega_hat=sim.omega_hat, acc_z=acc_z,
                     acc_e=acc_e, acc_ek=acc_ek)
        os.replace(tmp, ckpt)

    t0 = time.time()
    # 记录本次启动时的阶段与起点，仅用于把进度/ETA 算对（续跑时不能按绝对步数算）
    run_start_stage, run_start_i = stage, start_i

    # ---- 旋转上升（spin-up）：从零场起，让强迫建立湍流
    # 打印进度并 flush：上一次 4.5 小时的长跑全程零日志，既看不到进度、
    # 也无法判断是否卡死 —— 长任务必须可观测，这是硬要求。
    spin_every = max(1, n_spin // 40)   # 每 2.5% 打一条：N=256 时约 4.5 分钟一条
    if stage == "spin":
        for i in range(start_i, n_spin):
            sim.step()
            if (i + 1) % max(1, n_spin // 6) == 0:
                spin_hist.append(sim.diagnostics())
            if (i + 1) % spin_every == 0:
                el = time.time() - t0
                eta = el / max(i + 1 - start_i, 1) * (n_spin + n_avg - i - 1)
                print(f"    [spin] {i + 1}/{n_spin}  E={sim.energy():.4e}  "
                      f"Z={sim.enstrophy():.4e}  已用 {el:.0f}s  预计剩余 {eta:.0f}s",
                      flush=True)
            if ckpt and (i + 1) % ckpt_every == 0:
                save_ckpt("spin", i + 1)
        start_i = 0        # spin 阶段结束，avg 阶段索引归零

    # ---- 统计平均窗口
    #      累加器与样本数已在函数开头初始化、或由断点恢复，此处**绝不可重置**，
    #      否则续跑会丢掉已累计的统计样本。
    kmax = int(N / 2)
    avg_every = max(1, n_avg // 10)

    for i in range(start_i, n_avg):
        sim.step()
        if (i + 1) % avg_every == 0:
            el = time.time() - t0
            n_done = ((n_spin - run_start_i) if run_start_stage == "spin" else 0) \
                + (i + 1 - start_i)
            print(f"    [avg ] {i + 1}/{n_avg}  E={sim.energy():.4e}  "
                  f"已用 {el:.0f}s  预计剩余 "
                  f"{el / max(n_done, 1) * (n_avg - i - 1):.0f}s", flush=True)
        if (i + 1) % avg_stride == 0:
            ks, Pi_E, Pi_Z = sim.spectral_flux()
            ks_s, Ek = sim.radial_spectrum()
            e_in, z_in = sim.injection_rates()
            d = sim.diagnostics()

            acc_z += Pi_Z
            acc_e += Pi_E
            acc_ek += Ek
            acc["E"] += d["energy"]
            acc["Z"] += d["enstrophy"]
            acc["P"] += d["palinstrophy"]
            acc["eps_w"] += d["enstrophy_dissipation"]
            acc["eps_E"] += sim.energy_dissipation()
            acc["drag"] += sim.drag_dissipation()
            acc["drag_z"] += sim.drag_enstrophy_dissipation()
            acc["e_in"] += e_in
            acc["z_in"] += z_in
            acc["omega_rms"] += d["omega_rms"]
            n_avg_samples += 1
            tail_hist.append(d)
        # 检查点放在累加之后：保证"已记到第 i+1 步"与累加器内容严格一致
        if ckpt and (i + 1) % ckpt_every == 0:
            save_ckpt("avg", i + 1)

    wall = time.time() - t0
    ns = max(n_avg_samples, 1)
    Pi_Z_mean = acc_z / ns
    Pi_E_mean = acc_e / ns
    Ek_mean = acc_ek / ns
    mean = {k: float(v) / ns for k, v in acc.items()}

    # ---- C5 统计定常：平均窗口前半段与后半段的 E 均值之差（相对）
    #      用半窗对比而非线性拟合斜率：二维湍流的能量本身有大幅低频涨落，
    #      拟合斜率会把正常涨落误判成未收敛。
    E_series = np.array([h["energy"] for h in tail_hist])
    if E_series.size >= 4:
        half = E_series.size // 2
        m1, m2 = E_series[:half].mean(), E_series[half:].mean()
        drift_over_window = float((m2 - m1) / max(0.5 * (m1 + m2), 1e-30))
    else:
        drift_over_window = float("nan")

    # ---- 耗散波数 k_nu：从 Π_Z 峰值向上扫描，首次跌到峰值 50% 以下的波数。
    #      必须先算：C2/C3/C4/C8 的窗口都要用它。
    #      不用"耗散谱 νk²E(k) 的 argmax"：当能谱陡于 k^-2 时后者会退化到强迫尺度，
    #      给出 k_nu = k_f 这种无信息的结果。
    kf_int = int(round(k_force))
    k_up = int(min(kmax, np.floor(sim.kcut)))
    kcut_int = k_up
    k_nu = 0
    kpk_all = int(np.argmax(Pi_Z_mean)) if Pi_Z_mean.size else 0
    if Pi_Z_mean.size > 0 and np.nanmax(Pi_Z_mean) > 0:
        thr_half = 0.5 * float(Pi_Z_mean[kpk_all])
        k_nu = kcut_int
        for kk in range(kpk_all, kmax + 1):
            if Pi_Z_mean[kk] < thr_half:
                k_nu = kk
                break
    inertial_width = k_nu / max(k_force, 1e-9) if k_nu > 0 else float("nan")

    # 标准惯性能区窗口：掐掉强迫区 [k_f, 2k_f) 与耗散区 (0.8 k_nu, k_nu]。
    # 【2026-09-26 修订】原实现用"平台带宽"当拟合窗口，导致 C4 只在 k∈[8,11] 这 4 个
    #   波数上拟合，既窄又不覆盖真实惯性能区。现改为由 k_f 与 k_nu 直接定义，
    #   与湍流文献的惯性能区惯例一致，且窗口与结果一并输出以便复核。
    ir_lo = max(2 * kf_int, 2)
    ir_hi = int(max(ir_lo + 2,
                    min(int(round(0.8 * k_nu)) if k_nu > 0 else kmax - 1, kmax - 1)))

    # ---- C2 平台幅值：Π_Z 峰值附近（≥90% 峰值）的中位数 / 2νP。
    #      注意：这只检验「通量量级 ≈ 耗散率」，**不检验平坦度**（平坦度见 C8）。
    #      【2026-09-26 注】k_f=4 那次它给出带宽只有 3 个波数（k∈[5,7]），
    #      说明"±10% 峰值带"是个宽松的定义；故另立 C8 直接量平坦度。
    plateau_ratio = float("nan")
    plateau = float("nan")
    lo, hi = ir_lo, ir_hi
    pos = Pi_Z_mean[kf_int:k_up + 1]
    if pos.size > 0 and np.nanmax(pos) > 0:
        peak = float(np.nanmax(pos))
        sel = np.where(pos >= 0.9 * peak)[0]
        plateau = float(np.median(pos[sel]))
        lo, hi = kf_int + int(sel.min()), kf_int + int(sel.max())
        if mean["eps_w"] > 0:
            plateau_ratio = plateau / mean["eps_w"]

    # ---- C8 平台平坦度：标准惯性能区上 Π_Z 相对其均值的最大单侧包络。
    #      这才是"平台"的物理内容。同时报出 [k_f, k_nu] 全区间包络：
    #      全区间必然更大（两端分别受强迫与耗散污染），给出它可让读者自行复核，
    #      避免"只报有利窗口"的嫌疑。
    def _envelope(seg: np.ndarray) -> float:
        if seg.size < 3:
            return float("nan")
        m = float(seg.mean())
        if abs(m) < 1e-30:
            return float("nan")
        return float(max((seg.max() - m) / abs(m), (m - seg.min()) / abs(m)))

    flux_envelope = _envelope(Pi_Z_mean[ir_lo:ir_hi + 1])
    flux_envelope_full = _envelope(
        Pi_Z_mean[kf_int:k_nu + 1] if k_nu > kf_int + 1 else Pi_Z_mean[0:0])

    # ---- C4 能谱斜率：在标准惯性能区上做 log-log 拟合（窗口见 ir_lo/ir_hi）
    kk_fit = np.arange(ir_lo, ir_hi + 1)
    good = (Ek_mean[kk_fit] > 0)
    slope_npts = int(good.sum())
    if slope_npts >= 3:
        slope_ek = float(np.polyfit(np.log(kk_fit[good]),
                                    np.log(Ek_mean[kk_fit][good]), 1)[0])
    else:
        slope_ek = float("nan")

    # ---- C3 能量逆向级联：强迫尺度之上，能量通量必须**远小于**拟涡能通量。
    #      【2026-09-26 修订】原判据要求 Π_E < 0（严格负）。实测 Π_E 量级只有 Π_Z 的
    #      1e-3，符号在强迫尺度之上微正——这是有限分辨率下的正常现象，用严格符号卡它
    #      是把判据定得过严。改为量级判据：|Π_E| / Π_Z < 5%。
    e_slice = Pi_E_mean[ir_lo:ir_hi + 1]
    e_flux_mid = float(np.median(e_slice)) if e_slice.size else float("nan")
    pe_over_pz = abs(e_flux_mid) / max(abs(plateau), 1e-30)

    # ---- C1 全局守恒
    flux_residual = float(Pi_Z_mean[-1])

    # ---- C6 能量收支闭合：ε_E ≈ 2νZ + 2αE_low（定常态的基本一致性检验）
    e_budget = mean["e_in"] - mean["eps_E"] - mean["drag"]
    e_budget_rel = e_budget / max(abs(mean["e_in"]), 1e-30)

    # ---- C7 拟涡能收支闭合：ε_Z ≈ 2νP + 2αZ_low
    z_budget = mean["z_in"] - mean["eps_w"] - mean["drag_z"]
    z_budget_rel = z_budget / max(abs(mean["z_in"]), 1e-30)

    C1 = bool(abs(flux_residual) < 1e-9 * max(abs(mean["eps_w"]), 1e-12) + 1e-14)
    C2 = bool(np.isfinite(plateau_ratio) and 0.8 <= plateau_ratio <= 1.2)
    C3 = bool(np.isfinite(pe_over_pz) and pe_over_pz < 0.05)
    # C4：严格的 k^-3 目标。在有限尺度分离下几乎不可能命中，故它只作"报告项"，
    #     其门槛单独由 C9 承担。**不要为了让结果好看而放宽它。**
    C4 = bool(np.isfinite(slope_ek) and -3.5 <= slope_ek <= -2.5)
    C5 = bool(np.isfinite(drift_over_window) and abs(drift_over_window) < 0.05)
    C6 = bool(np.isfinite(e_budget_rel) and abs(e_budget_rel) < 0.10)
    # C7：分辨率余量 —— 耗散尺度必须在网格内，且惯性能区至少 3 倍宽
    C7 = bool(k_nu > 0 and k_nu <= kcut_int / 2 and inertial_width >= 3.0)
    # C8：通量平坦度 —— 标准惯性能区内包络 ≤ ±25%
    C8 = bool(np.isfinite(flux_envelope) and flux_envelope <= 0.25)
    # C9：级联已发育 —— 斜率须落在 [-5, -2.5]。这条用来区分"真级联"与"耗散滚降"
    #     （N=128 时实测 −5.9~−6.2，正是后者）。它是 C4 的宽松替代门槛。
    C9 = bool(np.isfinite(slope_ek) and -5.0 <= slope_ek <= -2.5)

    # 参考态是否可用于后续比较研究：由上面七条共同决定，C3/C4 只作报告项。
    accepted = bool(C1 and C2 and C5 and C6 and C7 and C8 and C9)

    result = {
        "config": asdict(cfg),
        "n_spin": n_spin, "n_avg": n_avg, "avg_samples": n_avg_samples,
        "wall_s": wall, "ms_per_step": wall / max(n_spin + n_avg, 1) * 1e3,
        "mean": mean,
        "E_drift_over_window": drift_over_window,
        "flux_residual": flux_residual,
        "Pi_Z_plateau": plateau,
        "plateau_over_dissipation": plateau_ratio,
        "k_band_lo": lo, "k_band_hi": hi,
        "spectrum_slope": slope_ek,
        "spectrum_slope_npts": slope_npts,
        "Pi_E_mid": e_flux_mid,
        "Pi_E_over_Pi_Z": pe_over_pz,
        "energy_budget_residual": e_budget,
        "energy_budget_residual_rel": e_budget_rel,
        "enstrophy_budget_residual": z_budget,
        "enstrophy_budget_residual_rel": z_budget_rel,
        "k_nu": k_nu,
        "k_cut": kcut_int,
        "inertial_width": inertial_width,
        "ir_lo": ir_lo, "ir_hi": ir_hi,
        "flux_envelope": flux_envelope,
        "flux_envelope_full": flux_envelope_full,
        "checks": {"C1_global": C1, "C2_plateau": C2, "C3_inverse": C3,
                   "C4_slope": C4, "C5_steady": C5, "C6_ebudget": C6,
                   "C7_resolution": C7, "C8_flatness": C8, "C9_cascade": C9},
        "reference_state_accepted": accepted,
        "_Pi_Z": Pi_Z_mean, "_Pi_E": Pi_E_mean, "_Ek": Ek_mean,
        "_spin_tail": spin_hist[-1] if spin_hist else None,
        # 定常态场快照（下划线前缀 → 不写进 JSON）。训练数据必须从这里出发生成：
        # 从零场重跑到定常态要 2 小时，而一份快照只有 1 MB。
        "_omega_hat": sim.omega_hat,
        # 快照那一刻的真实统计量（不能用 avg 窗口的均值：--avg 0 时那是空的）
        "_snapshot_stats": sim.diagnostics(),
    }

    if verbose:
        cf = result["config"]
        print(f"--- forced calibration  N={N} nu={nu:g} k_f={k_force:g} "
              f"amp={force_amp:g} alpha={alpha:g} dt={dt:g} ---")
        print(f"耗时               : {wall:.1f} s  "
              f"({result['ms_per_step']:.3f} ms/step, {n_spin}+{n_avg} 步)")
        print(f"定常态 <E>=<Z>=    : {mean['E']:.4e}  {mean['Z']:.4e}")
        print(f"涡量 rms           : {mean['omega_rms']:.4e}")
        print(f"强迫注入 ε_E / ε_Z : {mean['e_in']:.4e}  /  {mean['z_in']:.4e}")
        print(f"粘性拟涡能耗散 2ν<P>: {mean['eps_w']:.4e}   (这才是与 Π_Z 平台对照的量)")
        print(f"粘性能量耗散 2ν<Z> : {mean['eps_E']:.4e}")
        print(f"大尺度阻尼 2αE_low : {mean['drag']:.4e}")
        print(f"C6 能量收支残差    : {e_budget:.4e}  (相对 {e_budget_rel:+.2%})   -> "
              f"{'PASS' if C6 else 'FAIL'}")
        print(f"C7 拟涡能收支残差  : {z_budget:.4e}  (相对 {z_budget_rel:+.2%})")
        print(f"C7 耗散波数 k_nu   : {k_nu}   k_cut={kcut_int}   "
              f"惯性能区宽度 {inertial_width:.2f}×   -> "
              f"{'PASS' if C7 else 'FAIL'}")
        print(f"C1 Σ Π_Z (≈0)      : {flux_residual:.3e}   -> "
              f"{'PASS' if C1 else 'FAIL'}")
        print(f"C2 平台幅值/耗散率 : {plateau:.4e} / {mean['eps_w']:.4e} = "
              f"{plateau_ratio:.3f}   (仅检验幅值)     -> "
              f"{'PASS' if C2 else 'FAIL'}")
        print(f"C8 平台平坦度      : 惯性能区 k∈[{ir_lo},{ir_hi}] 包络 ±{flux_envelope:.1%}"
              f"   (全区间 k∈[{kf_int},{k_nu}] 为 ±{flux_envelope_full:.1%})  -> "
              f"{'PASS' if C8 else 'FAIL'}")
        print(f"C9 级联已发育      : 斜率 ∈ [-5,-2.5] 判据   -> "
              f"{'PASS' if C9 else 'FAIL'}")
        print(f"C4 能谱斜率(k^-3)  : {slope_ek:.3f}  窗口 k∈[{ir_lo},{ir_hi}] "
              f"({slope_npts} 点)   目标 -3     -> "
              f"{'PASS' if C4 else 'FAIL'}  [报告项，非门槛]")
        print(f"C3 Π_E 量级        : {e_flux_mid:+.4e}   |Π_E|/Π_Z = {pe_over_pz:.2e} "
              f"(应 ≪1)   -> {'PASS' if C3 else 'FAIL'}")
        print(f"C5 半窗 E 相对差   : {drift_over_window:+.4f}   -> "
              f"{'PASS' if C5 else 'FAIL'}")
        print(f"参考态判定         : "
              f"{'ACCEPTED（可用于比较研究）' if accepted else 'NOT ACCEPTED'}")
        print(f"有限性             : "
              f"{'OK' if sim.diagnostics()['isfinite'] else 'FAIL'}")
        npr = min(kmax, 24)
        print("E(k)  k=1..%d :" % npr,
              " ".join(f"{Ek_mean[k]:.2e}" for k in range(1, npr + 1)))
        print("Pi_Z  k=1..%d :" % npr,
              " ".join(f"{Pi_Z_mean[k]:.2e}" for k in range(1, npr + 1)))

    return result


# ------------------------------------------------------------- 自检

def run_smoke_test(N: int = 64, n_steps: int = 400, nu: float = 0.0,
                   verbose: bool = True) -> dict:
    """冒烟测试：跑一小段，检查稳定性和守恒自检项（衰减湍流，无强迫）。"""
    cfg = SolverConfig(N=N, nu=nu, dt=5e-4)
    sim = SpectralNS2D(cfg)
    sim.set_random_initial_condition(k0=4.0, e_total=1.0)

    field0 = np.fft.ifft2(sim.omega_hat).real.copy()
    d0 = sim.diagnostics()
    t0 = time.time()
    hist = []
    for i in range(n_steps):
        sim.step()
        if (i + 1) % max(1, n_steps // 5) == 0:
            hist.append(sim.diagnostics())
    wall = time.time() - t0
    d1 = sim.diagnostics()

    ks, Pi_E, Pi_Z = sim.spectral_flux()
    ks_s, E_spec = sim.radial_spectrum()

    field1 = np.fft.ifft2(sim.omega_hat).real
    field_change = float(np.linalg.norm(field1 - field0) / np.linalg.norm(field0))

    e_drift = abs(d1["energy"] - d0["energy"]) / d0["energy"]
    z_drift = abs(d1["enstrophy"] - d0["enstrophy"]) / d0["enstrophy"]
    flux_total = float(Pi_Z[-1])

    mid = Pi_Z[N // 8:N // 3]
    plateau = float(mid.mean())
    eps_z = float(d1["enstrophy_dissipation"])
    ratio = plateau / eps_z if eps_z > 0 else float("nan")

    if verbose:
        print(f"--- smoke test  N={N}  steps={n_steps}  nu={nu} ---")
        print(f"单步均耗时         : {wall / n_steps * 1e3:.3f} ms  (总计 {wall:.2f} s)")
        print(f"E  初值 / 末值     : {d0['energy']:.6e} -> {d1['energy']:.6e}")
        print(f"Z  初值 / 末值     : {d0['enstrophy']:.6e} -> {d1['enstrophy']:.6e}")
        print(f"E  相对漂移        : {e_drift:.3e}   (无粘时应为时间积分误差量级)")
        print(f"Z  相对漂移        : {z_drift:.3e}")
        print(f"场变化幅度 ||dω||/||ω||: {field_change:.3e}   (应远大于 0，否则非线性项没生效)")
        print(f"Σ Π_Z (应 ≈ 0)     : {flux_total:.3e}")
        print(f"Π_Z 中段均值        : {plateau:.3e}")
        print(f"拟涡能耗散率 2νP    : {eps_z:.3e}")
        print(f"平台 / 耗散率       : {ratio:.3f}   (衰减湍流下未收敛属正常，见 forced 模式)")
        print(f"Π_E 中段均值(应<0)  : {Pi_E[N // 8:N // 3].mean():.3e}  (能量逆向级联)")
        print(f"能谱峰值波数        : k={int(np.argmax(E_spec[1:]) + 1)}")
        print(f"有限性检查         : {'OK' if d1['isfinite'] else 'FAIL'}")
        print("轨迹能量序列        :", " ".join(f"{h['energy']:.4e}" for h in hist))

    return {
        "N": N, "steps": n_steps, "nu": nu,
        "ms_per_step": wall / n_steps * 1e3,
        "E_drift": e_drift, "Z_drift": z_drift,
        "field_change": field_change,
        "flux_residual": flux_total,
        "flux_plateau": plateau,
        "enstrophy_dissipation": eps_z,
        "plateau_over_dissipation": ratio,
        "finite": d1["isfinite"],
        "final": d1,
    }


def run_reference(N: int = 128, n_steps: int = 2000, nu: float = 1e-4,
                  verbose: bool = True) -> dict:
    """单条参考轨迹的计时与质量评估，用于估算数据工厂的产出预算。"""
    cfg = SolverConfig(N=N, nu=nu, dt=5e-4, seed=1)
    t0 = time.time()
    traj = generate_trajectory(cfg, n_steps_total=n_steps, n_save=21, k0=4.0)
    wall = time.time() - t0
    if verbose:
        print(f"--- reference  N={N}  steps={n_steps}  nu={nu} ---")
        print(f"总耗时             : {wall:.1f} s  ({wall / n_steps * 1e3:.3f} ms/step)")
        print(f"保存帧             : {traj['fields'].shape}")
        print(f"末态               : {json.dumps(traj['final'], indent=None)}")
        print(f"单条外推预算       : 生成 100 条需 {wall * 100 / 3600:.2f} CPU 小时")
    return {"wall_s": wall, "shape": traj["fields"].shape, "final": traj["final"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="二维 NS 伪谱求解器 / 数据工厂")
    ap.add_argument("--mode", choices=["smoke", "reference", "forced", "save"],
                    default="smoke")
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--nu", type=float, default=0.0)
    ap.add_argument("--dt", type=float, default=5e-4)
    ap.add_argument("--force-amp", type=float, default=1.0)
    ap.add_argument("--force-k", type=float, default=4.0)
    ap.add_argument("--drag", type=float, default=0.5)
    ap.add_argument("--drag-k", type=float, default=2.0)
    ap.add_argument("--spin", type=int, default=6000)
    ap.add_argument("--avg", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=str, default="", help="把标定结果写入该路径")
    ap.add_argument("--ckpt", type=str, default="",
                    help="断点续跑：每 --ckpt-every 步原子写一次完整状态；"
                         "以同一路径重启即自动接续。跑完自动清理")
    ap.add_argument("--ckpt-every", dest="ckpt_every", type=int, default=20000,
                    help="检查点间隔（步）。默认 20000，N=256 约 22 分钟一次")
    ap.add_argument("--save-state", dest="save_state", type=str, default="",
                    help="跑完把定常态场快照存入该路径（训练数据必须从这里出发，"
                         "而不是从零场重跑）。只需快照时可用 --avg 0 跳过统计窗口")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.mode == "smoke":
        run_smoke_test(N=args.N, n_steps=args.steps, nu=args.nu)
    elif args.mode == "reference":
        run_reference(N=args.N, n_steps=args.steps, nu=args.nu)
    elif args.mode == "forced":
        res = run_forced_calibration(
            N=args.N, nu=args.nu, dt=args.dt, k_force=args.force_k,
            force_amp=args.force_amp, alpha=args.drag, drag_kmax=args.drag_k,
            n_spin=args.spin, n_avg=args.avg, seed=args.seed,
            ckpt=args.ckpt, ckpt_every=args.ckpt_every)
        if args.json:
            # 曲线数组一并落盘：判据的窗口随时可能复核，没有原始曲线就只能重跑。
            keep_arrays = ("_Pi_Z", "_Pi_E", "_Ek")
            slim = {}
            for k, v in res.items():
                if k in keep_arrays:
                    slim[k.lstrip("_")] = [float(x) for x in np.asarray(v)]
                elif not k.startswith("_"):
                    slim[k] = v
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(slim, fh, indent=2, ensure_ascii=False)
            print(f"标定结果已写入 -> {args.json}")
        # 跑完即清理检查点：结果已落盘，留着只会让下次启动误判为"可续跑"
        if args.ckpt and os.path.exists(args.ckpt):
            os.remove(args.ckpt)
            print(f"检查点已清理 -> {args.ckpt}")
        # 定常态场快照：训练数据集的起点。从零场重跑到定常态要 2 小时，
        # 而一份快照只有约 1 MB —— 必须存下来。
        if args.save_state:
            snap = res["_snapshot_stats"]
            np.savez(args.save_state,
                     omega_hat=res["_omega_hat"],
                     meta=np.array({"config": res["config"],
                                    "n_spin": res["n_spin"],
                                    "n_avg": res["n_avg"],
                                    "snapshot_E": snap["energy"],
                                    "snapshot_Z": snap["enstrophy"],
                                    "snapshot_omega_rms": snap["omega_rms"],
                                    "k_nu": res["k_nu"],
                                    "k_cut": res["k_cut"]}, dtype=object))
            print(f"定常态场快照已写入 -> {args.save_state}")
            print(f"  快照那一时刻：E={snap['energy']:.4e}  "
                  f"Z={snap['enstrophy']:.4e}  ω_rms={snap['omega_rms']:.4e}")
    else:
        cfg = SolverConfig(N=args.N, nu=args.nu, seed=0)
        traj = generate_trajectory(cfg, n_steps_total=args.steps, n_save=21)
        path = args.out or f"traj_N{args.N}_nu{args.nu:g}.npz"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, **{k: v for k, v in traj.items()
                                     if k in ("fields", "times")})
        print(f"saved -> {path}  shape={traj['fields'].shape}")
