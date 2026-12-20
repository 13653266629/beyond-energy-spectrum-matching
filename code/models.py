"""FNO2d —— CFS 项目的基线骨干网络。

为什么单独成一个模块：
  - probe_vram.py 与 train.py 都需要同一个实现，避免"两份 FNO、两种行为"。
  - 谱路径有一个必须打的 bf16 补丁（见下），值得集中在一处并加注释。

【bf16 的硬钉子】torch 2.5.1 + cu121 实测：在 autocast 下，上游 Conv2d 会把输入
降为 bf16，随后 torch.fft.rfft2 直接抛 `Unsupported dtype BFloat16`。
修法是让谱路径显式退出 autocast 并转回 fp32——不可省。
代价：复谱卷积仍走 fp32，因此 bf16 只省约 20% 显存（实测），不是理论上的 50%。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """二维谱卷积：只在最低 modes×modes 个模态上做复权重乘法。

    modes 在 forward 里会按 N//2 截断，因此同一模型可在不同网格上调用。
    """

    def __init__(self, in_ch: int, out_ch: int, modes: int):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (in_ch * out_ch)
        self.w = nn.Parameter(
            scale * torch.rand(in_ch, out_ch, modes, modes, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, N, _ = x.shape
        m = min(self.modes, N // 2)
        # 谱路径必须在 fp32 下执行，否则 autocast(bf16) 会在这里炸掉
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = torch.fft.rfft2(x.float())
            out = torch.zeros_like(xf)
            # ⚠️ 不用 torch.einsum：确定性模式下会报
            #    「Deterministic behavior was enabled with either ...」
            #    ⇒ 改用等价的 matmul 形式（2026-10-06 加入，为可复现性）。
            #    einsum("bixy,ioxy->boxy") 等价于对每个 (x,y) 做一次 [C]·[C,O] 乘法。
            # 以 (x,y) 作为 batch 维，B 放在矩阵维 —— 这样广播天然匹配。
            xa = xf[:, :, :m, :m].permute(2, 3, 0, 1)          # [m, m, B, C]
            wa = self.w[:, :, :m, :m].permute(2, 3, 0, 1)      # [m, m, C, O]
            out[:, :, :m, :m] = (xa @ wa).permute(2, 3, 0, 1)  # [B, O, m, m]
            return torch.fft.irfft2(out, s=(N, N))


class FNO2d(nn.Module):
    """4 层 FNO，用作 CFS 的唯一骨干（自变量只留给"约束方式"，不留给架构）。"""

    def __init__(self, modes: int = 16, width: int = 32, n_layers: int = 4,
                 in_ch: int = 1, out_ch: int = 1, ckpt: bool = False):
        super().__init__()
        self.ckpt = ckpt
        self.modes, self.width, self.n_layers = modes, width, n_layers
        self.lift = nn.Conv2d(in_ch, width, 1)
        self.spectral = nn.ModuleList(
            [SpectralConv2d(width, width, modes) for _ in range(n_layers)])
        self.pointwise = nn.ModuleList(
            [nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        self.project = nn.Sequential(
            nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, out_ch, 1))

    def _block(self, x, sc, pw):
        return F.gelu(sc(x) + pw(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        for sc, pw in zip(self.spectral, self.pointwise):
            if self.ckpt:
                h = torch.utils.checkpoint.checkpoint(self._block, h, sc, pw,
                                                      use_reentrant=False)
            else:
                h = self._block(h, sc, pw)
        return self.project(h)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class CNN2d(nn.Module):
    """Non-spectral control: a fully local 3x3 convolutional stack (6 conv layers, width w).

    Lifted from nature4 audit_lib.CNN2d (46,849 parameters at width=32) to serve as the
    second-architecture control for C&F (E7/B1).  No Fourier operations anywhere.
    """

    def __init__(self, width: int = 32, depth: int = 6, in_ch: int = 1, out_ch: int = 1):
        super().__init__()
        self.ckpt = False
        layers = [nn.Conv2d(in_ch, width, 3, padding=1), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.GELU()]
        layers += [nn.Conv2d(width, out_ch, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
