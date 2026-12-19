"""FNO2d: the baseline backbone used by the training and evaluation scripts.

The module is kept separate so that train.py, eval_free.py and the diagnostic
scripts share one implementation. The spectral path has an fp32 guard: under
autocast, Conv2d may cast the input to bf16, and torch.fft does not accept
bf16, so the spectral branch exits autocast and casts back to fp32.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """Two-dimensional spectral convolution on the lowest modes."""

    def __init__(self, in_ch: int, out_ch: int, modes: int):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (in_ch * out_ch)
        self.w = nn.Parameter(
            scale * torch.rand(in_ch, out_ch, modes, modes, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, N, _ = x.shape
        m = min(self.modes, N // 2)
        # The spectral path must run in fp32; autocast(bf16) otherwise fails here.
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = torch.fft.rfft2(x.float())
            out = torch.zeros_like(xf)
            # Do not use torch.einsum here: deterministic mode raises an error
            # for this contraction, so the equivalent matmul form is used.
            xa = xf[:, :, :m, :m].permute(2, 3, 0, 1)          # [m, m, B, C]
            wa = self.w[:, :, :m, :m].permute(2, 3, 0, 1)      # [m, m, C, O]
            out[:, :, :m, :m] = (xa @ wa).permute(2, 3, 0, 1)  # [B, O, m, m]
            return torch.fft.irfft2(out, s=(N, N))


class FNO2d(nn.Module):
    """Four-layer FNO used as the single backbone for all arms."""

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
