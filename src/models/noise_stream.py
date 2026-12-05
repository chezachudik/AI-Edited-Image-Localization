"""Forensic noise stream: SRM fixed filters + Bayar constrained conv."""

import torch
import torch.nn.functional as F
from torch import nn

from src.models.decoder import conv_bn_relu

# Three classic SRM high-pass kernels (Fridrich & Kodovsky, 2012), each with its normaliser.
SRM_KERNELS = [
    ([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]], 4),
    ([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], 12),
    ([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], 2),
]


class BayarConv(nn.Module):
    """5x5 conv constrained to predict each pixel from its neighbours (Bayar & Stamm, 2016)."""

    def __init__(self, channels: int = 3):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(channels, channels, 5, 5))
        center = torch.zeros(1, 1, 5, 5)
        center[..., 2, 2] = 1
        self.register_buffer("center", center, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight * (1 - self.center)
        w = w / (w.sum(dim=(2, 3), keepdim=True) + 1e-8) - self.center  # neighbours sum to 1, centre is -1
        return F.conv2d(x, w, padding=2)


class NoiseStream(nn.Module):
    """Turns an RGB image in [0, 1] into noise-residual features at 1/4 and 1/8 resolution."""

    def __init__(self, channels: list[int]):
        super().__init__()
        srm = torch.stack([torch.tensor(k, dtype=torch.float32) / n for k, n in SRM_KERNELS])
        self.register_buffer("srm", srm[:, None].repeat(3, 1, 1, 1), persistent=False)  # 3 kernels per RGB channel
        self.bayar = BayarConv(3)
        c4, c8 = channels
        self.down = nn.Sequential(nn.BatchNorm2d(12), conv_bn_relu(12, c4, 2), conv_bn_relu(c4, c4, 2))
        self.down8 = conv_bn_relu(c4, c8, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = torch.cat([F.conv2d(x, self.srm, padding=2, groups=3), self.bayar(x)], dim=1)
        f4 = self.down(residual)
        return f4, self.down8(f4)
