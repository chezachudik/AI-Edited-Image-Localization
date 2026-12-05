"""U-Net/FPN decoder and RGB/noise feature fusion."""

import torch
import torch.nn.functional as F
from torch import nn


def conv_bn_relu(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    """3x3 conv, batch norm, ReLU."""
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNetDecoder(nn.Module):
    """Upsamples the deepest feature, fusing each shallower skip feature; output is at 1/4 resolution."""

    def __init__(self, enc_channels: list[int], dec_channels: list[int]):
        super().__init__()
        if len(dec_channels) != len(enc_channels) - 1:
            raise ValueError(f"Need {len(enc_channels) - 1} decoder channels, got {dec_channels}")
        blocks, cin = [], enc_channels[-1]
        for skip, cout in zip(reversed(enc_channels[:-1]), dec_channels):
            blocks.append(nn.Sequential(conv_bn_relu(cin + skip, cout), conv_bn_relu(cout, cout)))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.out_channels = cin

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        x = feats[-1]
        for block, skip in zip(self.blocks, reversed(feats[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        return x
