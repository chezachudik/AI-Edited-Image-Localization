"""torchvision backbones returning multi-scale features."""

import torch
import torchvision.models as tvm
from torch import nn

SUPPORTED = ("resnet34", "resnet50", "convnext_tiny", "convnext_small")


class Encoder(nn.Module):
    """Wraps a torchvision backbone and returns features at 1/4, 1/8, 1/16 and 1/32 resolution."""

    def __init__(self, name: str, pretrained: bool):
        super().__init__()
        if name not in SUPPORTED:
            raise ValueError(f"Unknown encoder {name!r}; choose from {SUPPORTED}")
        net = getattr(tvm, name)(weights="DEFAULT" if pretrained else None)
        if name.startswith("resnet"):
            stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
            stages = [stem, net.layer2, net.layer3, net.layer4]
        else:  # convnext: features = [stem, stage1, down, stage2, down, stage3, down, stage4]
            f = net.features
            stages = [nn.Sequential(f[0], f[1]), nn.Sequential(f[2], f[3]), nn.Sequential(f[4], f[5]), nn.Sequential(f[6], f[7])]
        self.stages = nn.ModuleList(stages)
        self.channels = self._probe_channels()

    def _probe_channels(self) -> list[int]:
        """Run a tiny input once to read each stage's channel count (eval mode keeps BN stats intact)."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            channels = [f.shape[1] for f in self(torch.zeros(1, 3, 64, 64))]
        self.train(was_training)
        return channels

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats
