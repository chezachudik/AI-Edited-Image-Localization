"""Full model wiring encoders, noise stream, decoder and heads."""

import torch
import torch.nn.functional as F
from torch import nn

from src.models.decoder import UNetDecoder
from src.models.encoders import Encoder
from src.models.heads import image_head, pixel_head
from src.models.noise_stream import NoiseStream

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Net(nn.Module):
    """RGB encoder (+ optional noise stream) -> U-Net decoder -> mask, optional edge and image-level logits."""

    def __init__(self, cfg: dict, pretrained: bool):
        super().__init__()
        self.encoder = Encoder(cfg["encoder"], pretrained)
        channels = list(self.encoder.channels)
        self.noise = NoiseStream(cfg["noise_channels"]) if cfg["noise_stream"] else None
        if self.noise is not None:
            channels[0] += cfg["noise_channels"][0]
            channels[1] += cfg["noise_channels"][1]
        self.decoder = UNetDecoder(channels, cfg["decoder_channels"])
        self.mask_head = pixel_head(self.decoder.out_channels)
        self.edge_head = pixel_head(self.decoder.out_channels) if cfg["edge_head"] else None
        self.cls_head = image_head(self.encoder.channels[-1]) if cfg["cls_head"] else None
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """`x` is RGB in [0, 1], shape (B, 3, H, W). Returns logits; masks come back at (H, W)."""
        feats = self.encoder((x - self.mean) / self.std)
        if self.noise is not None:  # the noise stream sees raw pixels, not ImageNet-normalised ones
            for i, nf in enumerate(self.noise(x)):
                nf = F.interpolate(nf, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
                feats[i] = torch.cat([feats[i], nf], dim=1)
        y = self.decoder(feats)

        def full_res(t: torch.Tensor) -> torch.Tensor:
            return F.interpolate(t, size=x.shape[-2:], mode="bilinear", align_corners=False)

        out = {"mask": full_res(self.mask_head(y))}
        if self.edge_head is not None:
            out["edge"] = full_res(self.edge_head(y))
        if self.cls_head is not None:
            out["cls"] = self.cls_head(feats[-1]).squeeze(1)
        return out
