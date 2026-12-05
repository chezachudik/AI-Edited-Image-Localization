"""Output heads: mask, edge, and image-level 'edited?' head."""

from torch import nn

from src.models.decoder import conv_bn_relu


def pixel_head(cin: int) -> nn.Sequential:
    """Per-pixel logit (used for the mask and edge outputs)."""
    return nn.Sequential(conv_bn_relu(cin, cin), nn.Conv2d(cin, 1, 1))


def image_head(cin: int) -> nn.Sequential:
    """One 'is this image edited?' logit from the deepest feature map."""
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(cin, 1))
