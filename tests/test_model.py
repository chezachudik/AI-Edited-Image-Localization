"""Tests: output shapes, arbitrary input sizes, CPU forward pass."""

import pytest
import torch

from src.models import build_model

BASE = {"encoder": "resnet34", "pretrained": False, "decoder_channels": [64, 32, 16], "noise_stream": False,
        "noise_channels": [8, 16], "edge_head": False, "cls_head": False}


@pytest.mark.parametrize("encoder", ["resnet34", "convnext_tiny"])
@pytest.mark.parametrize("extras", [False, True])
def test_shapes(encoder, extras):
    cfg = {**BASE, "encoder": encoder, "noise_stream": extras, "edge_head": extras, "cls_head": extras}
    model = build_model(cfg).eval()
    with torch.no_grad():
        out = model(torch.rand(2, 3, 70, 90))  # deliberately not a multiple of 32
    assert out["mask"].shape == (2, 1, 70, 90)
    assert ("edge" in out) == extras and ("cls" in out) == extras
    if extras:
        assert out["edge"].shape == (2, 1, 70, 90) and out["cls"].shape == (2,)


def test_unknown_encoder_raises():
    with pytest.raises(ValueError):
        build_model({**BASE, "encoder": "vgg16"})


def test_backward_runs():
    model = build_model({**BASE, "noise_stream": True, "cls_head": True})
    out = model(torch.rand(2, 3, 64, 64))
    (out["mask"].mean() + out["cls"].mean()).backward()
    assert model.noise.bayar.weight.grad is not None
