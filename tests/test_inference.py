"""Tests: checkpoint loads without internet, end-to-end on sample images."""

import csv

import numpy as np
import pytest
import torch
from PIL import Image

from src.inference import load_model, predict, predict_folder, tile_starts, to_mask
from src.losses import compute_loss, lovasz_hinge
from src.models import build_model
from src.postprocess import remove_small
from src.rle import rle_decode
from src.tune import search
from src.utils import save_checkpoint

MODEL = {"encoder": "resnet34", "pretrained": True, "decoder_channels": [32, 16, 8], "noise_stream": True,
         "noise_channels": [8, 16], "edge_head": False, "cls_head": True}
INFER = {"tile": 48, "overlap": 8, "tta": True, "threshold": 0.5, "gate": 0.5, "min_area": 0, "dilate": 0}
DATA = {"id_col": "id", "rle_col": "rle", "rle_start": 1, "rle_order": "F"}


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    model = build_model(MODEL, pretrained=False)
    path = tmp_path / "model.pth"
    save_checkpoint(path, model.state_dict(), {"model": MODEL, "infer": INFER, "data": DATA})
    return path


def test_tile_starts_cover_everything():
    assert tile_starts(30, 48, 40) == [0]
    starts = tile_starts(100, 48, 40)
    assert starts[0] == 0 and starts[-1] + 48 == 100


def test_load_and_predict_tiled(checkpoint):
    model, cfg = load_model(checkpoint, torch.device("cpu"))  # MODEL says pretrained, load must not download
    prob, cls_prob = predict(model, torch.rand(3, 70, 100), cfg["infer"])
    assert prob.shape == (70, 100) and 0 <= prob.min() and prob.max() <= 1
    assert 0 <= cls_prob <= 1


def test_shift_averaging_keeps_shape_and_alignment(checkpoint):
    model, cfg = load_model(checkpoint, torch.device("cpu"))
    image = torch.rand(3, 70, 100)
    plain, _ = predict(model, image, cfg["infer"])
    same, _ = predict(model, image, {**cfg["infer"], "shifts": [[0, 0]]})
    assert np.allclose(plain, same)
    # a probe that echoes its input shows each pixel lands back where it came from
    echo = lambda x: {"mask": torch.logit(x[:, :1].clamp(1e-4, 1 - 1e-4))}
    echo.parameters = model.parameters
    prob, _ = predict(echo, image, {**cfg["infer"], "tta": False, "shifts": [[0, 0], [3, 5]]})
    assert prob.shape == (70, 100) and np.allclose(prob, image[0].numpy(), atol=1e-3)


def test_predict_folder_writes_decodable_rle(checkpoint, tmp_path):
    (tmp_path / "imgs").mkdir()
    for i in range(2):
        Image.fromarray(np.zeros((40, 50, 3), np.uint8)).save(tmp_path / "imgs" / f"t{i}.png")
    out = tmp_path / "sub.csv"
    assert predict_folder(checkpoint, tmp_path / "imgs", out) == 2
    rows = list(csv.DictReader(open(out)))
    assert [r["id"] for r in rows] == ["t0", "t1"]
    for r in rows:
        rle_decode(r["rle"], (40, 50))  # raises if malformed


def test_predict_folder_follows_template(checkpoint, tmp_path):
    (tmp_path / "imgs").mkdir()
    for i in range(2):
        Image.fromarray(np.zeros((40, 50, 3), np.uint8)).save(tmp_path / "imgs" / f"00{i}.webp", lossless=True)
    template = tmp_path / "test.csv"
    template.write_text("id,rle,height,width,Usage\n001,,40,50,Public\n000,,40,50,Public\n")
    out = tmp_path / "sub.csv"
    assert predict_folder(checkpoint, tmp_path / "imgs", out, template) == 2
    rows = list(csv.DictReader(open(out)))
    assert [r["id"] for r in rows] == ["001", "000"]  # template order and zero-padded ids kept
    assert all(r["Usage"] == "Public" and r["height"] == "40" for r in rows)

    template.write_text("id,rle,height,width,Usage\n000,,99,50,Public\n")
    with pytest.raises(ValueError):  # size mismatch is caught
        predict_folder(checkpoint, tmp_path / "imgs", out, template)


def test_gate_gives_empty_mask():
    prob = np.full((5, 5), 0.9, dtype=np.float32)
    assert not to_mask(prob, 0.1, INFER).any()
    assert to_mask(prob, 0.9, INFER).all()
    assert to_mask(prob, None, INFER).all()  # no cls head: gate uses the max pixel probability


def test_fallback_never_returns_empty():
    prob = np.full((5, 5), 0.1, dtype=np.float32)
    prob[2, 2], prob[2, 3] = 0.3, 0.2
    no_gate = {**INFER, "gate": 0.0}
    assert not to_mask(prob, None, no_gate).any()  # no fallback configured
    mask = to_mask(prob, None, {**no_gate, "empty_fallback": 0.5})
    assert mask[2, 2] and mask[2, 3] and mask.sum() == 2


def test_remove_small():
    mask = np.zeros((10, 10), bool)
    mask[0, 0] = True
    mask[5:8, 5:8] = True
    out = remove_small(mask, 4)
    assert not out[0, 0] and out[5:8, 5:8].all()


def test_search_prefers_gating_clean_images():
    gt_edit = np.zeros((8, 8), bool)
    gt_edit[2:6, 2:6] = True
    noisy = np.full((8, 8), 0.6, np.float16)  # clean image with weak false alarms everywhere
    good = np.where(gt_edit, 0.9, 0.1).astype(np.float16)
    records = [{"prob": noisy, "cls": 0.2, "gt": np.zeros((8, 8), bool)}, {"prob": good, "cls": 0.9, "gt": gt_edit}]
    best = search(records, {"thresholds": [0.5], "gates": [0.0, 0.5], "min_areas": [0]}, {"w_iou": 0.5, "w_recall": 0.5})
    assert best["gate"] == 0.5 and best["score"] == pytest.approx(1.0)


def test_losses_run_and_are_finite():
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    target = (torch.rand(2, 1, 16, 16) > 0.7).float()
    target[0] = 0  # one empty mask
    cfg = {"bce": 1, "dice": 1, "lovasz": 1, "tversky": 1, "tversky_alpha": 0.3, "tversky_beta": 0.7, "edge": 0, "cls": 1}
    out = {"mask": logits, "cls": torch.randn(2, requires_grad=True)}
    total, parts = compute_loss(out, {"mask": target, "label": torch.tensor([0.0, 1.0])}, cfg)
    total.backward()
    assert torch.isfinite(total) and set(parts) == {"bce", "dice", "lovasz", "tversky", "cls"}
    perfect = target * 20 - 10
    assert lovasz_hinge(perfect, target) == 0


def test_missing_head_raises():
    with pytest.raises(ValueError):
        compute_loss({"mask": torch.zeros(1, 1, 4, 4)}, {"mask": torch.zeros(1, 1, 4, 4)}, {"bce": 1, "edge": 0.5})


def test_limit_items_spreads_and_keeps_all_when_unset():
    from src.train import limit_items

    items = list(range(100))
    assert limit_items(items, None) == items and limit_items(items, 500) == items
    assert limit_items(items, 4) == [0, 25, 50, 75]


def test_region_losses_skip_crops_without_edits():
    import torch

    from src.losses import compute_loss

    logits = torch.full((2, 1, 8, 8), 2.0)
    target = torch.zeros(2, 1, 8, 8)
    target[1, :, :4] = 1  # only crop 1 has an edit
    cfg = {"bce": 0.0, "dice": 1.0}
    _, all_crops = compute_loss({"mask": logits}, {"mask": target}, cfg)
    _, positive = compute_loss({"mask": logits}, {"mask": target}, {**cfg, "region_positive_only": True})
    assert positive["dice"] < all_crops["dice"]  # the empty crop no longer adds a large penalty
    _, empty = compute_loss({"mask": logits[:1]}, {"mask": target[:1]}, {**cfg, "region_positive_only": True})
    assert empty["dice"] == 0.0


def test_resumed_scheduler_continues_where_the_run_stopped():
    from src.train import make_scheduler

    t = {"warmup_epochs": 1, "epochs": 10}
    lrs = []
    for start in (0, 4):
        opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
        sched = make_scheduler(opt, t, steps_per_epoch=5, start_epoch=start)
        for _ in range((4 - start) * 5):
            opt.step()
            sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    assert lrs[0] == pytest.approx(lrs[1])
