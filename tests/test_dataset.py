"""Tests: image/mask stay aligned after crops and augmentations."""

import csv

import numpy as np
import torch
from PIL import Image

from src.dataset import SegDataset, build_items, collate_crops, random_crop
from src.rle import rle_encode

DATA_CFG = {"train_images": "images", "train_csv": "train.csv", "id_col": "id", "rle_col": "rle", "rle_start": 1, "rle_order": "F"}
AUG_CFG = {"flip": True, "rot90": True, "jpeg_prob": 0.0, "blur_prob": 0.0}


def make_data(tmp_path, n=3, shape=(40, 56)):
    """Images whose red channel is 255 exactly where the mask is 1, so alignment is checkable."""
    (tmp_path / "images").mkdir()
    rng = np.random.default_rng(0)
    rows, split = [], []
    for i in range(n):
        mask = np.zeros(shape, dtype=np.uint8)
        if i:  # image 0 has no edit
            mask[5 : 5 + 7 * i, 10 : 10 + 9 * i] = 1
        image = rng.integers(0, 100, (*shape, 3), dtype=np.uint8)
        image[..., 0] = mask * 255
        Image.fromarray(image).save(tmp_path / "images" / f"img{i}.png")
        rows.append({"id": f"img{i}.png", "rle": rle_encode(mask)})
        split.append({"id": f"img{i}", "fold": "train"})
    for name, data in (("train.csv", rows), ("splits.csv", split)):
        with open(tmp_path / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    return build_items(tmp_path, DATA_CFG, tmp_path / "splits.csv", "train")


def test_full_images_match_masks(tmp_path):
    ds = SegDataset(make_data(tmp_path), DATA_CFG)
    for i in range(len(ds)):
        s = ds[i]
        assert torch.equal(s["image"][0] > 0.5, s["mask"][0] > 0.5)
        assert s["label"].item() == (i > 0)


def test_crops_and_augmentations_stay_aligned(tmp_path):
    torch.manual_seed(0)
    ds = SegDataset(make_data(tmp_path), DATA_CFG, AUG_CFG, crop=32, pos_crop_prob=1.0, crops_per_image=3)
    for _ in range(10):
        for i in range(len(ds)):
            s = ds[i]
            assert s["image"].shape == (3, 3, 32, 32) and s["mask"].shape == (3, 1, 32, 32)
            assert torch.equal(s["image"][:, 0] > 0.5, s["mask"][:, 0] > 0.5)
            if i:  # pos_crop_prob=1 -> every crop of an edited image contains edited pixels
                assert s["label"].eq(1).all()


def test_collate_flattens_crops(tmp_path):
    ds = SegDataset(make_data(tmp_path), DATA_CFG, crop=32, crops_per_image=2)
    batch = collate_crops([ds[0], ds[1]])
    assert batch["image"].shape == (4, 3, 32, 32) and batch["mask"].shape == (4, 1, 32, 32) and batch["label"].shape == (4,)


def test_crop_pads_small_images():
    image, mask = np.zeros((10, 12, 3), np.uint8), np.zeros((10, 12), np.uint8)
    img_c, mask_c = random_crop(image, mask, 16, 0.0, np.random.default_rng(0))
    assert img_c.shape == (16, 16, 3) and mask_c.shape == (16, 16)


def test_downscale_shrinks_image_and_mask_together():
    from src.augment import downscale
    image = np.zeros((200, 300, 3), np.uint8)
    mask = np.zeros((200, 300), np.uint8)
    image[50:150, 100:200] = 255
    mask[50:150, 100:200] = 1
    rng = np.random.default_rng(0)
    small, small_mask = downscale(image, mask, {"downscale_prob": 1.0, "downscale_range": [0.5, 0.5]}, rng)
    assert small.shape == (100, 150, 3) and small_mask.shape == (100, 150) and small_mask.dtype == mask.dtype
    assert set(np.unique(small_mask)) == {0, 1}
    assert small_mask[25:75, 50:100].all() and small_mask.sum() == 2500
    assert downscale(image, mask, {"downscale_prob": 0.0}, rng)[0] is image
