"""Prediction: sliding window, flip TTA, edited-image gate, thresholds."""

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.dataset import index_images, load_image, to_tensor
from src.models import build_model
from src.postprocess import dilate, remove_small
from src.rle import rle_encode
from src.utils import get_device, load_checkpoint


def load_model(path: str | Path, device: torch.device | None = None) -> tuple[torch.nn.Module, dict]:
    """Load model.pth (weights + config) for inference; never downloads pretrained weights."""
    ckpt = load_checkpoint(path)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device or get_device()).eval(), cfg


def tile_starts(length: int, tile: int, step: int) -> list[int]:
    """Start offsets of overlapping tiles that cover `length`, the last one flush with the end."""
    if length <= tile:
        return [0]
    return list(range(0, length - tile, step)) + [length - tile]


@torch.no_grad()
def forward_probs(model: torch.nn.Module, x: torch.Tensor, tta: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mask probabilities (H, W) and edited probability for one (1, 3, H, W) tile, averaged over flips."""
    flips = [[], [-1], [-2]] if tta else [[]]
    probs, cls = [], []
    with torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
        for dims in flips:
            out = model(x.flip(dims) if dims else x)
            mask = out["mask"].float()
            probs.append(torch.sigmoid(mask.flip(dims) if dims else mask)[0, 0])
            if "cls" in out:
                cls.append(torch.sigmoid(out["cls"].float())[0])
    return torch.stack(probs).mean(0), (torch.stack(cls).mean() if cls else None)


def predict(model: torch.nn.Module, image: torch.Tensor, infer_cfg: dict) -> tuple[np.ndarray, float | None]:
    """Predict one image (3, H, W) in [0, 1]. Returns pixel probabilities and the edited probability (None without a cls head).

    The network is not shift-invariant: moving the image by 2 pixels can flip a detection on or off (the
    stride-4 stem against the 8x8 compression grid). `infer.shifts` lists (dy, dx) offsets to average over.
    """
    shifts = infer_cfg.get("shifts") or [[0, 0]]
    probs, cls = [], []
    for dy, dx in shifts:
        # Reflect-pad the top/left so the content moves by (dy, dx) against the tile grid, then crop back.
        shifted = F.pad(image[None], (dx, 0, dy, 0), mode="reflect")[0] if dy or dx else image
        p, c = predict_tiles(model, shifted, infer_cfg)
        probs.append(p[dy:, dx:])
        cls.append(c)
    return np.mean(probs, axis=0), (max(cls) if cls[0] is not None else None)


def predict_tiles(model: torch.nn.Module, image: torch.Tensor, infer_cfg: dict) -> tuple[np.ndarray, float | None]:
    """Sliding-window prediction of one image at one alignment."""
    device = next(model.parameters()).device
    x = image[None].to(device)
    h, w = image.shape[-2:]
    tile, step = infer_cfg["tile"], infer_cfg["tile"] - infer_cfg["overlap"]
    if step <= 0:
        raise ValueError("infer.overlap must be smaller than infer.tile")
    prob = torch.zeros(h, w, device=device)
    count = torch.zeros(h, w, device=device)
    cls = []
    for top in tile_starts(h, tile, step):
        for left in tile_starts(w, tile, step):
            p, c = forward_probs(model, x[..., top : top + tile, left : left + tile], infer_cfg["tta"])
            prob[top : top + tile, left : left + tile] += p
            count[top : top + tile, left : left + tile] += 1
            if c is not None:
                cls.append(float(c))
    # An image is edited if any tile is, so take the max over tiles.
    return (prob / count).cpu().numpy(), (max(cls) if cls else None)


def edited_prob(prob: np.ndarray, cls_prob: float | None) -> float:
    """Image-level 'edited?' probability: the cls head if present, else the highest pixel probability."""
    return cls_prob if cls_prob is not None else float(prob.max())


def threshold_mask(prob: np.ndarray, threshold: float, min_area: int, dilate_iters: int, fallback: float = 0.0) -> np.ndarray:
    """Binarise probabilities and clean up the result. If that leaves nothing and `fallback` > 0,
    keep the pixels within `fallback` x the peak probability instead, so the mask is never empty."""
    mask = dilate(remove_small(prob >= threshold, min_area), dilate_iters)
    if fallback > 0 and not mask.any():
        mask = dilate(prob >= prob.max() * fallback, dilate_iters)
    return mask


def to_mask(prob: np.ndarray, cls_prob: float | None, infer_cfg: dict) -> np.ndarray:
    """Final boolean mask: empty if the image-level gate says 'not edited', else thresholded and cleaned."""
    if edited_prob(prob, cls_prob) < infer_cfg["gate"]:
        return np.zeros(prob.shape, dtype=bool)
    return threshold_mask(
        prob, infer_cfg["threshold"], infer_cfg["min_area"], infer_cfg["dilate"], infer_cfg.get("empty_fallback", 0.0)
    )


def read_template(path: Path, id_col: str) -> tuple[list[str], list[dict]]:
    """Read a submission template (e.g. test.csv): its columns and rows."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if id_col not in (reader.fieldnames or []):
            raise ValueError(f"{path} has no {id_col!r} column; found {reader.fieldnames}")
        return list(reader.fieldnames), list(reader)


def predict_folder(
    checkpoint: str | Path, image_dir: str | Path, out_csv: str | Path, template_csv: str | Path | None = None
) -> int:
    """Predict images and write their RLEs. With a template CSV, fill its annotation column row by row
    (keeping its other columns and order); otherwise predict every image in the folder. Returns the row count."""
    model, cfg = load_model(checkpoint)
    data = cfg["data"]
    images = index_images(Path(image_dir))
    if template_csv:
        fields, rows = read_template(Path(template_csv), data["id_col"])
        missing = [r[data["id_col"]] for r in rows if r[data["id_col"]] not in images]
        if missing:
            raise FileNotFoundError(f"{len(missing)} template ids have no image in {image_dir}, e.g. {missing[:3]}")
    else:
        fields, rows = [data["id_col"], data["rle_col"]], [{data["id_col"]: i} for i in images]
    if not rows:
        raise FileNotFoundError(f"No images to predict in {image_dir}")

    for row in tqdm(rows, desc="predict"):
        image = load_image(images[row[data["id_col"]]])
        if row.get("height") and (int(row["height"]), int(row["width"])) != image.shape[:2]:
            raise ValueError(f"Image {row[data['id_col']]} is {image.shape[:2]}, template says {row['height']}x{row['width']}")
        prob, cls_prob = predict(model, to_tensor(image), cfg["infer"])
        row[data["rle_col"]] = rle_encode(to_mask(prob, cls_prob, cfg["infer"]), data["rle_start"], data["rle_order"])

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
