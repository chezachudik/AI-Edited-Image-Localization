"""Data exploration: image sizes, empty-mask share, mask-area stats, overlays.

Usage (from the repo root): python -m scripts.eda --config configs/base.yaml --data <dataset folder> --out outputs/eda

The overlays show each mask decoded in both scan orders (F and C) next to the image.
Only one of them should line up with the visible edit: set data.rle_order to that one.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from src.dataset import index_images, load_image, read_labels
from src.rle import rle_decode
from src.utils import REPO_ROOT, load_config

OVERLAY_COLOR = np.array([255, 0, 0])
OVERLAY_MAX_WIDTH = 1800
MAX_COMPONENTS_BUCKET = 10


def overlay(image: np.ndarray, rle: str, start: int, order: str) -> np.ndarray:
    """Image with the decoded mask tinted red; black if the RLE does not fit in this order."""
    try:
        mask = rle_decode(rle, image.shape[:2], start, order).astype(bool)
    except ValueError:
        return np.zeros_like(image)
    out = image.copy()
    out[mask] = (0.5 * out[mask] + 0.5 * OVERLAY_COLOR).astype(np.uint8)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-overlays", type=int, default=12)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    root = Path(args.data)
    labels = read_labels(root / data["train_csv"], data["id_col"], data["rle_col"])
    images = index_images(root / data["train_images"])
    ids = sorted(set(labels) & set(images))

    with open(root / data["train_csv"], newline="", encoding="utf-8") as f:  # optional height/width columns
        csv_sizes = {r[data["id_col"]]: (r.get("height"), r.get("width")) for r in csv.DictReader(f)}

    sizes, fractions, components, bad, size_mismatch, zero_start = Counter(), [], [], [], [], 0
    for i in ids:
        with Image.open(images[i]) as im:
            w, h = im.size
        sizes[f"{w}x{h}"] += 1
        if csv_sizes.get(i, (None,))[0] and tuple(map(int, csv_sizes[i])) != (h, w):
            size_mismatch.append(i)
        nums = str(labels[i]).split()
        zero_start += any(s == "0" for s in nums[0::2])  # a run starting at 0 means the RLE is 0-indexed
        try:
            mask = rle_decode(labels[i], (h, w), data["rle_start"], data["rle_order"])
        except ValueError:
            bad.append(i)
            continue
        fractions.append(float(mask.mean()))
        if mask.any():
            components.append(min(ndimage.label(mask)[1], MAX_COMPONENTS_BUCKET))

    fractions_arr = np.asarray(fractions)
    edited = fractions_arr[fractions_arr > 0]
    summary = {
        "images": len(ids),
        "labels_without_image": len(set(labels) - set(images)),
        "images_without_label": len(set(images) - set(labels)),
        "rle_errors_with_current_config": len(bad),
        "csv_size_mismatches": len(size_mismatch),
        "rles_with_a_run_starting_at_0": zero_start,
        "empty_mask_share": float((fractions_arr == 0).mean()) if fractions else None,
        "edited_area_share_quantiles": dict(zip(["p10", "p25", "p50", "p75", "p90"], np.quantile(edited, [0.1, 0.25, 0.5, 0.75, 0.9]).round(4).tolist())) if edited.size else None,
        f"components_per_edited_image (capped at {MAX_COMPONENTS_BUCKET})": dict(sorted(Counter(components).items())),
        "top_image_sizes": dict(sizes.most_common(10)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    rng = np.random.default_rng(cfg["seed"])
    edited_ids = [i for i in ids if str(labels[i]).split()]
    for i in rng.permutation(edited_ids)[: args.n_overlays]:
        image = load_image(images[i])
        panels = [image] + [overlay(image, labels[i], data["rle_start"], order) for order in ("F", "C")]
        strip = Image.fromarray(np.concatenate(panels, axis=1))
        strip.thumbnail((OVERLAY_MAX_WIDTH, OVERLAY_MAX_WIDTH))  # full-size strips of 5 MP images are huge
        strip.save(args.out / f"overlay_{i}.jpg", quality=90)
    print(f"overlays (image | order F | order C) saved to {args.out}")


if __name__ == "__main__":
    main()
