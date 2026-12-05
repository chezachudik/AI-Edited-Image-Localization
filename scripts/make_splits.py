"""Create the stratified train/val split once and write splits/splits.csv.

Usage (from the repo root): python -m scripts.make_splits --config configs/base.yaml --data <dataset folder>
Stratifies by "no edit" vs. quartiles of edited-area share, so both folds see the same mix.
Decoding every mask here also checks that each RLE fits its image.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from src.dataset import index_images, read_labels
from src.rle import rle_decode
from src.utils import REPO_ROOT, load_config


def area_buckets(fractions: np.ndarray) -> np.ndarray:
    """0 for empty masks, 1-4 for quartiles of edited-area share among edited images."""
    buckets = np.zeros(len(fractions), dtype=int)
    edited = fractions > 0
    if edited.any():
        edges = np.quantile(fractions[edited], [0.25, 0.5, 0.75])
        buckets[edited] = 1 + np.searchsorted(edges, fractions[edited], side="right")
    return buckets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    out = REPO_ROOT / data["splits"]
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists; everyone must share one split. Use --force only if the team agrees.")

    root = Path(args.data)
    labels = read_labels(root / data["train_csv"], data["id_col"], data["rle_col"])
    images = index_images(root / data["train_images"])
    ids = sorted(set(labels) & set(images))
    print(f"{len(ids)} labelled images ({len(labels) - len(ids)} labels without image, {len(images) - len(ids)} images without label)")

    fractions = []
    for i in ids:
        with Image.open(images[i]) as im:
            w, h = im.size
        fractions.append(rle_decode(labels[i], (h, w), data["rle_start"], data["rle_order"]).mean())
    buckets = area_buckets(np.asarray(fractions))

    train_ids, val_ids = train_test_split(ids, test_size=data["val_frac"], stratify=buckets, random_state=cfg["seed"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "fold"])
        writer.writerows(sorted([(i, "train") for i in train_ids] + [(i, "val") for i in val_ids]))
    print(f"wrote {out}: {len(train_ids)} train, {len(val_ids)} val")


if __name__ == "__main__":
    main()
