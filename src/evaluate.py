"""Validation in metric terms, with a per-image breakdown.

Usage: python -m src.evaluate --checkpoint outputs/run/best.pth --data <dataset folder> --out outputs/run/eval
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.dataset import SegDataset, build_items
from src.inference import load_model, predict, to_mask
from src.metric import evaluate_masks
from src.utils import REPO_ROOT


def collect(model: torch.nn.Module, dataset: SegDataset, infer_cfg: dict) -> list[dict]:
    """Predict every image once; keep probabilities (float16) so thresholds can be tuned without re-running."""
    model.eval()
    records = []
    for i in tqdm(range(len(dataset)), desc="predict", leave=False):
        sample = dataset[i]
        prob, cls_prob = predict(model, sample["image"], infer_cfg)
        records.append({"id": sample["id"], "prob": prob.astype(np.float16), "cls": cls_prob, "gt": sample["mask"][0].numpy() > 0})
    return records


def score_records(records: list[dict], infer_cfg: dict, metric_cfg: dict) -> dict:
    """Apply gate/threshold/post-processing and compute the competition metric."""
    pairs = ((to_mask(r["prob"].astype(np.float32), r["cls"], infer_cfg), r["gt"]) for r in records)
    return evaluate_masks(pairs, metric_cfg["w_iou"], metric_cfg["w_recall"])


def evaluate(model: torch.nn.Module, dataset: SegDataset, infer_cfg: dict, metric_cfg: dict) -> dict:
    """Score a model on a dataset of full images."""
    return score_records(collect(model, dataset, infer_cfg), infer_cfg, metric_cfg)


def val_dataset(cfg: dict, data_root: Path) -> SegDataset:
    """Full-resolution validation images, no augmentation."""
    items = build_items(data_root, cfg["data"], REPO_ROOT / cfg["data"]["splits"], "val")
    return SegDataset(items, cfg["data"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    model, cfg = load_model(args.checkpoint)
    records = collect(model, val_dataset(cfg, args.data), cfg["infer"])
    result = score_records(records, cfg["infer"], cfg["metric"])

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "iou", "recall", "gt_pixels", "edited_prob"])
        for r, iou, recall in zip(records, result["iou"], result["recall"]):
            writer.writerow([r["id"], iou, recall, int(r["gt"].sum()), r["cls"]])
    summary = {k: result[k] for k in ("miou", "mrecall", "score")}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
