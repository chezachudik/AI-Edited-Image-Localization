"""Search threshold, min-area and gate values on validation against the metric.

Usage: python -m src.tune --checkpoint outputs/run/best.pth --data <dataset folder> --out outputs/run/tuned.json
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from src.evaluate import collect, val_dataset
from src.inference import edited_prob, load_model, threshold_mask
from src.metric import image_scores
from src.utils import REPO_ROOT, load_config


def search(records: list[dict], tune_cfg: dict, metric_cfg: dict, dilate_iters: int = 0, fallback: float = 0.0) -> dict:
    """Grid-search the post-processing settings; returns the best settings and their score."""
    w_iou, w_recall = metric_cfg["w_iou"], metric_cfg["w_recall"]
    gated = np.array([edited_prob(r["prob"].astype(np.float32), r["cls"]) for r in records])
    # A gated-out (empty) prediction scores 1 on clean images and 0 on edited ones.
    empty_score = np.array([0.0 if r["gt"].any() else w_iou + w_recall for r in records])

    best, grid = {"score": -1.0}, []
    for threshold, min_area in itertools.product(tune_cfg["thresholds"], tune_cfg["min_areas"]):
        pred_score = np.array([
            np.dot((w_iou, w_recall), image_scores(threshold_mask(r["prob"].astype(np.float32), threshold, min_area, dilate_iters, fallback), r["gt"]))
            for r in records
        ])
        for gate in tune_cfg["gates"]:
            score = float(np.where(gated >= gate, pred_score, empty_score).mean())
            grid.append({"threshold": threshold, "min_area": min_area, "gate": gate, "score": round(score, 5)})
            if score > best["score"]:
                best = {"score": score, "threshold": threshold, "min_area": min_area, "gate": gate}
    return {**best, "grid": grid}  # the full grid is kept for the report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--thresholds", type=float, nargs="+", help="override the config's tune.thresholds")
    parser.add_argument("--min-areas", type=int, nargs="+", help="override the config's tune.min_areas")
    args = parser.parse_args()

    model, cfg = load_model(args.checkpoint)
    tune_cfg = {**cfg["tune"], **({"thresholds": args.thresholds} if args.thresholds else {}),
                **({"min_areas": args.min_areas} if args.min_areas else {})}
    records = collect(model, val_dataset(cfg, args.data), cfg["infer"])
    # The metric belongs to the competition, not the run: older checkpoints carry the old 0.5/0.5 guess.
    metric = load_config(REPO_ROOT / "configs/base.yaml")["metric"]
    best = search(records, tune_cfg, metric, cfg["infer"]["dilate"], cfg["infer"].get("empty_fallback", 0.0))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
