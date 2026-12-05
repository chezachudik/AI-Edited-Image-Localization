"""Turn a training checkpoint into the final checkpoints/model.pth, with tuned inference settings baked in.

Usage (from the repo root):
  python -m scripts.export_checkpoint --checkpoint outputs/run/best.pth --tuned outputs/run/tuned.json --out checkpoints/model.pth
"""

import argparse
import json
from pathlib import Path

import torch

from src.inference import load_model
from src.utils import load_checkpoint, save_checkpoint

TUNED_KEYS = ("threshold", "gate", "min_area")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tuned", type=Path, help="JSON written by src.tune")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    ckpt = load_checkpoint(args.checkpoint)
    cfg = ckpt["config"]
    cfg["model"]["pretrained"] = False
    extra = {"val_score": ckpt.get("score")}
    if args.tuned:
        tuned = json.loads(args.tuned.read_text(encoding="utf-8"))
        cfg["infer"].update({k: tuned[k] for k in TUNED_KEYS})
        extra["tuned_score"] = tuned["score"]
    save_checkpoint(args.out, ckpt["model"], cfg, **extra)

    load_model(args.out, torch.device("cpu"))  # fail now, not at grading time, if it does not load
    print(f"saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB); infer settings: {cfg['infer']}")


if __name__ == "__main__":
    main()
