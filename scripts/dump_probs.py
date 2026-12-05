"""Save the base model's full-resolution probability maps as 8-bit PNGs (inputs of src/edge_refiner.py).

Usage: python -m scripts.dump_probs --checkpoint <model.pth> --data <dataset> --split val|test --out outputs/probs/val
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.dataset import build_items, index_images, load_image, to_tensor
from src.inference import load_model, predict
from src.utils import REPO_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    model, cfg = load_model(args.checkpoint)
    d = cfg["data"]
    paths = ([p for p, _ in build_items(args.data, d, REPO_ROOT / d["splits"], "val")] if args.split == "val"
             else sorted(index_images(args.data / d["test_images"]).values()))
    args.out.mkdir(parents=True, exist_ok=True)
    for path in tqdm(paths, desc=args.split):
        out = args.out / f"{path.stem}.png"
        if not out.exists():
            prob, _ = predict(model, to_tensor(load_image(path)), cfg["infer"])
            Image.fromarray(np.round(prob * 255).astype(np.uint8)).save(out)


if __name__ == "__main__":
    main()
