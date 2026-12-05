"""Local website that explains the project and runs model.pth live on test and validation images.

Usage: python -m scripts.serve_site --data <dataset> [--checkpoint checkpoints/model.pth] [--port 8000]
Then open http://localhost:8000
"""

import argparse
import base64
import io
import json
import threading
import time
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from src.dataset import index_images, load_image, read_labels, read_split, to_tensor
from src.inference import load_model, predict, tile_starts, to_mask
from src.metric import final_score, image_scores
from src.models.noise_stream import SRM_KERNELS
from src.rle import rle_decode, rle_encode
from src.utils import REPO_ROOT

SITE = REPO_ROOT / "site"
PREVIEW = 900  # long side of the images sent to the browser
THUMB = 220
FLIPS = {"original": [], "left-right flip": [-1], "up-down flip": [-2]}


def png(array: np.ndarray, size: tuple[int, int] | None = None, fmt: str = "PNG") -> str:
    """Encode a uint8 array as a base64 data URL, optionally resized to (w, h)."""
    im = Image.fromarray(array)
    if size:
        im = im.resize(size, Image.BILINEAR if array.ndim == 3 or fmt == "JPEG" else Image.BOX)
    buf = io.BytesIO()
    im.save(buf, fmt, quality=88) if fmt == "JPEG" else im.save(buf, fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def preview_size(h: int, w: int) -> tuple[int, int]:
    """(w, h) scaled so the long side is at most PREVIEW."""
    s = min(1.0, PREVIEW / max(h, w))
    return max(1, round(w * s)), max(1, round(h * s))


def noise_residual(image: torch.Tensor) -> np.ndarray:
    """What the SRM filters of the noise stream see: high-pass residual of the grey image, scaled to uint8."""
    grey = image.mean(0, keepdim=True)[None]
    kernels = torch.stack([torch.tensor(k, dtype=torch.float32) / n for k, n in SRM_KERNELS])[:, None]
    res = F.conv2d(grey, kernels, padding=2).abs().mean(1)[0]
    return (res / (res.quantile(0.99) + 1e-6)).clamp(0, 1).mul(255).byte().numpy()


def to_uint8(prob: np.ndarray) -> np.ndarray:
    """Probabilities in [0, 1] -> uint8 grey."""
    return np.clip(prob * 255 + 0.5, 0, 255).astype(np.uint8)


class Site:
    """Holds the model, the image index and the training files; one prediction runs at a time."""

    def __init__(self, checkpoint: Path, data: Path):
        self.model, self.cfg = load_model(checkpoint)
        d = self.cfg["data"]
        self.ckpt_name = checkpoint.name
        split = read_split(REPO_ROOT / d["splits"])
        train = index_images(data / d["train_images"])
        self.images = {
            "test": index_images(data / d["test_images"]),
            "val": {i: p for i, p in train.items() if split.get(i) == "val"},
        }
        self.labels = read_labels(data / d["train_csv"], d["id_col"], d["rle_col"])
        self.lock = threading.Lock()

    def path(self, subset: str, image_id: str) -> Path:
        """Image file for a subset/id; raises KeyError for anything not in the index."""
        return self.images[subset][image_id]

    @lru_cache(maxsize=1200)
    def thumb(self, subset: str, image_id: str) -> bytes:
        """Small JPEG for the gallery."""
        with Image.open(self.path(subset, image_id)) as im:
            im = im.convert("RGB")
            im.draft("RGB", (THUMB * 2, THUMB * 2))
            im.thumbnail((THUMB, THUMB))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80)
            return buf.getvalue()

    def run(self, subset: str, image_id: str) -> dict:
        """Run the exact test.ipynb pipeline on one image and report every intermediate step."""
        path, infer, d = self.path(subset, image_id), self.cfg["infer"], self.cfg["data"]
        t0 = time.perf_counter()
        image = load_image(path)
        h, w = image.shape[:2]
        x = to_tensor(image)
        t1 = time.perf_counter()
        with self.lock:
            prob, cls_prob = predict(self.model, x, infer)  # same call as test.ipynb, TTA included
            t2 = time.perf_counter()
            views = {}
            for name, dims in FLIPS.items():  # the three TTA views, predicted one by one so each can be shown
                v = predict(self.model, x.flip(dims) if dims else x, {**infer, "tta": False})[0]
                views[name] = np.flip(v, axis=tuple(a % 2 for a in dims)) if dims else v  # torch dim -1 is numpy axis 1
        mask = to_mask(prob, cls_prob, infer)
        t3 = time.perf_counter()
        rle = rle_encode(mask, d["rle_start"], d["rle_order"])
        size = preview_size(h, w)
        tile, step = infer["tile"], infer["tile"] - infer["overlap"]
        out = {
            "id": image_id, "subset": subset, "file": path.name, "bytes": path.stat().st_size,
            "height": h, "width": w, "pixels": h * w, "preview": list(size),
            "tiles": [[t, l, min(tile, h), min(tile, w)] for t in tile_starts(h, tile, step) for l in tile_starts(w, tile, step)],
            "infer": infer, "checkpoint": self.ckpt_name,
            "cls_prob": cls_prob, "prob_max": float(prob.max()), "prob_mean": float(prob.mean()),
            "hist": np.histogram(prob, bins=20, range=(0, 1))[0].tolist(),
            "mask_pixels": int(mask.sum()), "mask_share": float(mask.mean()),
            "components": int(ndimage.label(mask)[1]),
            "used_fallback": bool(mask.any() and not (prob >= infer["threshold"]).any()),
            "rle_runs": len(rle.split()) // 2, "rle_head": rle[:400], "rle_chars": len(rle),
            "ms": {"decode": round((t1 - t0) * 1000), "model_tta": round((t2 - t1) * 1000), "post": round((t3 - t2) * 1000)},
            "img": {
                "photo": png(image, size, "JPEG"),
                "prob": png(to_uint8(prob), size),
                "mask": png(mask.astype(np.uint8) * 255, size),
                "noise": png(noise_residual(x), size),
                "views": {name: png(to_uint8(v), (size[0] // 3, size[1] // 3)) for name, v in views.items()},
            },
        }
        if subset == "val":
            gt = rle_decode(self.labels[image_id], (h, w), d["rle_start"], d["rle_order"])
            iou, recall = image_scores(mask, gt)
            m = self.cfg["metric"]
            out.update(gt_pixels=int(gt.sum()), gt_share=float(gt.mean()), iou=iou, recall=recall,
                       score=final_score(iou, recall, m["w_iou"], m["w_recall"]), w_iou=m["w_iou"], w_recall=m["w_recall"])
            out["img"]["gt"] = png(gt.astype(np.uint8) * 255, size)
        return out


def training_info(cfg: dict) -> dict:
    """Training log, threshold search, run config and data summary for the training page."""
    run = REPO_ROOT / "outputs" / "run_dual_4050"
    small = REPO_ROOT / "outputs" / "datasize_10"
    read = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    lines = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []
    return {"log": lines(run / "log.jsonl"), "tuned": read(run / "tuned_low.json"), "first_tune": read(run / "tuned.json"),
            "run_config": read(run / "config.json"), "final_config": cfg, "eda": read(REPO_ROOT / "outputs" / "eda" / "summary.json"),
            "small": {"log": lines(small / "log.jsonl"), "tuned": read(small / "tuned.json"),
                      "compare": read(REPO_ROOT / "outputs" / "datasize_compare.json")}}


def make_handler(site: Site):
    """Request handler: /api/* is JSON or images, everything else is a static file from site/."""

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(SITE), **kwargs)

        def send(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if kind == "image/jpeg" else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if not url.path.startswith("/api/"):
                return super().do_GET()
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/api/list":
                    body = {s: list(ims) for s, ims in site.images.items()}
                elif url.path == "/api/thumb":
                    return self.send(site.thumb(q["set"], q["id"]), "image/jpeg")
                elif url.path == "/api/predict":
                    body = site.run(q["set"], q["id"])
                elif url.path == "/api/training":
                    body = training_info(site.cfg)
                elif url.path == "/api/figure":  # only known figure files, never a free path
                    name = {"val": "val_predictions.jpg", "datasize": "datasize_compare.jpg"}.get(q.get("name"))
                    return self.send((REPO_ROOT / "outputs" / name).read_bytes(), "image/jpeg") if name else self.send(b"{}", "application/json", 404)
                else:
                    return self.send(b'{"error": "unknown endpoint"}', "application/json", 404)
            except KeyError as e:
                return self.send(json.dumps({"error": f"unknown image or parameter {e}"}).encode(), "application/json", 404)
            self.send(json.dumps(body).encode(), "application/json")

        def log_message(self, fmt: str, *args) -> None:
            if "/api/thumb" not in self.path:
                super().log_message(fmt, *args)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="dataset folder (train/, test/, train.csv)")
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "checkpoints" / "model.pth")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    site = Site(args.checkpoint, args.data)
    print(f"model loaded on {next(site.model.parameters()).device}; open http://localhost:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(site)).serve_forever()


if __name__ == "__main__":
    main()
