"""Per-8x8-block JPEG quantisation-consistency maps on each photo's original JPEG grid.

Ported from virg1n/AI-Edited-Image-Localization (final_solution/src/jpeg_maps.py).
Untouched pixels of an edited photo are still a decoded JPEG: their 8x8 DCT coefficients sit near
multiples of the quantisation table. Pasted (generated) pixels lose this. For each photo we find the
grid offset and the table from the data, then score every block.

Channels (uint8): 0 consistency, mean cos(2*pi*c/q) mapped [-1,1] -> [0,255], 128 = not enough texture;
1 texture, number of informative coefficients (saturates at 16); 2 reliability, how JPEG-like the whole photo is.

Usage: python -m src.jpeg_maps --data <dataset folder> --out outputs/jpeg_maps [--workers 10]
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.dataset import load_image
from src.utils import REPO_ROOT, load_config

CHANNELS = 3
VERSION = 2
_k = np.arange(8)
_C = np.sqrt(2 / 8) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / 16)
_C[0] /= np.sqrt(2)
GRID_COEFS = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1), (2, 2), (0, 3), (3, 0)]
QS = np.arange(2, 61, dtype=np.float64)


def block_dct(y: np.ndarray, oy: int, ox: int) -> np.ndarray:
    """8x8 DCT of every block of `y` on the grid starting at (oy, ox): nby x nbx x 8 x 8."""
    h, w = (y.shape[0] - oy) // 8 * 8, (y.shape[1] - ox) // 8 * 8
    b = y[oy:oy + h, ox:ox + w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    return np.einsum("ui,...ij,vj->...uv", _C, b, _C)


def best_q(x: np.ndarray, limit: int = 6000, min_support: int = 30) -> tuple[int, float]:
    """Largest quantisation step whose lattice explains the coefficients `x`, or 1 if none.

    Only |x| > q/2 counts for step q (values near zero fit any step); a multiple 2q of the true step
    is rejected because odd multiples of q give cos = -1.
    """
    x = x[np.abs(x) > 1.0][:limit]
    if len(x) < min_support:
        return 1, 0.0
    informative = np.abs(x)[:, None] > QS[None] / 2
    support = informative.sum(0)
    strength = (np.cos(2 * np.pi * x[:, None] / QS[None]) * informative).sum(0) / np.maximum(support, 1)
    good = np.nonzero((strength > 0.75) & (support >= min_support))[0]
    return (int(QS[good[-1]]), float(strength[good[-1]])) if len(good) else (1, 0.0)


def compute(rgb: np.ndarray) -> tuple[np.ndarray, dict]:
    """Block maps (nby x nbx x 3 uint8) and grid info {oy, ox, ngood, nq, reliability} of an RGB photo."""
    rgb = rgb.astype(np.float64)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2] - 128
    h, w = y.shape
    info = {"oy": 0, "ox": 0, "ngood": 0, "nq": 0, "reliability": 0.0}
    if h < 16 or w < 16:
        maps = np.zeros((h // 8, w // 8, CHANNELS), np.uint8)
        maps[..., 0] = 128
        return maps, info
    sub = y[:min(h, 1024) + 8, :min(w, 1024) + 8]
    best = (0, 0, 0)
    for oy in range(8):
        for ox in range(8):
            c = block_dct(sub, oy, ox).reshape(-1, 8, 8)
            score = sum(best_q(c[:, u, v], 3000)[0] >= 3 for u, v in GRID_COEFS)
            if score > best[0]:
                best = (score, oy, ox)
    ngood, oy, ox = best
    nby, nbx = (h - oy) // 8, (w - ox) // 8
    maps = np.zeros((nby, nbx, CHANNELS), np.uint8)
    maps[..., 0] = 128
    info.update(oy=oy, ox=ox, ngood=int(ngood))
    if ngood < 3 or nby == 0 or nbx == 0:
        return maps, info
    c = block_dct(y, oy, ox)
    sample = c.reshape(-1, 8, 8)[np.random.default_rng(0).permutation(nby * nbx)[:20000]]
    table = {}
    for u in range(8):
        for v in range(8):
            if u or v:
                q, _ = best_q(sample[:, u, v])
                if q >= 3:
                    table[(u, v)] = q
    if len(table) < 3:
        return maps, info
    num, den = np.zeros((nby, nbx)), np.zeros((nby, nbx))
    for (u, v), q in table.items():
        x = c[:, :, u, v]
        informative = np.abs(x) > 0.5 * q
        num += np.where(informative, np.cos(2 * np.pi * x / q), 0)
        den += informative
    textured = den >= 3
    consistency = np.where(textured, num / np.maximum(den, 1), 0)
    reliability = float((consistency[textured] > 0.5).mean()) if textured.any() else 0.0
    maps[..., 0] = np.round((consistency + 1) * 127.5).astype(np.uint8)
    maps[..., 1] = np.round(np.minimum(den, 16) / 16 * 255).astype(np.uint8)
    maps[..., 2] = np.uint8(round(reliability * 255))
    info.update(nq=len(table), reliability=reliability)
    return maps, info


def pixel_maps(blocks: np.ndarray, oy: int, ox: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """C x H x W uint8 crop [y0:y1, x0:x1] of the block maps at native pixels; off-grid pixels are neutral."""
    nby, nbx = blocks.shape[:2]
    if nby == 0 or nbx == 0:
        out = np.zeros((CHANNELS, y1 - y0, x1 - x0), np.uint8)
        out[0] = 128
        return out
    rows, cols = np.arange(y0, y1) - oy, np.arange(x0, x1) - ox
    by, bx = rows // 8, cols // 8
    out = blocks[np.clip(by, 0, nby - 1)][:, np.clip(bx, 0, nbx - 1)].copy()
    invalid = ~(((rows >= 0) & (by < nby))[:, None] & ((cols >= 0) & (bx < nbx))[None, :])
    out[invalid, 0] = 128
    out[invalid, 1] = 0
    return out.transpose(2, 0, 1)


def load(folder: Path, image_id: str) -> tuple[np.ndarray, int, int]:
    """Cached block maps and grid offset of one photo."""
    path = Path(folder) / f"{image_id}.npz"
    if not path.exists():
        raise FileNotFoundError(f"no JPEG maps for {image_id} in {folder}; run python -m src.jpeg_maps first")
    with np.load(path) as data:
        if int(data["version"]) != VERSION:
            raise ValueError(f"{path} is version {int(data['version'])}, expected {VERSION}")
        return data["maps"], int(data["oy"]), int(data["ox"])


def _job(args: tuple[Path, Path]) -> tuple[str, dict] | None:
    path, out = args
    if out.exists():
        return None
    rgb = load_image(path)
    maps, info = compute(rgb)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, maps=maps, oy=info["oy"], ox=info["ox"], shape=np.array(rgb.shape[:2]), version=VERSION)
    tmp.replace(out)
    return path.stem, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="dataset root folder")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    d = load_config(REPO_ROOT / "configs/base.yaml")["data"]
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(p, args.out / f"{p.stem}.npz") for key in ("train_images", "test_images")
            for p in sorted((args.data / d[key]).glob("*.webp"))]
    stats_path = args.out / "stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    with Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(_job, jobs, chunksize=4), 1):
            if result:
                stats[result[0]] = result[1]
            if i % 250 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
                stats_path.write_text(json.dumps(stats))
    stats_path.write_text(json.dumps(stats))
    print(f"done {len(stats)} photos, {sum(s['reliability'] > 0.3 for s in stats.values())} with reliability > 0.3")


if __name__ == "__main__":
    main()
