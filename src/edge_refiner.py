"""Full-resolution edge refiner: re-decides only a thin band around the base model's predicted edge.

Ported from virg1n/AI-Edited-Image-Localization (final_solution/src/edge_refiner.py).
Most remaining error pixels sit within 1-2 px of the true edge, and our base model predicts at 1/4 resolution.
The refiner sees RGB, a Laplacian residual and the JPEG block maps (src/jpeg_maps.py) at native pixels. It is
trained on crops around true edges, never sees the base prediction (so no out-of-fold models are needed), and
at inference replaces the base probability within `band` px of the base edge.

  train : python -m src.edge_refiner train --data <dataset> --maps outputs/jpeg_maps --out outputs/edge_refiner
  eval  : python -m src.edge_refiner eval  --data <dataset> --maps ... --probs outputs/probs/val --checkpoint ...
  apply : python -m src.edge_refiner apply --data <dataset> --maps ... --probs outputs/probs/test --checkpoint ...
          --band B --mix M --threshold T --out outputs/submission_refined.csv
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src import jpeg_maps
from src.dataset import build_items, index_images, load_image
from src.metric import final_score, image_scores
from src.rle import rle_decode, rle_encode
from src.utils import REPO_ROOT, load_config, seed_everything

LAPLACE = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32)


def block(cin: int, cout: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
                         nn.GroupNorm(8, cout), nn.GELU())


class EdgeNet(nn.Module):
    """Small U-Net that keeps a full-resolution path; input uint8 N x (3 RGB + 3 JPEG maps) x H x W."""

    def __init__(self, width: int = 48):
        super().__init__()
        w = width
        self.register_buffer("laplace", LAPLACE.expand(3, 1, 3, 3).clone())
        self.full = nn.Sequential(block(3 + 3 + jpeg_maps.CHANNELS, w), block(w, w), block(w, w))
        self.down1 = nn.Sequential(block(w, 2 * w, 2), block(2 * w, 2 * w))
        self.down2 = nn.Sequential(block(2 * w, 4 * w, 2), block(4 * w, 4 * w))
        self.down3 = nn.Sequential(block(4 * w, 8 * w, 2), block(8 * w, 8 * w, dilation=2), block(8 * w, 8 * w, dilation=4))
        self.up2 = nn.Sequential(block(12 * w, 4 * w), block(4 * w, 4 * w))
        self.up1 = nn.Sequential(block(6 * w, 2 * w), block(2 * w, 2 * w))
        self.up0 = nn.Sequential(block(3 * w, w), block(w, w))
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            rgb = x[:, :3].float() / 255
            residual = F.conv2d(F.pad(rgb, (1, 1, 1, 1), mode="replicate"), self.laplace, groups=3) * 8
            maps = x[:, 3:].float() / 255
            inputs = torch.cat(((rgb - 0.45) / 0.25, residual, 2 * maps[:, :1] - 1, maps[:, 1:]), 1)
        f0 = self.full(inputs)
        f1 = self.down1(f0)
        f2 = self.down2(f1)
        f3 = self.down3(f2)
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.up2(torch.cat((up(f3, f2), f2), 1))
        u1 = self.up1(torch.cat((up(u2, f1), f1), 1))
        return self.out(self.up0(torch.cat((up(u1, f0), f0), 1)))


def edge_of(mask: np.ndarray) -> np.ndarray:
    """Pixels on either side of the mask's outline (3x3 morphological gradient)."""
    m = mask.astype(bool)
    return ndimage.binary_dilation(m) & ~ndimage.binary_erosion(m)


def edge_distance(mask: np.ndarray) -> np.ndarray:
    """Distance in px from every pixel to the mask's outline (large everywhere if the mask has none)."""
    edge = edge_of(mask)
    return ndimage.distance_transform_edt(~edge) if edge.any() else np.full(mask.shape, np.inf, np.float32)


def network_input(rgb: np.ndarray, maps: tuple, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Stack the RGB crop (H x W x 3) with its JPEG maps into C x H x W uint8."""
    return np.concatenate((rgb[y0:y1, x0:x1].transpose(2, 0, 1), jpeg_maps.pixel_maps(*maps, y0, y1, x0, x1)), 0)


class EdgeCrops(Dataset):
    """Each item: `per_image` crops of one photo centred (with jitter) on true edge pixels."""

    def __init__(self, items: list, data_cfg: dict, maps_dir: Path, size: int, per_image: int, band: float):
        self.items = [(p, r) for p, r in items if isinstance(r, str) and r.strip()]
        self.data_cfg, self.maps_dir, self.size, self.per_image, self.band = data_cfg, maps_dir, size, per_image, band

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        path, rle = self.items[idx]
        rgb = load_image(path)
        h, w = rgb.shape[:2]
        mask = rle_decode(rle, (h, w), self.data_cfg["rle_start"], self.data_cfg["rle_order"])
        edge = edge_of(mask)
        ys, xs = np.nonzero(edge)
        maps = jpeg_maps.load(self.maps_dir, path.stem)
        rng = np.random.default_rng(int(torch.randint(2**31, ())))
        s, out = self.size, []
        for _ in range(self.per_image):
            k = int(rng.integers(len(ys)))
            cy, cx = ys[k] + int(rng.integers(-s // 4, s // 4 + 1)), xs[k] + int(rng.integers(-s // 4, s // 4 + 1))
            y0, x0 = int(np.clip(cy - s // 2, 0, max(0, h - s))), int(np.clip(cx - s // 2, 0, max(0, w - s)))
            y1, x1 = min(y0 + s, h), min(x0 + s, w)
            x, t = network_input(rgb, maps, y0, y1, x0, x1), mask[y0:y1, x0:x1]
            # Loss weight 1 within `band` px of the true edge, 0.05 elsewhere: the refiner only judges the band.
            wgt = np.where(ndimage.distance_transform_edt(~edge[y0:y1, x0:x1]) <= self.band, 1.0, 0.05).astype(np.float32)
            ph, pw = s - x.shape[1], s - x.shape[2]
            x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="edge")
            t, wgt = np.pad(t, ((0, ph), (0, pw))), np.pad(wgt, ((0, ph), (0, pw)))
            if rng.random() < 0.5:  # horizontal flip keeps the JPEG grid phase only approximately; the maps carry it
                x, t, wgt = x[:, :, ::-1], t[:, ::-1], wgt[:, ::-1]
            out.append([np.ascontiguousarray(a) for a in (x, t[None], wgt[None])])
        return tuple(torch.from_numpy(np.stack(parts)) for parts in zip(*out))


def collate(items: list) -> tuple[torch.Tensor, ...]:
    return tuple(torch.cat(parts) for parts in zip(*items))


def train(args: argparse.Namespace, cfg: dict) -> None:
    r = cfg["refiner"]
    seed_everything(cfg["seed"])
    device = torch.device("cuda")
    items = build_items(args.data, cfg["data"], REPO_ROOT / cfg["data"]["splits"], "train")
    data = EdgeCrops(items, cfg["data"], args.maps, r["crop"], r["per_image"], r["train_band"])
    loader = DataLoader(data, batch_size=r["images_per_batch"], shuffle=True, drop_last=True,
                        num_workers=r["num_workers"], collate_fn=collate, persistent_workers=True)
    model = EdgeNet(r["width"]).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=r["lr"], weight_decay=1e-4)
    steps = r["epochs"] * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, r["lr"], total_steps=steps, pct_start=0.05)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    step, start = 0, time.time()
    for epoch in range(1, r["epochs"] + 1):
        model.train()
        running = 0.0
        for x, t, wgt in loader:
            x, t, wgt = x.to(device, non_blocking=True), t.to(device).float(), wgt.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = (F.binary_cross_entropy_with_logits(logits.float(), t, reduction="none") * wgt).sum() / wgt.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step, running = step + 1, running + loss.item()
            if step % 100 == 0:
                print(f"epoch={epoch} step={step}/{steps} loss={running / 100:.4f} {time.time() - start:.0f}s", flush=True)
                running = 0.0
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, args.out / "model.pth")
    print("finished", flush=True)


def load_refiner(path: Path, device: torch.device) -> EdgeNet:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = EdgeNet(state["config"]["refiner"]["width"])
    model.load_state_dict(state["model"])
    return model.to(device, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def refine_probability(model: EdgeNet, rgb: np.ndarray, maps: tuple, region: np.ndarray, device: torch.device,
                       tile: int = 512, margin: int = 32) -> np.ndarray:
    """Refiner probability (H x W float32, NaN outside computed tiles) on tiles covering `region`."""
    h, w = region.shape
    out = np.full((h, w), np.nan, np.float32)
    step = tile - 2 * margin
    for cy0 in range(0, h, step):
        for cx0 in range(0, w, step):
            cy1, cx1 = min(cy0 + step, h), min(cx0 + step, w)
            if not region[cy0:cy1, cx0:cx1].any():
                continue
            y0, x0, y1, x1 = max(0, cy0 - margin), max(0, cx0 - margin), min(h, cy1 + margin), min(w, cx1 + margin)
            crop = network_input(rgb, maps, y0, y1, x0, x1)
            crop = np.pad(crop, ((0, 0), (0, (-crop.shape[1]) % 8), (0, (-crop.shape[2]) % 8)), mode="edge")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(torch.from_numpy(crop)[None].to(device))[0, 0].float().sigmoid().cpu().numpy()
            out[cy0:cy1, cx0:cx1] = p[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    return out


def combine(base: np.ndarray, refined: np.ndarray, dist: np.ndarray, band: float, mix: float, threshold: float) -> np.ndarray:
    """Base probability with the refiner's mixed in within `band` px of the base edge, thresholded."""
    p = base.copy()
    sel = (dist <= band) & ~np.isnan(refined)
    p[sel] = (1 - mix) * base[sel] + mix * refined[sel]
    return p >= threshold


def read_prob(folder: Path, image_id: str) -> np.ndarray:
    return np.asarray(Image.open(folder / f"{image_id}.png"), np.float32) / 255


def evaluate(args: argparse.Namespace, cfg: dict) -> None:
    """Grid of threshold x band x mix; settings chosen on the first half of the photos, reported on the second."""
    r, d, m = cfg["refiner"], cfg["data"], cfg["metric"]
    device = torch.device("cuda")
    model = load_refiner(args.checkpoint, device)
    items = build_items(args.data, d, REPO_ROOT / d["splits"], "val")
    combos = [(t, b, mx) for t in r["thresholds"] for b in r["bands"] for mx in r["mixes"]]
    rows, start = [], time.time()
    for n, (path, rle) in enumerate(items, 1):
        rgb, base = load_image(path), read_prob(args.probs, path.stem)
        gt = rle_decode(rle, base.shape, d["rle_start"], d["rle_order"]).astype(bool)
        row = {"id": path.stem}
        dists = {t: edge_distance(base >= t) for t in r["thresholds"]}
        region = np.any([dd <= max(r["bands"]) for dd in dists.values()], axis=0)
        refined = refine_probability(model, rgb, jpeg_maps.load(args.maps, path.stem), region, device)
        for t in r["thresholds"]:
            row[f"t{t}_base"] = final_score(*image_scores(base >= t, gt), m["w_iou"], m["w_recall"])
        for t, b, mx in combos:
            row[f"t{t}_b{b}_m{mx}"] = final_score(*image_scores(combine(base, refined, dists[t], b, mx, t), gt), m["w_iou"], m["w_recall"])
        rows.append(row)
        if n % 50 == 0:
            print(f"{n}/{len(items)} {time.time() - start:.0f}s", flush=True)
    half = len(rows) // 2
    mean = lambda key, part: float(np.mean([x[key] for x in part]))
    keys = [k for k in rows[0] if k != "id"]
    best_base = max((k for k in keys if k.endswith("_base")), key=lambda k: mean(k, rows[:half]))
    best_ref = max((k for k in keys if not k.endswith("_base")), key=lambda k: mean(k, rows[:half]))
    report = {"chosen_base": best_base, "chosen_refined": best_ref,
              "second_half": {"base": mean(best_base, rows[half:]), "refined": mean(best_ref, rows[half:])},
              "all_500": {k: round(mean(k, rows), 5) for k in keys}}
    print(json.dumps({k: report[k] for k in ("chosen_base", "chosen_refined", "second_half")}, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    with open(args.out.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, ["id", best_base, best_ref], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def apply(args: argparse.Namespace, cfg: dict) -> None:
    """Write a submission from saved test probabilities, refined at the given band / mix / threshold."""
    d = cfg["data"]
    device = torch.device("cuda")
    model = load_refiner(args.checkpoint, device)
    images = index_images(args.data / d["test_images"])
    with open(args.data / d["test_csv"], newline="") as f:
        template = list(csv.DictReader(f))
    for row in template:
        image_id = row[d["id_col"]]
        base = read_prob(args.probs, image_id)
        dist = edge_distance(base >= args.threshold)
        refined = refine_probability(model, load_image(images[image_id]), jpeg_maps.load(args.maps, image_id), dist <= args.band, device)
        mask = combine(base, refined, dist, args.band, args.mix, args.threshold)
        if not mask.any():  # every photo has an edit; fall back as the base pipeline does
            mask = base >= cfg["infer"]["empty_fallback"] * base.max()
        row[d["rle_col"]] = rle_encode(mask, d["rle_start"], d["rle_order"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, list(template[0]))
        writer.writeheader()
        writer.writerows(template)
    print(f"wrote {args.out}: {len(template)} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "eval", "apply"))
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--maps", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="train: run folder; eval: report .json; apply: submission .csv")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--probs", type=Path, help="folder of base-model probability PNGs (scripts/dump_probs.py)")
    parser.add_argument("--band", type=float)
    parser.add_argument("--mix", type=float)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    cfg = load_config(args.config)
    {"train": train, "eval": evaluate, "apply": apply}[args.command](args, cfg)


if __name__ == "__main__":
    main()
