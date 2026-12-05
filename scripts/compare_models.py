"""Side-by-side predictions of two checkpoints on held-out photos: photo | truth | model A | model B.

Usage: python -m scripts.compare_models --a checkpoints/model.pth --b outputs/datasize_10/best.pth
       --data <dataset> --out outputs/datasize_compare.jpg [--n 6 | --ids 000123 000456]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.dataset import load_image, to_tensor
from src.evaluate import val_dataset
from src.inference import load_model, predict, to_mask
from src.metric import final_score, image_scores
from src.rle import rle_decode

CELL = 360  # width of one panel in pixels


def tint(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """Darken the photo and paint the mask in `color`."""
    out = (image * 0.55).astype(np.uint8)
    mask = mask.astype(bool)  # decoded masks are 0/1 uint8; indexing with those would gather rows instead
    out[mask] = (0.35 * out[mask] + 0.65 * np.array(color)).astype(np.uint8)
    return out


def zoom_box(*masks: np.ndarray, pad: float = 0.6) -> tuple[int, int, int, int]:
    """Square-ish box (y0, y1, x0, x1) around everything any mask marks, padded so the context stays visible."""
    ys, xs = np.nonzero(np.logical_or.reduce([mk.astype(bool) for mk in masks]))
    h, w = masks[0].shape
    if len(ys) == 0:
        return 0, h, 0, w
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min(), 64) * (0.5 + pad)
    y0, x0 = int(max(0, cy - half)), int(max(0, cx - half))
    return y0, int(min(h, cy + half)), x0, int(min(w, cx + half))


def draw_box(im: Image.Image, box: tuple[int, int, int, int], width: int) -> Image.Image:
    ImageDraw.Draw(im).rectangle(box, outline=(255, 214, 0), width=width)
    return im


def panel(array: np.ndarray, title: str) -> Image.Image:
    """Resize to CELL wide and write a caption bar underneath."""
    im = Image.fromarray(array)
    im = im.resize((CELL, round(im.height * CELL / im.width)))
    canvas = Image.new("RGB", (CELL, im.height + 30), "white")
    canvas.paste(im, (0, 0))
    ImageDraw.Draw(canvas).text((6, im.height + 5), title, fill="black", font=ImageFont.load_default(17))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, help="first checkpoint (e.g. the full model)")
    parser.add_argument("--b", required=True, help="second checkpoint (e.g. the 10-photo model)")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n", type=int, default=6, help="number of held-out photos, spread evenly")
    parser.add_argument("--ids", nargs="+", help="show these held-out photos instead of evenly spread ones")
    parser.add_argument("--labels", nargs=2, default=["4,500 photos", "10 photos"])
    parser.add_argument("--zoom", action="store_true", help="crop the mask panels around the edit (small edits are invisible otherwise)")
    parser.add_argument("--caption", default="trained on {name}: score {score:.2f}", help="panel caption template")
    args = parser.parse_args()

    (model_a, cfg), (model_b, cfg_b) = load_model(args.a), load_model(args.b)
    d, m = cfg["data"], cfg["metric"]
    items = val_dataset(cfg, args.data).items
    rows, scores = [], []
    by_id = {it[0].stem: it for it in items}
    picked = [by_id[i] for i in args.ids] if args.ids else items[:: max(1, len(items) // args.n)][: args.n]
    for path, rle in picked:
        image = load_image(path)
        gt = rle_decode(rle, image.shape[:2], d["rle_start"], d["rle_order"])
        record, masks = {"id": path.stem}, []
        for model, infer, name in ((model_a, cfg["infer"], args.labels[0]), (model_b, cfg_b["infer"], args.labels[1])):
            mask = to_mask(*predict(model, to_tensor(image), infer), infer)  # each model with its own tuned settings
            iou, recall = image_scores(mask, gt)
            score = final_score(iou, recall, m["w_iou"], m["w_recall"])
            record[name] = round(score, 4)
            masks.append((mask, args.caption.format(name=name, score=score)))
        y0, y1, x0, x1 = zoom_box(gt, *[mk for mk, _ in masks]) if args.zoom else (0, image.shape[0], 0, image.shape[1])
        crop = lambda a: a[y0:y1, x0:x1]
        overview = image.copy()
        if args.zoom:  # show where the zoomed panels come from
            overview = np.asarray(draw_box(Image.fromarray(overview), (x0, y0, x1, y1), width=max(4, image.shape[1] // 150)))
        cells = [panel(overview, f"photo {path.stem}"), panel(crop(tint(image, gt, (27, 175, 122))), "true edit" + (" (zoomed)" if args.zoom else ""))]
        cells += [panel(crop(tint(image, mk, (235, 104, 52))), caption) for mk, caption in masks]
        scores.append(record)
        row = Image.new("RGB", (CELL * 4 + 30, max(c.height for c in cells)), "white")
        for i, c in enumerate(cells):
            row.paste(c, (i * (CELL + 10), 0))
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height + 10 for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 10
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=88)
    args.out.with_suffix(".json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
