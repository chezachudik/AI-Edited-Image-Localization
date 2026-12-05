"""Training entry point: python -m src.train --config configs/x.yaml --data <dataset folder> --out outputs/run_x

Saves best.pth (EMA weights, best validation score), last.pth, config.json and log.jsonl in --out.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import SegDataset, build_items, collate_crops
from src.evaluate import evaluate, val_dataset
from src.losses import compute_loss
from src.models import build_model
from src.utils import REPO_ROOT, get_device, git_commit, load_checkpoint, load_config, log_json, save_checkpoint, seed_everything


def limit_items(items: list, n: int | None) -> list:
    """Keep n items spread evenly over the list (no randomness), for data-size experiments; None keeps all."""
    if not n or n >= len(items):
        return items
    return [items[i * len(items) // n] for i in range(n)]


def train_loader(cfg: dict, data_root: Path) -> DataLoader:
    """Shuffled loader of random crops from the train fold; each batch holds batch_size crops."""
    t = cfg["train"]
    if t["batch_size"] % t["crops_per_image"]:
        raise ValueError("train.batch_size must be a multiple of train.crops_per_image")
    items = build_items(data_root, cfg["data"], REPO_ROOT / cfg["data"]["splits"], "train")
    items = limit_items(items, t.get("max_images"))
    dataset = SegDataset(items, cfg["data"], cfg["aug"], t["crop"], t["pos_crop_prob"], t["crops_per_image"])
    return DataLoader(
        dataset, batch_size=t["batch_size"] // t["crops_per_image"], shuffle=True, drop_last=True,
        num_workers=t["num_workers"], collate_fn=collate_crops,
        pin_memory=torch.cuda.is_available(), persistent_workers=t["num_workers"] > 0,
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )


def make_optimizer(model: torch.nn.Module, t: dict) -> torch.optim.Optimizer:
    """AdamW with a lower learning rate for the pretrained encoder."""
    encoder = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder}
    rest = [p for p in model.parameters() if id(p) not in encoder_ids]
    groups = [{"params": encoder, "lr": t["encoder_lr"]}, {"params": rest, "lr": t["lr"]}]
    return torch.optim.AdamW(groups, weight_decay=t["weight_decay"])


def make_scheduler(opt: torch.optim.Optimizer, t: dict, steps_per_epoch: int, start_epoch: int = 0) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup, then cosine decay to zero, stepped every batch; start_epoch continues a resumed run."""
    warmup, total, offset = t["warmup_epochs"] * steps_per_epoch, t["epochs"] * steps_per_epoch, start_epoch * steps_per_epoch

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    return torch.optim.lr_scheduler.LambdaLR(opt, lambda step: factor(step + offset))


def train_one_epoch(model, ema, loader, opt, sched, scaler, cfg: dict, device: torch.device) -> dict:
    """One pass over the training crops; returns the mean of each loss part."""
    model.train()
    use_amp = cfg["train"]["amp"] and device.type == "cuda"
    amp_dtype = getattr(torch, cfg["train"].get("amp_dtype", "float16"))
    sums: dict[str, float] = {}
    for batch in tqdm(loader, desc="train", leave=False):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(batch["image"])
        loss, parts = compute_loss(out, batch, cfg["loss"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema.update_parameters(model)
        for k, v in {"loss": float(loss.detach()), **parts}.items():
            sums[k] = sums.get(k, 0.0) + v
    return {k: v / len(loader) for k, v in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, type=Path, help="dataset root folder")
    parser.add_argument("--out", required=True, type=Path, help="run output folder")
    parser.add_argument("--resume", type=Path, help="checkpoint to continue from (weights and epoch; optimizer state restarts)")
    parser.add_argument("--init", type=Path, help="checkpoint whose weights start a new run from epoch 1 (fine-tuning)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["git_commit"] = git_commit()
    seed_everything(cfg["seed"])
    device = get_device()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    loader = train_loader(cfg, args.data)
    val_ds = val_dataset(cfg, args.data)
    model = build_model(cfg["model"]).to(device)
    start, best = 0, -1.0
    if args.init:
        model.load_state_dict(load_checkpoint(args.init)["model"])
    if args.resume:
        ckpt = load_checkpoint(args.resume)
        model.load_state_dict(ckpt["model"])
        start = ckpt["epoch"]
        # last.pth has no score; keep the run's best.pth unless a later epoch really beats it.
        best = load_checkpoint(args.out / "best.pth")["score"] if (args.out / "best.pth").exists() else ckpt.get("score", -1.0)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg["train"]["ema_decay"]), use_buffers=True)
    opt = make_optimizer(model, cfg["train"])
    sched = make_scheduler(opt, cfg["train"], len(loader), start)
    # Loss scaling is only needed for float16; bfloat16 has float32's range.
    scaler = torch.amp.GradScaler(device.type, enabled=cfg["train"]["amp"] and device.type == "cuda" and cfg["train"].get("amp_dtype", "float16") == "float16")
    val_infer = {**cfg["infer"], "tta": False}  # faster per-epoch validation; tune.py uses the full settings

    for epoch in range(start + 1, cfg["train"]["epochs"] + 1):
        start = time.time()
        losses = train_one_epoch(model, ema, loader, opt, sched, scaler, cfg, device)
        weights = ema.module.state_dict()
        save_checkpoint(args.out / "last.pth", weights, cfg, epoch=epoch)
        if epoch % cfg["train"]["val_every"] and epoch != cfg["train"]["epochs"]:
            log_json(args.out / "log.jsonl", {"epoch": epoch, **losses, "seconds": round(time.time() - start)})
            print(json.dumps({"epoch": epoch, **losses}))
            continue
        result = evaluate(ema.module, val_ds, val_infer, cfg["metric"])
        record = {"epoch": epoch, **losses, **{k: result[k] for k in ("miou", "mrecall", "score")}, "seconds": round(time.time() - start)}
        log_json(args.out / "log.jsonl", record)
        print(json.dumps(record))
        if result["score"] > best:
            best = result["score"]
            save_checkpoint(args.out / "best.pth", weights, cfg, epoch=epoch, score=best)
    print(f"best validation score: {best:.4f}")


if __name__ == "__main__":
    main()
