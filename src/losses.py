"""Losses: BCE, Dice, Lovasz, Tversky, edge loss, image-level loss, combined loss."""

import torch
import torch.nn.functional as F

SMOOTH = 1.0


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Soft Dice per image, averaged; an empty prediction on an empty target costs 0."""
    p, t = torch.sigmoid(logits).flatten(1), target.flatten(1)
    inter = (p * t).sum(1)
    return (1 - (2 * inter + SMOOTH) / (p.sum(1) + t.sum(1) + SMOOTH)).mean()


def tversky_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    """Tversky per image; beta > alpha punishes missed pixels more than false alarms."""
    p, t = torch.sigmoid(logits).flatten(1), target.flatten(1)
    tp, fp, fn = (p * t).sum(1), (p * (1 - t)).sum(1), ((1 - p) * t).sum(1)
    return (1 - (tp + SMOOTH) / (tp + alpha * fp + beta * fn + SMOOTH)).mean()


def lovasz_hinge(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Lovasz hinge per image (Berman et al., CVPR 2018), a direct IoU surrogate."""
    losses = []
    for lg, t in zip(logits.flatten(1), target.flatten(1)):
        errors = 1 - lg * (2 * t - 1)
        errors_sorted, perm = torch.sort(errors, descending=True)
        gt_sorted = t[perm]
        inter = gt_sorted.sum() - gt_sorted.cumsum(0)
        union = gt_sorted.sum() + (1 - gt_sorted).cumsum(0)
        jaccard = 1 - inter / union
        grad = torch.cat([jaccard[:1], jaccard[1:] - jaccard[:-1]])
        losses.append(torch.dot(F.relu(errors_sorted), grad))
    return torch.stack(losses).mean()


def edge_target(mask: torch.Tensor) -> torch.Tensor:
    """Thin band around mask borders (dilation minus erosion, 3x3)."""
    return F.max_pool2d(mask, 3, 1, 1) + F.max_pool2d(-mask, 3, 1, 1)


def compute_loss(out: dict, batch: dict, cfg: dict) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted sum of the losses whose weight in `cfg` is > 0; also returns each part."""
    logits, target = out["mask"].float(), batch["mask"]
    # Every real image is edited, but many crops are not; region losses on an empty crop punish any
    # non-zero score and push all probabilities down. Optionally skip those crops (BCE still sees them).
    keep = target.flatten(1).sum(1) > 0 if cfg.get("region_positive_only") else torch.ones(len(target), dtype=torch.bool, device=target.device)

    def region(fn):
        return lambda: fn(logits[keep], target[keep]) if keep.any() else logits.sum() * 0

    terms = {
        "bce": lambda: F.binary_cross_entropy_with_logits(logits, target),
        "dice": region(dice_loss),
        "lovasz": region(lovasz_hinge),
        "tversky": region(lambda lg, t: tversky_loss(lg, t, cfg["tversky_alpha"], cfg["tversky_beta"])),
        "edge": lambda: F.binary_cross_entropy_with_logits(out["edge"].float(), edge_target(target)),
        "cls": lambda: F.binary_cross_entropy_with_logits(out["cls"].float(), batch["label"]),
    }
    for head in ("edge", "cls"):
        if cfg.get(head, 0) > 0 and head not in out:
            raise ValueError(f"loss.{head} > 0 but the model has no {head} head")
    parts = {name: fn() for name, fn in terms.items() if cfg.get(name, 0) > 0}
    total = sum(cfg[name] * value for name, value in parts.items())
    return total, {name: float(value.detach()) for name, value in parts.items()}
