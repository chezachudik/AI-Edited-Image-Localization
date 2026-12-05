"""Competition metric: per-image IoU and Recall, empty-mask rules, weighted final score."""

from collections.abc import Iterable

import numpy as np


def image_scores(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Return (IoU, Recall) for one image. Both empty -> (1, 1); exactly one empty -> (0, 0)."""
    pred, gt = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    has_pred, has_gt = pred.any(), gt.any()
    if not has_pred and not has_gt:
        return 1.0, 1.0
    if not has_pred or not has_gt:
        return 0.0, 0.0
    tp = np.count_nonzero(pred & gt)
    fp = np.count_nonzero(pred & ~gt)
    fn = np.count_nonzero(~pred & gt)
    return tp / (tp + fp + fn), tp / (tp + fn)


def final_score(miou: float, mrecall: float, w_iou: float, w_recall: float) -> float:
    """Weighted combination used for ranking."""
    return w_iou * miou + w_recall * mrecall


def evaluate_masks(pairs: Iterable[tuple[np.ndarray, np.ndarray]], w_iou: float, w_recall: float) -> dict:
    """Average per-image scores over (pred, gt) pairs and return miou, mrecall, score and per-image lists."""
    ious, recalls = [], []
    for pred, gt in pairs:
        iou, recall = image_scores(pred, gt)
        ious.append(iou)
        recalls.append(recall)
    if not ious:
        raise ValueError("No images to evaluate")
    miou, mrecall = float(np.mean(ious)), float(np.mean(recalls))
    return {
        "miou": miou,
        "mrecall": mrecall,
        "score": final_score(miou, mrecall, w_iou, w_recall),
        "iou": ious,
        "recall": recalls,
    }
