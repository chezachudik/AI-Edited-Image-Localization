"""Tests: both-empty=1, one-empty=0, hand-computed IoU/Recall cases."""

import numpy as np
import pytest

from src.metric import evaluate_masks, image_scores

EMPTY = np.zeros((4, 4), dtype=bool)


def box(r0, r1, c0, c1):
    m = EMPTY.copy()
    m[r0:r1, c0:c1] = True
    return m


def test_both_empty_is_one():
    assert image_scores(EMPTY, EMPTY) == (1.0, 1.0)


def test_only_one_empty_is_zero():
    assert image_scores(box(0, 1, 0, 1), EMPTY) == (0.0, 0.0)
    assert image_scores(EMPTY, box(0, 1, 0, 1)) == (0.0, 0.0)


def test_hand_computed():
    pred, gt = box(0, 2, 0, 2), box(0, 2, 1, 3)  # 4 px each, overlap 2
    iou, recall = image_scores(pred, gt)
    assert iou == pytest.approx(2 / 6)
    assert recall == pytest.approx(2 / 4)


def test_perfect():
    assert image_scores(box(1, 3, 1, 3), box(1, 3, 1, 3)) == (1.0, 1.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        image_scores(np.zeros((2, 2)), np.zeros((3, 3)))


def test_evaluate_averages_per_image_and_weights():
    pairs = [(EMPTY, EMPTY), (box(0, 2, 0, 2), box(0, 2, 1, 3)), (box(0, 1, 0, 1), EMPTY)]
    r = evaluate_masks(pairs, w_iou=0.6, w_recall=0.4)
    assert r["miou"] == pytest.approx((1 + 2 / 6 + 0) / 3)
    assert r["mrecall"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert r["score"] == pytest.approx(0.6 * r["miou"] + 0.4 * r["mrecall"])
