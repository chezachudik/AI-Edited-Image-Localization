"""Tests: RLE round trip, known examples, scan order and start index."""

import numpy as np
import pytest

from src.rle import rle_decode, rle_encode


@pytest.mark.parametrize("start", [0, 1])
@pytest.mark.parametrize("order", ["F", "C"])
def test_round_trip(start, order):
    rng = np.random.default_rng(0)
    mask = (rng.random((37, 53)) > 0.7).astype(np.uint8)
    assert np.array_equal(rle_decode(rle_encode(mask, start, order), mask.shape, start, order), mask)


def test_spec_example_one_indexed_column_major():
    # "3 4 10 2": pixels 3-6 and 10-11 (1-indexed), counted down each column first.
    mask = rle_decode("3 4 10 2", (4, 3), start=1, order="F")
    expected = np.zeros(12, dtype=np.uint8)
    expected[[2, 3, 4, 5, 9, 10]] = 1
    assert np.array_equal(mask, expected.reshape((4, 3), order="F"))
    assert mask[2:, 0].all() and mask[:2, 1].all()


def test_order_matters():
    mask = rle_decode("1 3", (3, 3), start=1, order="F")
    assert mask[:, 0].all() and mask.sum() == 3
    mask = rle_decode("1 3", (3, 3), start=1, order="C")
    assert mask[0, :].all() and mask.sum() == 3


@pytest.mark.parametrize("empty", ["", "  ", None, "nan", "-"])
def test_empty(empty):
    assert rle_decode(empty, (5, 4)).sum() == 0
    assert rle_encode(np.zeros((5, 4))) == ""


def test_full_mask():
    assert rle_encode(np.ones((3, 4)), start=1) == "1 12"


@pytest.mark.parametrize("bad", ["1 2 3", "0 2", "12 2", "5 0"])
def test_invalid_rle_raises(bad):
    with pytest.raises(ValueError):
        rle_decode(bad, (3, 4), start=1)
