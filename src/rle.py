"""RLE encode/decode. The single source of truth for mask <-> RLE conversion.

An RLE string is "start length start length ...". `start` is the index of the
first pixel (0 or 1) and `order` is the scan order used to flatten the mask:
"F" walks down each column first (classic Kaggle), "C" walks along each row.
Both come from the dataset spec via the config; never hard-code them.
"""

import numpy as np

EMPTY_TOKENS = {"", "nan", "none", "-"}


def rle_decode(rle: str | None, shape: tuple[int, int], start: int = 1, order: str = "F") -> np.ndarray:
    """Decode an RLE string into a uint8 mask of `shape` (height, width)."""
    height, width = shape
    flat = np.zeros(height * width, dtype=np.uint8)
    if rle is None or str(rle).strip().lower() in EMPTY_TOKENS:
        return flat.reshape(shape, order=order)

    nums = np.asarray(str(rle).split(), dtype=np.int64)
    if nums.size % 2:
        raise ValueError(f"RLE has an odd number of values ({nums.size})")
    starts, lengths = nums[0::2] - start, nums[1::2]
    if (starts < 0).any() or (lengths <= 0).any() or (starts + lengths > flat.size).any():
        raise ValueError(f"RLE runs fall outside a {height}x{width} image (start={start}, order={order})")
    for s, n in zip(starts, lengths):
        flat[s : s + n] = 1
    return flat.reshape(shape, order=order)


def rle_encode(mask: np.ndarray, start: int = 1, order: str = "F") -> str:
    """Encode a 2-D mask (nonzero = edited) as an RLE string; empty mask gives ""."""
    flat = np.asarray(mask).astype(bool).flatten(order=order).astype(np.int8)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flat, [0]])))
    runs = edges.reshape(-1, 2)
    runs[:, 1] -= runs[:, 0]
    runs[:, 0] += start
    return " ".join(map(str, runs.ravel()))
