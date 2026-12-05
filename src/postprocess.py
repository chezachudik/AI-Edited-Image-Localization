"""Post-processing: small-component removal, morphology."""

import numpy as np
from scipy import ndimage


def remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Drop connected components with fewer than `min_area` pixels."""
    if min_area <= 0 or not mask.any():
        return mask
    labels, _ = ndimage.label(mask)
    keep = np.bincount(labels.ravel()) >= min_area
    keep[0] = False  # label 0 is background
    return keep[labels]


def dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Grow the mask by `iterations` pixels (trades IoU for Recall)."""
    return ndimage.binary_dilation(mask, iterations=iterations) if iterations > 0 and mask.any() else mask
