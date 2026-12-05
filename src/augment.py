"""Paired image+mask augmentations: downscale, flips, rot90, mild JPEG/blur."""

import io

import numpy as np
from PIL import Image, ImageFilter

RESAMPLERS = (Image.BILINEAR, Image.BICUBIC, Image.LANCZOS)


def augment(image: np.ndarray, mask: np.ndarray, cfg: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Apply the same geometric changes to image (HWC) and mask (HW); JPEG/blur touch the image only."""
    if cfg.get("flip"):
        if rng.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if rng.random() < 0.5:
            image, mask = image[::-1], mask[::-1]
    if cfg.get("rot90") and image.shape[0] == image.shape[1]:
        k = int(rng.integers(4))
        image, mask = np.rot90(image, k), np.rot90(mask, k)
    if rng.random() < cfg.get("jpeg_prob", 0.0):
        image = jpeg(image, int(rng.integers(*cfg["jpeg_quality"], endpoint=True)))
    if rng.random() < cfg.get("blur_prob", 0.0):
        image = blur(image, float(rng.uniform(*cfg["blur_sigma"])))
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    """Re-encode an RGB uint8 image as JPEG."""
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(image)).save(buf, format="JPEG", quality=quality)
    return np.asarray(Image.open(buf).convert("RGB"))


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur an RGB uint8 image."""
    return np.asarray(Image.fromarray(np.ascontiguousarray(image)).filter(ImageFilter.GaussianBlur(sigma)))


def downscale(image: np.ndarray, mask: np.ndarray, cfg: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Shrink the whole photo and mask by a random factor, like web-resized photos.

    Held-out photos under 1 MP with no JPEG grid score 0.93 vs 0.98 for the rest; resizing wipes
    the camera noise and 8x8 grid the model leans on. Runs on the full photo, before cropping.
    """
    if rng.random() >= cfg.get("downscale_prob", 0.0):
        return image, mask
    f = float(rng.uniform(*cfg["downscale_range"]))
    size = (max(1, round(image.shape[1] * f)), max(1, round(image.shape[0] * f)))
    small = Image.fromarray(np.ascontiguousarray(image)).resize(size, RESAMPLERS[int(rng.integers(len(RESAMPLERS)))])
    small_mask = Image.fromarray(np.ascontiguousarray(mask).astype(np.uint8)).resize(size, Image.NEAREST)
    return np.asarray(small), np.asarray(small_mask).astype(mask.dtype)
