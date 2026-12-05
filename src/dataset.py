"""Dataset: loads images and RLE masks, random native-resolution crops, positive-crop sampling."""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.augment import augment, downscale
from src.rle import rle_decode

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

# RLE strings of large masks exceed csv's default 128 KB field limit; 2**31 - 1 also fits Windows' C long.
csv.field_size_limit(2**31 - 1)


def image_id(name: str) -> str:
    """Normalise an id or file name to the bare id ("abc.png" -> "abc")."""
    return Path(name).stem


def read_labels(csv_path: Path, id_col: str, rle_col: str) -> dict[str, str]:
    """Read {image id: RLE string} from the label CSV."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Label CSV not found: {csv_path}")
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = {id_col, rle_col} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing columns {missing}; found {reader.fieldnames}")
        return {image_id(row[id_col]): row[rle_col] or "" for row in reader}


def index_images(folder: Path) -> dict[str, Path]:
    """Map image id -> file path for every image in `folder`."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")
    index: dict[str, Path] = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in IMAGE_EXTS:
            if path.stem in index:
                raise ValueError(f"Two images share the id {path.stem!r} in {folder}")
            index[path.stem] = path
    return index


def read_split(path: Path) -> dict[str, str]:
    """Read {image id: "train" | "val"} from splits.csv."""
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}. Run scripts/make_splits.py first.")
    with open(path, newline="", encoding="utf-8") as f:
        return {row["id"]: row["fold"] for row in csv.DictReader(f)}


def load_image(path: Path) -> np.ndarray:
    """Read an image as RGB uint8 (H, W, 3)."""
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))  # a writable copy; torch warns on read-only arrays


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """RGB uint8 (H, W, 3) -> float tensor (3, H, W) in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0


def build_items(data_root: Path, data_cfg: dict, split_path: Path, fold: str) -> list[tuple[Path, str]]:
    """List (image path, RLE) pairs for one fold of the training data."""
    labels = read_labels(data_root / data_cfg["train_csv"], data_cfg["id_col"], data_cfg["rle_col"])
    images = index_images(data_root / data_cfg["train_images"])
    ids = sorted(i for i, f in read_split(split_path).items() if f == fold)
    missing = [i for i in ids if i not in images or i not in labels]
    if missing:
        raise FileNotFoundError(f"{len(missing)} ids in the split have no image or label, e.g. {missing[:3]}")
    return [(images[i], labels[i]) for i in ids]


def random_crop(
    image: np.ndarray, mask: np.ndarray, size: int, pos_prob: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Crop `size` x `size`; with probability `pos_prob` the crop contains an edited pixel."""
    pad_h, pad_w = max(0, size - image.shape[0]), max(0, size - image.shape[1])
    if pad_h or pad_w:  # reflect both, so padded pixels keep their true labels
        image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="reflect")
    h, w = mask.shape
    if mask.any() and rng.random() < pos_prob:
        ys, xs = np.nonzero(mask)
        k = int(rng.integers(len(ys)))
        top = int(np.clip(ys[k] - rng.integers(size), 0, h - size))
        left = int(np.clip(xs[k] - rng.integers(size), 0, w - size))
    else:
        top, left = int(rng.integers(h - size + 1)), int(rng.integers(w - size + 1))
    return image[top : top + size, left : left + size], mask[top : top + size, left : left + size]


class SegDataset(Dataset):
    """Full images with their masks, or (when `crop` is set) a stack of `crops_per_image` random crops.

    Several crops per decoded image keep the GPU fed with few loader workers: decoding a 5 MP WebP
    costs ~0.17 s, and on Windows every worker holds its own copy of torch in memory.
    """

    def __init__(
        self, items: list[tuple[Path, str]], data_cfg: dict, aug_cfg: dict | None = None,
        crop: int | None = None, pos_crop_prob: float = 0.0, crops_per_image: int = 1,
    ):
        self.items, self.data_cfg, self.aug_cfg = items, data_cfg, aug_cfg
        self.crop, self.pos_crop_prob, self.crops_per_image = crop, pos_crop_prob, crops_per_image

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        path, rle = self.items[idx]
        image = load_image(path)
        mask = rle_decode(rle, image.shape[:2], self.data_cfg["rle_start"], self.data_cfg["rle_order"])
        # Derive from torch's RNG, which DataLoader seeds differently in every worker.
        rng = np.random.default_rng(int(torch.randint(2**31, ())))
        if self.aug_cfg:
            image, mask = downscale(image, mask, self.aug_cfg, rng)
        if not self.crop:
            return {**self._sample(image, mask, rng), "id": path.stem}
        crops = [self._sample(*random_crop(image, mask, self.crop, self.pos_crop_prob, rng), rng) for _ in range(self.crops_per_image)]
        return {**{k: torch.stack([c[k] for c in crops]) for k in crops[0]}, "id": path.stem}

    def _sample(self, image: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> dict:
        """Augment one image/mask pair and convert it to tensors."""
        if self.aug_cfg:
            image, mask = augment(image, mask, self.aug_cfg, rng)
        mask_t = torch.from_numpy(np.ascontiguousarray(mask)).float()[None]
        return {"image": to_tensor(image), "mask": mask_t, "label": (mask_t.amax() > 0).float()}


def collate_crops(batch: list[dict]) -> dict:
    """Join the crop stacks of several images into one flat batch (images x crops_per_image)."""
    return {k: torch.cat([b[k] for b in batch]) for k in ("image", "mask", "label")}
