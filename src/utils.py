"""Helpers: seeding, config loading, logging, checkpoint save/load."""

import copy
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """CUDA if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def deep_merge(base: dict, override: dict) -> dict:
    """Return `base` with `override` merged in recursively."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        out[key] = deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_config(path: str | Path) -> dict:
    """Load a YAML config, following its optional `base:` file relative to the same folder."""
    import yaml  # training-only dependency; inference reads the config stored in the checkpoint

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = cfg.pop("base", None)
    return deep_merge(load_config(path.parent / base), cfg) if base else cfg


def git_commit() -> str:
    """Current git commit hash, or "unknown" outside a repo."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def log_json(path: Path, record: dict) -> None:
    """Append one JSON record per line."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def save_checkpoint(path: Path, state_dict: dict, cfg: dict, **extra) -> None:
    """Save weights plus the full config, so inference needs nothing else."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state_dict, "config": cfg, **extra}, path)


def load_checkpoint(path: str | Path) -> dict:
    """Load a checkpoint on CPU and check it has weights and a config."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "config" not in ckpt:
        raise ValueError(f"{path} is not a checkpoint saved by src.utils.save_checkpoint")
    return ckpt
