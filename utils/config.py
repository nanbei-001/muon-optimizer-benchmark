from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("debug", "standard", "extended")


def load_config(name):
    config = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))
    parent = config.pop("inherits", None)
    if parent:
        base = load_config(parent)
        for key, value in config.items():
            base[key] = {**base[key], **value} if isinstance(value, dict) else value
        return base
    return config


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    return torch.device(name)
