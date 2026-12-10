import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys

import torch


def environment():
    cuda = torch.cuda.is_available()
    git = None
    if shutil.which("git"):
        git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in (
            "torch", "numpy", "scipy", "pandas", "matplotlib", "PyYAML", "pytest"
        )},
        "cuda_available": cuda,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "gpu_bytes": torch.cuda.get_device_properties(0).total_memory if cuda else None,
        "bf16": torch.cuda.is_bf16_supported() if cuda else False,
        "git_commit": git.stdout.strip() if git and git.returncode == 0 else None,
    }


if __name__ == "__main__":
    print(json.dumps(environment(), indent=2))
