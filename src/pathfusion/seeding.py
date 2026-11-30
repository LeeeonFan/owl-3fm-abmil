"""Reproducible randomness.

Every random choice in the pipeline uses a seed derived from the single global
``seed`` in the config plus a fixed list of keys (purpose, epoch, patient id,
...). Derived seeds do not depend on iteration order, worker count or machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from typing import Any

import numpy as np


def derive_seed(base: int, *keys: Any) -> int:
    """Deterministic 31-bit seed from a base seed and any keys."""
    blob = json.dumps([int(base), *[str(k) for k in keys]], separators=(",", ":"))
    return int(hashlib.sha256(blob.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def rng(base: int, *keys: Any) -> np.random.Generator:
    return np.random.default_rng(derive_seed(base, *keys))


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch; request deterministic kernels.

    Some CUDA ops have no deterministic implementation; with warn_only=True
    PyTorch warns instead of failing, and the warning ends up in the job log.
    """
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
