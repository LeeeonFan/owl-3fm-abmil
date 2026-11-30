"""Runtime checks shared by GPU entry points."""

from __future__ import annotations

import os
from typing import Mapping, Optional

import torch


class GPUUnavailableError(RuntimeError):
    pass


def gpu_allocated(env: Optional[Mapping[str, str]] = None) -> bool:
    """True when the scheduler gave this job a GPU."""
    env = os.environ if env is None else env
    for key in ("SLURM_GPUS_ON_NODE", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS"):
        value = env.get(key, "")
        if value and value not in ("0", "N/A"):
            return True
    return False


def resource_usage() -> dict:
    """Peak GPU memory of this process and current host RSS (for sizing requests)."""
    import psutil

    out = {"resources/host_rss_gb": psutil.Process().memory_info().rss / 1e9}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        out["resources/gpu_max_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
        out["resources/gpu_max_reserved_gb"] = torch.cuda.max_memory_reserved() / 1e9
    return out


def select_device(require_gpu_if_allocated: bool = True) -> torch.device:
    """CUDA if available. Fail fast when a GPU was allocated but cannot be used,
    instead of silently running on the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if require_gpu_if_allocated and gpu_allocated():
        raise GPUUnavailableError(
            "a GPU was allocated to this job but PyTorch cannot use it "
            f"(torch {torch.__version__}, built for CUDA {torch.version.cuda}); "
            "run slurm/gpu_check.sbatch to diagnose")
    return torch.device("cpu")
