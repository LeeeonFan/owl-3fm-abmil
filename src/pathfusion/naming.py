"""Deterministic names of output locations, derived from a composed config.

Used by the scripts that write these outputs and by job chains that need to
know them before the jobs run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from pathfusion.config import config_hash


def model_tag(cfg: Dict[str, Any]) -> str:
    m = cfg["model"]
    tag = f"{'+'.join(m['fms'])}-{m['aggregator']['name']}-{m['fusion']['name']}-{m['head']['name']}"
    if (m.get("contrastive") or {}).get("enabled"):
        tag += "-con"
    return tag


def run_group(cfg: Dict[str, Any], mode: str) -> str:
    return f"{mode}-{cfg['task']['name']}-{model_tag(cfg)}-{config_hash(cfg)}"


def run_dir(cfg: Dict[str, Any], mode: str) -> Path:
    return Path(cfg["paths"]["outputs_root"]) / "runs" / run_group(cfg, mode)


def phenotype_dir(cfg: Dict[str, Any], cache_name: str, encoder: Optional[str] = None, k: int = 10) -> Path:
    encoder = encoder or cfg["model"]["fms"][0]
    return (Path(cfg["paths"]["outputs_root"]) / "phenotypes" / cfg["task"]["name"] / cache_name
            / f"{encoder}_k{k}_s{int(cfg['seed'])}")
