"""Task definitions. Each module registers its task types with
``@register("task", name)``; they are discovered automatically.

A concrete dataset/endpoint (e.g. OWL BCR) is usually just a YAML file in
``configs/task/`` that selects a registered task type and maps manifest columns.
"""

from __future__ import annotations

from typing import Any, Mapping

from pathfusion.config import to_dict
from pathfusion.registry import get_registry
from pathfusion.tasks.base import Task


def build_task(task_cfg: Mapping[str, Any]) -> Task:
    """Instantiate the task type named by ``task_cfg['type']``."""
    cfg = to_dict(task_cfg)
    return get_registry("task").build(cfg["type"], cfg)


__all__ = ["Task", "build_task"]
