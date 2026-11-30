"""Model-agnostic tile attributions, faithfulness tests and map rendering.

Attributions are computed with respect to the model *inputs* (per-FM tile
features), so they work for every aggregator and fusion method and split
naturally by foundation model. Nothing here depends on a dataset or task;
the scalar to explain comes from ``Task.attribution_target``.
"""

from pathfusion.attribution.gradients import TileAttribution, grad_x_input
from pathfusion.attribution.faithfulness import deletion_test

__all__ = ["TileAttribution", "grad_x_input", "deletion_test"]
