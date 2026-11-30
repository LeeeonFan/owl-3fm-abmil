"""H-optimus family (Bioptimus).

Model cards: https://huggingface.co/bioptimus/H-optimus-0 (and H-optimus-1).
ViT-giant/14 with 4 registers; 1536-d output; model-specific mean/std.
"""

from __future__ import annotations

import torch
from torch import nn

from pathfusion.features.encoders.base import Encoder
from pathfusion.registry import register

HOPTIMUS_MEAN = (0.707223, 0.578729, 0.703617)
HOPTIMUS_STD = (0.211883, 0.230117, 0.177517)


class _HOptimus(Encoder):
    embed_dim = 1536
    mean = HOPTIMUS_MEAN
    std = HOPTIMUS_STD

    @classmethod
    def create_backbone(cls) -> nn.Module:
        import timm

        return timm.create_model(
            cls.weight_spec().timm_id, pretrained=True, init_values=1e-5, dynamic_img_size=False,
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


@register("encoder", "hoptimus0")
class HOptimus0(_HOptimus):
    name = "hoptimus0"


@register("encoder", "hoptimus1")
class HOptimus1(_HOptimus):
    """Same loading and normalization as H-optimus-0 per its model card."""

    name = "hoptimus1"
