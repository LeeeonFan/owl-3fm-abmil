"""UNI2-h (Mahmood Lab). Model card: https://huggingface.co/MahmoodLab/UNI2-h

ViT-giant/14 with 8 register tokens; output is the 1536-d class token.
"""

from __future__ import annotations

import torch
from torch import nn

from pathfusion.features.encoders.base import IMAGENET_MEAN, IMAGENET_STD, Encoder
from pathfusion.registry import register


@register("encoder", "uni2h")
class UNI2h(Encoder):
    name = "uni2h"
    embed_dim = 1536
    mean = IMAGENET_MEAN
    std = IMAGENET_STD

    @classmethod
    def timm_kwargs(cls) -> dict:
        import timm

        # Copied from the model card.
        return {
            "img_size": 224,
            "patch_size": 14,
            "depth": 24,
            "num_heads": 24,
            "init_values": 1e-5,
            "embed_dim": 1536,
            "mlp_ratio": 2.66667 * 2,
            "num_classes": 0,
            "no_embed_class": True,
            "mlp_layer": timm.layers.SwiGLUPacked,
            "act_layer": torch.nn.SiLU,
            "reg_tokens": 8,
            "dynamic_img_size": True,
        }

    @classmethod
    def create_backbone(cls) -> nn.Module:
        import timm

        return timm.create_model(cls.weight_spec().timm_id, pretrained=True, **cls.timm_kwargs())

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
