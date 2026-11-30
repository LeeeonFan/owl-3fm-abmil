"""Virchow2 (Paige). Model card: https://huggingface.co/paige-ai/Virchow2

Embedding = concat(class token, mean of patch tokens) = 2 x 1280 = 2560,
skipping the 4 register tokens (output tokens 1..4).
"""

from __future__ import annotations

import torch
from torch import nn

from pathfusion.features.encoders.base import IMAGENET_MEAN, IMAGENET_STD, Encoder
from pathfusion.registry import register

NUM_REGISTER_TOKENS = 4


def virchow2_pool(tokens: torch.Tensor) -> torch.Tensor:
    """(B, 1 + 4 + P, C) -> (B, 2C)."""
    class_token = tokens[:, 0]
    patch_tokens = tokens[:, 1 + NUM_REGISTER_TOKENS:]
    return torch.cat([class_token, patch_tokens.mean(dim=1)], dim=-1)


@register("encoder", "virchow2")
class Virchow2(Encoder):
    name = "virchow2"
    embed_dim = 2560
    mean = IMAGENET_MEAN
    std = IMAGENET_STD

    @classmethod
    def create_backbone(cls) -> nn.Module:
        import timm
        from timm.layers import SwiGLUPacked

        return timm.create_model(
            cls.weight_spec().timm_id, pretrained=True,
            mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU,
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return virchow2_pool(self.backbone(x))
