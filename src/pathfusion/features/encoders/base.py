"""Encoder interface."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, ClassVar, Dict, Optional, Tuple

import torch
from torch import nn

from pathfusion.features.encoders.weights import WEIGHTS, WeightSpec

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Encoder(nn.Module):
    """Frozen tile encoder.

    Subclasses set ``name``, ``embed_dim``, ``mean``/``std`` (from the model
    card) and implement ``create_backbone`` and ``embed``.
    """

    name: ClassVar[str]
    embed_dim: ClassVar[int]
    input_size: ClassVar[int] = 224
    mean: ClassVar[Tuple[float, float, float]] = IMAGENET_MEAN
    std: ClassVar[Tuple[float, float, float]] = IMAGENET_STD

    def __init__(self, backbone: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.backbone = backbone
        self.register_buffer("_mean", torch.tensor(self.mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor(self.std).view(1, 3, 1, 1), persistent=False)

    @classmethod
    def weight_spec(cls) -> Optional[WeightSpec]:
        return WEIGHTS.get(cls.name)

    @classmethod
    @abstractmethod
    def create_backbone(cls) -> nn.Module:
        """Build the network with pretrained weights exactly as the model card says."""

    @classmethod
    def build(cls) -> "Encoder":
        encoder = cls(cls.create_backbone())
        encoder.eval()
        encoder.requires_grad_(False)
        return encoder

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """uint8 (B, 3, H, W) in [0, 255] -> normalized float."""
        if x.dtype != torch.uint8:
            raise TypeError(f"{self.name}: expected uint8 tiles, got {x.dtype}")
        if x.shape[-2:] != (self.input_size, self.input_size):
            raise ValueError(f"{self.name}: expected {self.input_size}px tiles, got {tuple(x.shape[-2:])}")
        x = x.float().div_(255.0)
        return (x - self._mean) / self._std

    @abstractmethod
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Normalized tiles -> (B, embed_dim)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(self.preprocess(x))

    def describe(self) -> Dict[str, Any]:
        spec = self.weight_spec()
        return {
            "encoder": self.name,
            "embed_dim": self.embed_dim,
            "input_size": self.input_size,
            "mean": list(self.mean),
            "std": list(self.std),
            "repo": spec.repo if spec else None,
            "revision": spec.revision if spec else None,
        }
