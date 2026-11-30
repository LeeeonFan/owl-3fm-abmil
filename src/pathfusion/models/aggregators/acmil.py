"""ACMIL: Attention-Challenging MIL (Zhang et al., ECCV 2024), gated-attention variant.

Follows the official implementation (github.com/dazhangyu123/ACMIL,
architecture/transformer.py: ACMIL_GA; Step3_WSI_classification_ACMIL.py):

  * K attention branches (Multiple Branch Attention) on the same tiles;
  * Stochastic Top-K Instance Masking during training: for every branch, a
    random fraction ``mask_drop`` of its ``n_masked_patch`` highest-attention
    tiles is masked out before the softmax;
  * each branch has its own prediction head (supervised with the task loss);
  * the slide embedding uses the branch-averaged softmax attention (no masking
    at evaluation) and goes to the model's normal head;
  * diversity loss: mean pairwise cosine similarity of the branches' softmax
    attention maps (weight 1, minimized).

Survival adaptation: the per-branch classifiers become ``out_dim`` outputs
(1 for Cox) and their loss is the task loss, applied by the trainer through
``branch_outputs`` (weight ``train.branch_loss_weight``; 1.0 in the paper).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from pathfusion.models.base import AggregatorOutput
from pathfusion.registry import register


@register("aggregator", "acmil")
class ACMIL(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, n_token: int = 5, n_masked_patch: int = 10,
                 mask_drop: float = 0.6, out_dim: int = 1, dropout: float = 0.0,
                 entropy_weight: float = 0.0) -> None:
        super().__init__()
        self.out_dim = in_dim
        self.n_token, self.n_masked_patch, self.mask_drop = n_token, n_masked_patch, mask_drop
        self.entropy_weight = entropy_weight
        self.attention_V = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(in_dim, hidden), nn.Sigmoid())
        self.attention_weights = nn.Linear(hidden, n_token)
        self.branch_heads = nn.ModuleList(
            [nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, out_dim)) for _ in range(n_token)])

    def forward(self, h: torch.Tensor) -> AggregatorOutput:
        a = self.attention_weights(self.attention_V(h) * self.attention_U(h)).T.float()  # (K, N)
        if self.n_masked_patch > 0 and self.training:
            k, n = a.shape
            m = min(self.n_masked_patch, n)
            _, top = torch.topk(a, m, dim=-1)
            chosen = torch.argsort(torch.rand(*top.shape, device=a.device), dim=-1)[:, :int(m * self.mask_drop)]
            masked = top[torch.arange(k, device=a.device).unsqueeze(-1), chosen]
            keep = torch.ones(k, n, device=a.device)
            keep.scatter_(-1, masked, 0)
            a_masked = a.masked_fill(keep == 0, -1e9)
        else:
            a_masked = a
        attn = F.softmax(a_masked, dim=1).to(h.dtype)                  # (K, N) per-branch attention
        branch_feats = attn @ h                                        # (K, d)
        branch_outputs = torch.stack([head(branch_feats[i]) for i, head in enumerate(self.branch_heads)])
        bag_attn = F.softmax(a, dim=1).mean(0).to(h.dtype)            # unmasked, averaged over branches
        embedding = bag_attn @ h

        p = F.softmax(a, dim=-1)                                       # diversity on unmasked maps (as in code)
        div = a.new_zeros(())
        pairs = self.n_token * (self.n_token - 1) / 2
        for i in range(self.n_token):
            for j in range(i + 1, self.n_token):
                div = div + F.cosine_similarity(p[i], p[j], dim=-1) / pairs
        aux = div
        if self.entropy_weight > 0:
            aux = aux + self.entropy_weight * (p * F.log_softmax(a, dim=-1)).sum() / self.n_token
        return AggregatorOutput(embedding=embedding, tile_scores=bag_attn, aux_loss=aux,
                                branch_outputs=branch_outputs)
