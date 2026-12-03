"""Compact latent-attention classifier adapted from arXiv:2609.20199.

This project has timestamped engineered feature windows rather than that
paper's synchronized raw biosignals, so this is an architecture adaptation,
not a reproduction of its preprocessing or exact model.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LatentAttentionBlock(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(width * 2, width), nn.Dropout(dropout))

    def forward(self, latent, context):
        q, ctx = self.query_norm(latent), self.context_norm(context)
        latent = latent + self.cross_attention(q, ctx, ctx, need_weights=False)[0]
        q = self.self_norm(latent)
        latent = latent + self.self_attention(q, q, q, need_weights=False)[0]
        return latent + self.ff(self.ff_norm(latent))


class ModalitySubsetTransformer(nn.Module):
    """Perceiver-style latent Transformer accepting any retained feature set."""

    def __init__(self, input_dim: int, num_classes: int, width: int = 96,
                 latent_counts=(24, 20, 16, 12), dropout: float = 0.25):
        super().__init__()
        if width % 4:
            raise ValueError("width must be divisible by four")
        self.input_projection = nn.Sequential(nn.Linear(input_dim, width), nn.LayerNorm(width),
                                              nn.GELU(), nn.Dropout(dropout))
        self.latent = nn.Parameter(torch.randn(1, latent_counts[0], width) * 0.02)
        self.blocks = nn.ModuleList([LatentAttentionBlock(width, 4, dropout) for _ in latent_counts])
        self.latent_counts = tuple(latent_counts)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout),
                                    nn.Linear(width, width // 2), nn.GELU(),
                                    nn.Dropout(dropout / 2), nn.Linear(width // 2, num_classes))

    @staticmethod
    def _position_encoding(length, width, device, dtype):
        pos = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
        div = torch.exp(torch.arange(0, width, 2, device=device, dtype=dtype)
                        * (-math.log(10000.0) / width))
        enc = torch.zeros(length, width, device=device, dtype=dtype)
        enc[:, 0::2] = torch.sin(pos * div)
        enc[:, 1::2] = torch.cos(pos * div[:enc[:, 1::2].shape[1]])
        return enc.unsqueeze(0)

    def forward(self, x):
        context = self.input_projection(x)
        context = context + self._position_encoding(context.shape[1], context.shape[2],
                                                     context.device, context.dtype)
        latent = self.latent.expand(context.shape[0], -1, -1)
        for i, block in enumerate(self.blocks):
            latent = block(latent, context)
            if i + 1 < len(self.blocks):
                latent = F.adaptive_avg_pool1d(latent.transpose(1, 2),
                                                self.latent_counts[i + 1]).transpose(1, 2)
        return self.output(latent.mean(dim=1))
