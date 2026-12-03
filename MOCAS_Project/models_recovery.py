"""Missing-feature generation and attention fusion for MOCAS.

This module follows the supplied code's sequence modeling and late-fusion style,
while adding a Transformer feature generator for modality groups absent at test.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MissingFeatureGenerator(nn.Module):
    """Generate a missing modality feature sequence from the available streams."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128,
                 heads: int = 4, layers: int = 2, dropout: float = 0.2,
                 use_positional_encoding: bool = True):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.use_positional_encoding = use_positional_encoding
        block = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(block, num_layers=layers)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, output_dim)

    def forward(self, available_sequence):
        hidden = self.input_projection(available_sequence)
        if self.use_positional_encoding:
            length, width = hidden.shape[1], hidden.shape[2]
            positions = torch.arange(length, dtype=hidden.dtype, device=hidden.device).unsqueeze(1)
            frequencies = torch.exp(
                torch.arange(0, width, 2, dtype=hidden.dtype, device=hidden.device)
                * (-torch.log(torch.tensor(10000.0, dtype=hidden.dtype, device=hidden.device)) / width)
            )
            positional = torch.zeros(length, width, dtype=hidden.dtype, device=hidden.device)
            positional[:, 0::2] = torch.sin(positions * frequencies)
            positional[:, 1::2] = torch.cos(positions * frequencies[:positional[:, 1::2].shape[1]])
            hidden = hidden + positional.unsqueeze(0)
        hidden = self.transformer(hidden)
        return self.output_projection(self.output_norm(hidden))


class MutualInformationContrastiveLoss(nn.Module):
    """InfoNCE lower-bound objective between generated and available modalities."""

    def __init__(self, missing_dim: int, available_dims, projection_dim: int = 64, temperature: float = 0.12):
        super().__init__()
        self.missing_projection = nn.Linear(missing_dim, projection_dim)
        self.available_projections = nn.ModuleList(
            [nn.Linear(dim, projection_dim) for dim in available_dims]
        )
        self.temperature = temperature

    def forward(self, generated_sequence, available_sequences):
        generated = generated_sequence.mean(dim=1)
        z_missing = F.normalize(self.missing_projection(generated), dim=-1)
        losses = []
        batch_size = generated.shape[0]
        labels = torch.arange(batch_size, device=generated.device)
        for projection, sequence in zip(self.available_projections, available_sequences):
            z_available = F.normalize(projection(sequence.mean(dim=1)), dim=-1)
            similarities = z_missing @ z_available.T / self.temperature
            losses.append(0.5 * (
                F.cross_entropy(similarities, labels)
                + F.cross_entropy(similarities.T, labels)
            ))
        if not losses:
            return generated.sum() * 0.0
        return torch.stack(losses).mean()


class ChannelAttentionClassifier(nn.Module):
    """Squeeze-and-excitation channel fusion followed by a temporal GRU head."""

    def __init__(self, feature_dim: int, num_classes: int, hidden_dim: int = 96,
                 dropout: float = 0.3, reduction: int = 8):
        super().__init__()
        bottleneck = max(8, feature_dim // reduction)
        self.channel_gate = nn.Sequential(
            nn.Linear(feature_dim, bottleneck), nn.GELU(),
            nn.Linear(bottleneck, feature_dim), nn.Sigmoid(),
        )
        self.temporal = nn.GRU(feature_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Dropout(dropout / 2), nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, feature_sequence):
        descriptor = feature_sequence.mean(dim=1)
        weights = self.channel_gate(descriptor)
        attended = feature_sequence * weights.unsqueeze(1)
        _, hidden = self.temporal(attended)
        return self.classifier(hidden[-1])


class MissingModalityRecoveryModel(nn.Module):
    """Generate omitted channels, fuse them, and predict workload labels."""

    def __init__(self, total_features: int, available_indices, missing_indices,
                 available_group_indices, num_classes: int, hidden_dim: int = 128,
                 classifier_hidden: int = 96, dropout: float = 0.3,
                 use_positional_encoding: bool = True):
        super().__init__()
        self.total_features = total_features
        self.register_buffer("available_indices", torch.as_tensor(available_indices, dtype=torch.long))
        self.register_buffer("missing_indices", torch.as_tensor(missing_indices, dtype=torch.long))
        self.group_buffer_names = []
        for i, indices in enumerate(available_group_indices):
            name = f"available_group_{i}"
            self.register_buffer(name, torch.as_tensor(indices, dtype=torch.long))
            self.group_buffer_names.append(name)
        self.generator = MissingFeatureGenerator(
            len(available_indices), len(missing_indices), hidden_dim=hidden_dim, dropout=dropout,
            use_positional_encoding=use_positional_encoding,
        )
        group_dims = [len(indices) for indices in available_group_indices]
        self.mi_loss = MutualInformationContrastiveLoss(len(missing_indices), group_dims)
        self.fusion = ChannelAttentionClassifier(
            total_features, num_classes, hidden_dim=classifier_hidden, dropout=dropout,
        )

    def forward(self, complete_sequence):
        available = complete_sequence.index_select(-1, self.available_indices)
        generated = self.generator(available)
        reconstructed = complete_sequence.new_zeros(
            complete_sequence.shape[0], complete_sequence.shape[1], self.total_features,
        )
        reconstructed.index_copy_(-1, self.available_indices, available)
        reconstructed.index_copy_(-1, self.missing_indices, generated)
        logits = self.fusion(reconstructed)
        available_groups = [
            available.index_select(-1, getattr(self, name)) for name in self.group_buffer_names
        ]
        mi_loss = self.mi_loss(generated, available_groups)
        return logits, generated, mi_loss
