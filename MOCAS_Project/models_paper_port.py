"""Paper-architecture port using the Transformer implementation in this folder.

The paper's MMFGM/FFM modules are not present in the supplied runnable source.
This port assembles those modules around the authors' TransformerEncoder. MOCAS
features are already window summaries, so the paper's raw time/frequency feature
extractor is supplied by the preprocessed feature vectors instead. The MI loss
uses a symmetric InfoNCE estimator because the source does not provide a
continuous-feature estimator implementation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from models_recovery import MutualInformationContrastiveLoss


class PaperMissingFeatureGenerator(nn.Module):
    """Transformer MMFGM that predicts withheld modality feature sequences."""

    def __init__(self, available_dim: int, missing_dim: int, hidden_dim: int = 128,
                 heads: int = 4, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        # Import lazily: this optional author-code port needs supplementary
        # modules that are not required by the other model architectures.
        from modules.transformer import TransformerEncoder

        self.input_projection = nn.Linear(available_dim, hidden_dim)
        self.encoder = TransformerEncoder(
            embed_dim=hidden_dim,
            num_heads=heads,
            layers=layers,
            attn_dropout=dropout,
            relu_dropout=dropout,
            res_dropout=dropout,
            embed_dropout=dropout,
            attn_mask=False,
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, missing_dim)

    def forward(self, available_sequence):
        batch, length, _ = available_sequence.shape
        hidden = self.input_projection(available_sequence).transpose(0, 1)
        # The authors' Transformer uses this mask only to identify padding rows.
        # Ones mark every timestamp as a real position and yield its sinusoidal index.
        positions = torch.ones(batch, length, dtype=torch.long, device=available_sequence.device)
        hidden = self.encoder(hidden, positions=positions).transpose(0, 1)
        return self.output_projection(self.output_norm(hidden))


class PaperFeatureFusion(nn.Module):
    """Channel-attention FFM followed by the paper's three-layer FC classifier."""

    def __init__(self, feature_dim: int, num_classes: int, hidden_dim: int = 128,
                 dropout: float = 0.3, reduction: int = 8):
        super().__init__()
        bottleneck = max(8, feature_dim // reduction)
        self.squeeze = nn.Linear(feature_dim, bottleneck)
        self.excite = nn.Linear(bottleneck, feature_dim)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, feature_sequence):
        channel_descriptor = feature_sequence.mean(dim=1)
        channel_weights = torch.sigmoid(self.excite(F.relu(self.squeeze(channel_descriptor))))
        attended = feature_sequence * channel_weights.unsqueeze(1)
        fused = attended.mean(dim=1)
        return self.classifier(fused)


class PaperMissingModalityModel(nn.Module):
    """MMFGM reconstruction, mutual-information objective, FFM, and classifier."""

    def __init__(self, total_features: int, available_indices, missing_indices,
                 available_group_indices, num_classes: int, generator_hidden: int = 128,
                 classifier_hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.total_features = total_features
        self.register_buffer("available_indices", torch.as_tensor(available_indices, dtype=torch.long))
        self.register_buffer("missing_indices", torch.as_tensor(missing_indices, dtype=torch.long))
        self.group_buffer_names = []
        for i, indices in enumerate(available_group_indices):
            name = f"available_group_{i}"
            self.register_buffer(name, torch.as_tensor(indices, dtype=torch.long))
            self.group_buffer_names.append(name)

        self.generator = PaperMissingFeatureGenerator(
            len(available_indices), len(missing_indices), hidden_dim=generator_hidden,
            dropout=dropout,
        )
        self.mi_objective = MutualInformationContrastiveLoss(
            len(missing_indices), [len(indices) for indices in available_group_indices],
        )
        self.fusion = PaperFeatureFusion(total_features, num_classes, classifier_hidden, dropout)

    def forward(self, complete_sequence):
        available = complete_sequence.index_select(-1, self.available_indices)
        generated = self.generator(available)
        fused_input = complete_sequence.new_zeros(
            complete_sequence.shape[0], complete_sequence.shape[1], self.total_features,
        )
        fused_input.index_copy_(-1, self.available_indices, available)
        fused_input.index_copy_(-1, self.missing_indices, generated)
        logits = self.fusion(fused_input)
        available_groups = [
            available.index_select(-1, getattr(self, name)) for name in self.group_buffer_names
        ]
        mi_loss = self.mi_objective(generated, available_groups)
        return logits, generated, mi_loss
