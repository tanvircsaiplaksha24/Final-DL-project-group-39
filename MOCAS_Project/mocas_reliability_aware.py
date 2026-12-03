"""Sensor-dependency-aware, uncertainty-gated MOCAS feature recovery.

This is an experimental architecture proposal. It trains over structured
modality masks, predicts a Gaussian distribution for each feature group, and
uses predicted uncertainty to gate generated representations at fusion time.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, precision_recall_fscore_support)
from torch import nn
from torch.utils.data import DataLoader

from dataset import MOCASCSVSequenceDataset
from mocas_missing_recovery import (SCENARIOS, make_groups,
                                    within_subject_recording_holdout_split)
from mocas_temporal_ablation import feature_groups, load_split, set_seed


GROUP_ORDER = ("EEG", "BVP_PPG", "GSR", "HR", "IBI", "BEHAVIOR")
DEVICE_FAILURES = {
    "eeg": ("EEG",),
    "empatica": ("BVP_PPG", "GSR", "HR", "IBI"),
    "webcam": ("BEHAVIOR",),
    "eeg_empatica": ("EEG", "BVP_PPG", "GSR", "HR", "IBI"),
    "eeg_webcam": ("EEG", "BEHAVIOR"),
    "empatica_webcam": ("BVP_PPG", "GSR", "HR", "IBI", "BEHAVIOR"),
}


def make_training_masks():
    """Sample the same realistic masks used for validation and final reporting."""
    return [
        (),
        DEVICE_FAILURES["eeg"],
        DEVICE_FAILURES["empatica"],
        DEVICE_FAILURES["webcam"],
        DEVICE_FAILURES["eeg_empatica"],
        DEVICE_FAILURES["eeg_webcam"],
        DEVICE_FAILURES["empatica_webcam"],
        ("EEG", "BVP_PPG", "GSR"),
        ("EEG", "GSR", "BEHAVIOR"),
    ]


class GraphModalityBlock(nn.Module):
    """Cross-modal attention with a fixed sensor-dependency bias."""

    def __init__(self, hidden: int, heads: int, dependency_bias: torch.Tensor, dropout: float):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.output = nn.Linear(hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(2 * hidden, hidden))
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("dependency_bias", dependency_bias.float())

    def forward(self, x):
        # x: [batch*time, modalities, hidden]
        n, modalities, hidden = x.shape
        qkv = self.qkv(x).reshape(n, modalities, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.head_dim**0.5
        scores = scores + self.dependency_bias[None, None, :, :]
        attended = torch.matmul(scores.softmax(dim=-1), v)
        attended = attended.transpose(1, 2).reshape(n, modalities, hidden)
        x = self.norm1(x + self.dropout(self.output(attended)))
        return self.norm2(x + self.dropout(self.ff(x)))


class ReliabilityAwareRecovery(nn.Module):
    def __init__(self, group_indices, hidden=64, heads=4, layers=2, dropout=0.2,
                 max_sequence_length=32):
        super().__init__()
        self.group_names = list(GROUP_ORDER)
        self.group_indices = {name: list(group_indices[name]) for name in self.group_names}
        self.group_dims = [len(self.group_indices[name]) for name in self.group_names]
        n_groups = len(self.group_names)
        self.hidden = hidden
        self.group_input = nn.ModuleList([nn.Linear(dim, hidden) for dim in self.group_dims])
        self.group_embedding = nn.Parameter(torch.randn(n_groups, hidden) * 0.02)
        self.present_embedding = nn.Embedding(2, hidden)
        self.position = nn.Embedding(max_sequence_length, hidden)

        # Prior links reflect shared hardware and signal derivation: BVP, HR,
        # IBI and GSR come from the wristband; HR and IBI depend on BVP.
        dependency = torch.zeros(n_groups, n_groups)
        dependency.fill_diagonal_(0.15)
        e4 = [1, 2, 3, 4]
        for i in e4:
            for j in e4:
                if i != j:
                    dependency[i, j] = 0.35
        for j in (3, 4):
            dependency[1, j] = 0.85
            dependency[j, 1] = 0.85
        self.graph = GraphModalityBlock(hidden, heads, dependency, dropout)

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=2 * hidden,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(temporal_layer, num_layers=layers)
        self.reconstruction_heads = nn.ModuleList(
            [nn.Linear(hidden, 2 * dim) for dim in self.group_dims]
        )
        self.reliability_gate = nn.Sequential(
            nn.Linear(hidden + 2, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1), nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden + 2 * n_groups, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 3),
        )

    def forward(self, x, missing_names):
        batch, length, _ = x.shape
        device = x.device
        missing = set(missing_names)
        mask = torch.as_tensor([name not in missing for name in self.group_names],
                               device=device, dtype=torch.long)
        tokens = []
        for gi, name in enumerate(self.group_names):
            idx = self.group_indices[name]
            feat = x.index_select(-1, torch.as_tensor(idx, device=device))
            observed = self.group_input[gi](feat)
            absent_token = self.group_embedding[gi].view(1, 1, -1).expand(batch, length, -1)
            token = torch.where(mask[gi].bool(), observed, absent_token)
            tokens.append(token + self.group_embedding[gi] + self.present_embedding(mask[gi]).view(1, 1, -1))
        group_tokens = torch.stack(tokens, dim=2)  # [B,T,G,H]
        pos = self.position(torch.arange(length, device=device)).view(1, length, 1, self.hidden)
        group_tokens = group_tokens + pos

        mixed = self.graph(group_tokens.reshape(batch * length, len(self.group_names), self.hidden))
        mixed = mixed.reshape(batch, length, len(self.group_names), self.hidden)
        temporal_in = mixed.permute(0, 2, 1, 3).reshape(batch * len(self.group_names), length, self.hidden)
        temporal_out = self.temporal(temporal_in).reshape(
            batch, len(self.group_names), length, self.hidden
        ).permute(0, 2, 1, 3)

        means, logvars, gates, uncertainties, representations = [], [], [], [], []
        pooled = temporal_out.mean(dim=1)
        for gi, name in enumerate(self.group_names):
            pred = self.reconstruction_heads[gi](temporal_out[:, :, gi, :])
            mu, logvar = pred.chunk(2, dim=-1)
            logvar = logvar.clamp(-6.0, 4.0)
            means.append(mu)
            logvars.append(logvar)
            observed_representation = pooled[:, gi, :]
            reconstructed_representation = self.group_input[gi](mu).mean(dim=1)
            representations.append(
                observed_representation if name not in missing
                else reconstructed_representation
            )
            uncertainty = logvar.mean(dim=(1, 2)).unsqueeze(-1)
            absent = torch.full_like(uncertainty, float(name in missing))
            learned_gate = self.reliability_gate(torch.cat([pooled[:, gi, :], uncertainty, absent], dim=-1))
            confidence = torch.exp(-0.5 * uncertainty).clamp(0.05, 1.0)
            reliability = learned_gate * (confidence if name in missing else 1.0)
            gates.append(reliability)
            uncertainties.append(uncertainty)
        gates_tensor = torch.cat(gates, dim=1)
        uncertainty_tensor = torch.cat(uncertainties, dim=1)
        representation_tensor = torch.stack(representations, dim=1)
        fused = (representation_tensor * gates_tensor.unsqueeze(-1)).sum(dim=1) / gates_tensor.sum(dim=1, keepdim=True).clamp_min(1e-5)
        logits = self.classifier(torch.cat([fused, mask.float().expand(batch, -1), uncertainty_tensor], dim=-1))
        return logits, means, logvars, gates_tensor


def make_groups(feature_names, summary):
    raw = feature_groups(feature_names, summary)
    merged = {
        "EEG": raw["EEG"] + raw["EEG_POWER"] + raw["EMOTIV_METRICS"],
        "BVP_PPG": raw["BVP_PPG"],
        "GSR": raw["GSR"], "HR": raw["HR"], "IBI": raw["IBI"],
        "BEHAVIOR": raw["BEHAVIOR"],
    }
    return merged


def nll_loss(means, logvars, x, group_indices, missing_names):
    group_losses = []
    for gi, name in enumerate(GROUP_ORDER):
        if name not in missing_names:
            continue
        target = x.index_select(-1, torch.as_tensor(group_indices[name], device=x.device))
        mu, lv = means[gi], logvars[gi]
        group_losses.append(0.5 * (lv + (target - mu).square() * torch.exp(-lv)).mean())
    return torch.stack(group_losses).mean() if group_losses else x.new_zeros(())


@torch.no_grad()
def evaluate(model, loader, group_indices, class_names, missing_names, device):
    model.eval()
    truths, predictions = [], []
    squared, absolute, counts = {}, {}, {}
    gates_by_group = {name: [] for name in GROUP_ORDER}
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, means, logvars, gates = model(x, missing_names)
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        truths.extend(y.cpu().tolist())
        for gi, name in enumerate(GROUP_ORDER):
            gates_by_group[name].extend(gates[:, gi].cpu().tolist())
            if name in missing_names:
                target = x.index_select(-1, torch.as_tensor(group_indices[name], device=device))
                err = means[gi] - target
                squared[name] = squared.get(name, 0.0) + err.square().sum().item()
                absolute[name] = absolute.get(name, 0.0) + err.abs().sum().item()
                counts[name] = counts.get(name, 0) + target.numel()
    p, r, mf1, _ = precision_recall_fscore_support(truths, predictions,
        average="macro", labels=list(range(len(class_names))), zero_division=0)
    result = {
        "accuracy": float(accuracy_score(truths, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(truths, predictions)),
        "macro_f1": float(mf1),
        "macro_precision": float(p), "macro_recall": float(r),
        "per_class": f1_score(truths, predictions, average=None,
                               labels=list(range(len(class_names))), zero_division=0).tolist(),
        "reconstruction_by_group": {
            name: {"rmse": float(np.sqrt(squared[name] / counts[name])),
                   "mae": float(absolute[name] / counts[name])}
            for name in missing_names
        },
        "mean_gate_by_group": {name: float(np.mean(vals)) for name, vals in gates_by_group.items()},
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output", default="reliability_aware_recording_holdout.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--reconstruction_weight", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    root = Path(args.data_dir)
    summary = json.loads((root / "dataset_summary.json").read_text(encoding="utf-8"))
    feature_names = json.loads((root / "scaler.json").read_text(encoding="utf-8"))["feature_names"]
    class_names = summary["target_classes"]
    group_indices = make_groups(feature_names, summary)
    frame, features, labels = load_split(root / "mocas_all_features.csv", feature_names, class_names)
    data = within_subject_recording_holdout_split(frame, features, labels, seed=args.seed)
    step_seconds = float(summary["step_seconds"])
    datasets = {
        split: MOCASCSVSequenceDataset(part[0], part[1], part[2], sequence_length=8,
                                       sequence_stride=8, step_seconds=step_seconds)
        for split, part in data.items()
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = {
        split: DataLoader(ds, batch_size=args.batch_size, shuffle=(split == "train"),
                          num_workers=args.num_workers, pin_memory=device.type == "cuda")
        for split, ds in datasets.items()
    }
    model = ReliabilityAwareRecovery(group_indices, hidden=args.hidden,
                                     dropout=args.dropout).to(device)
    train_labels = datasets["train"].labels[datasets["train"].endpoint_indices].numpy()
    counts = np.bincount(train_labels, minlength=len(class_names)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1) / len(counts)
    ce = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device),
                             label_smoothing=0.03)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    masks = make_training_masks()
    validation_cases = {
        "full": (), "eeg": ("EEG",), "empatica": DEVICE_FAILURES["empatica"],
        "webcam": ("BEHAVIOR",), "eeg_empatica": DEVICE_FAILURES["eeg_empatica"],
        "eeg_webcam": DEVICE_FAILURES["eeg_webcam"],
        "empatica_webcam": DEVICE_FAILURES["empatica_webcam"],
        "eeg_bvp_gsr": ("EEG", "BVP_PPG", "GSR"),
        "eeg_gsr_behavior": ("EEG", "GSR", "BEHAVIOR"),
    }
    best_score, best_state, stale = -1.0, None, 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, ce_values, nll_values = [], [], []
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            missing_names = list(random.choice(masks))
            logits, means, logvars, _ = model(x, missing_names)
            class_loss = ce(logits, y)
            recovery_loss = nll_loss(means, logvars, x, group_indices, missing_names)
            loss = class_loss + args.reconstruction_weight * recovery_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            ce_values.append(float(class_loss.detach()))
            nll_values.append(float(recovery_loss.detach()))

        val_results = {
            name: evaluate(model, loaders["val"], group_indices, class_names,
                           list(missing), device)
            for name, missing in validation_cases.items()
        }
        val_score = float(np.mean([item["macro_f1"] for item in val_results.values()]))
        print(f"epoch {epoch:02d} loss={np.mean(losses):.4f} ce={np.mean(ce_values):.4f} "
              f"nll={np.mean(nll_values):.4f} val_mean_macro_f1={val_score:.4f}", flush=True)
        if val_score > best_score:
            best_score = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("No validation checkpoint was selected")
    model.load_state_dict(best_state)
    test_results = {
        name: evaluate(model, loaders["test"], group_indices, class_names,
                       list(missing), device)
        for name, missing in validation_cases.items()
    }
    payload = {
        "architecture": "sensor_dependency_graph_uncertainty_gated_recovery",
        "split_protocol": "within_subject_recording_holdout",
        "seed": args.seed,
        "train_validation_test_sequences": {k: len(v) for k, v in datasets.items()},
        "participants_each_partition": {k: int(v[0]["subject"].nunique()) for k, v in data.items()},
        "training_masks": [list(x) for x in masks],
        "validation_checkpoint_mean_macro_f1": best_score,
        "test_results": test_results,
        "training_seconds": time.time() - started,
        "notes": [
            "Whole source recordings are held out for testing; same participants occur across partitions.",
            "HR and IBI are grouped with the Empatica wristband in device-failure scenarios.",
            "One split seed; results are exploratory until repeated grouped runs are completed.",
        ],
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = Path.cwd() / output
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {output}")
    for name, result in test_results.items():
        print(f"{name}: acc={result['accuracy']:.4f} bal_acc={result['balanced_accuracy']:.4f} "
              f"macro_f1={result['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
