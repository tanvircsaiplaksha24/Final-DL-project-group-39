"""MOCAS sensor-dropout temporal CNN with availability-aware fusion.

This candidate does not synthesize absent features. It learns group-specific
encoders, masks complete sensor groups during training, fuses only observed
groups, and uses full-view predictions as a consistency teacher.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from dataset import MOCASCSVSequenceDataset
from mocas_missing_recovery import (make_groups, paper_style_split,
                                    within_subject_60_10_20_purged_split,
                                    within_subject_purged_split,
                                    within_subject_recording_holdout_split)
from mocas_temporal_ablation import feature_groups, load_split, set_seed


GROUPS = ("EEG", "BVP_PPG", "GSR", "HR", "IBI", "BEHAVIOR")
CASES = {
    "full": (),
    "eeg": ("EEG",),
    "empatica": ("BVP_PPG", "GSR", "HR", "IBI"),
    "behavior": ("BEHAVIOR",),
    "eeg_empatica": ("EEG", "BVP_PPG", "GSR", "HR", "IBI"),
    "eeg_behavior": ("EEG", "BEHAVIOR"),
    "empatica_behavior": ("BVP_PPG", "GSR", "HR", "IBI", "BEHAVIOR"),
    "eeg_bvp_gsr": ("EEG", "BVP_PPG", "GSR"),
    "eeg_gsr_behavior": ("EEG", "GSR", "BEHAVIOR"),
}


class ResidualTemporalBlock(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(1, width)
        self.conv2 = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(1, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.dropout(F.gelu(self.norm1(self.conv1(x))))
        h = self.dropout(self.norm2(self.conv2(h)))
        return F.gelu(x + h)


class ModalityDropoutTCN(nn.Module):
    def __init__(self, group_indices, sequence_length: int, width=64, heads=4, dropout=0.25):
        super().__init__()
        self.group_indices = {k: list(group_indices[k]) for k in GROUPS}
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(len(self.group_indices[k]), width), nn.LayerNorm(width), nn.GELU())
            for k in GROUPS
        ])
        self.group_embedding = nn.Parameter(torch.randn(len(GROUPS), width) * 0.02)
        self.missing_embedding = nn.Parameter(torch.randn(len(GROUPS), width) * 0.02)
        self.position = nn.Parameter(torch.randn(1, sequence_length, 1, width) * 0.01)
        self.cross_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.temporal = nn.Sequential(
            ResidualTemporalBlock(width, 1, dropout),
            ResidualTemporalBlock(width, 2, dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(2 * width + len(GROUPS), width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, width // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width // 2, 3),
        )

    def forward(self, x, available):
        # available: [batch, groups], where 1 means observed.
        b, t, _ = x.shape
        tokens = []
        for gi, name in enumerate(GROUPS):
            idx = torch.as_tensor(self.group_indices[name], device=x.device)
            z = self.encoders[gi](x.index_select(-1, idx))
            m = available[:, gi].view(b, 1, 1).bool()
            z = torch.where(m, z, self.missing_embedding[gi].view(1, 1, -1))
            tokens.append(z + self.group_embedding[gi])
        z = torch.stack(tokens, dim=2) + self.position[:, :t]
        flat = z.reshape(b * t, len(GROUPS), -1)
        absent = (~available.bool()).unsqueeze(1).expand(b, t, len(GROUPS)).reshape(b * t, len(GROUPS))
        attended, _ = self.cross_attention(flat, flat, flat, key_padding_mask=absent, need_weights=False)
        z = self.cross_norm(flat + attended).reshape(b, t, len(GROUPS), -1)
        weights = available[:, None, :, None].to(x.dtype)
        fused = (z * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1.0)
        h = self.temporal(fused.transpose(1, 2))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1), available.to(x.dtype)], dim=-1)
        return self.classifier(pooled)


def metrics(y_true, y_pred, n_classes):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=range(n_classes), average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(n_classes)).tolist(),
    }


@torch.no_grad()
def evaluate(model, loader, class_names, missing, device):
    model.eval()
    truth, pred = [], []
    avail = torch.as_tensor([[int(g not in missing) for g in GROUPS]], device=device)
    for x, y in loader:
        out = model(x.to(device), avail.expand(len(y), -1))
        truth.extend(y.tolist())
        pred.extend(out.argmax(1).cpu().tolist())
    result = metrics(truth, pred, len(class_names))
    result["per_class_f1"] = f1_score(truth, pred, labels=range(len(class_names)), average=None,
                                      zero_division=0).tolist()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--protocol", choices=["paper_80_20", "within_subject_purged", "within_subject_60_10_20_purged", "within_subject_recording_holdout"],
                   default="within_subject_purged")
    p.add_argument("--output", default="modality_dropout_tcn.json")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--sequence_length", type=int, default=8)
    p.add_argument("--sequence_stride", type=int, default=8)
    p.add_argument("--reconstruction_consistency", type=float, default=0.15)
    args = p.parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    root = Path(args.data_dir)
    summary = json.loads((root / "dataset_summary.json").read_text(encoding="utf-8"))
    feature_names = json.loads((root / "scaler.json").read_text(encoding="utf-8"))["feature_names"]
    class_names = summary["target_classes"]
    groups = make_groups(feature_groups(feature_names, summary))
    frame, features, labels = load_split(root / "mocas_all_features.csv", feature_names, class_names)
    if args.protocol == "paper_80_20":
        split = paper_style_split(frame, features, labels)
    elif args.protocol == "within_subject_purged":
        split = within_subject_purged_split(frame, features, labels)
    elif args.protocol == "within_subject_60_10_20_purged":
        split = within_subject_60_10_20_purged_split(frame, features, labels)
    else:
        split = within_subject_recording_holdout_split(frame, features, labels, seed=args.seed)

    step = float(summary["step_seconds"])
    datasets = {k: MOCASCSVSequenceDataset(v[0], v[1], v[2], sequence_length=args.sequence_length,
                                            sequence_stride=args.sequence_stride, step_seconds=step)
                for k, v in split.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = {k: DataLoader(ds, batch_size=args.batch_size, shuffle=(k == "train"),
                             num_workers=0, pin_memory=device.type == "cuda")
               for k, ds in datasets.items()}
    model = ModalityDropoutTCN(groups, args.sequence_length).to(device)
    counts = np.bincount(datasets["train"].labels[datasets["train"].endpoint_indices].numpy(),
                         minlength=len(class_names)).astype(np.float32)
    weight = counts.sum() / np.maximum(counts, 1) / len(counts)
    ce = nn.CrossEntropyLoss(weight=torch.tensor(weight, device=device, dtype=torch.float32), label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-3)
    mask_list = [torch.as_tensor([[int(g not in missing) for g in GROUPS] for missing in CASES.values()],
                                 dtype=torch.float32, device=device)]
    best, best_state, stale = -1.0, None, 0
    start = time.time()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            # Uniformly cover the nine physically meaningful evaluation masks.
            choices = torch.randint(len(CASES), (len(y),), device=device)
            available = mask_list[0][choices]
            masked_logits = model(x, available)
            with torch.no_grad():
                full_logits = model(x, mask_list[0][0].expand(len(y), -1))
            loss = ce(masked_logits, y) + 0.15 * ce(full_logits, y)
            teacher = F.softmax(full_logits / 2.0, dim=-1)
            student_log = F.log_softmax(masked_logits / 2.0, dim=-1)
            loss = loss + args.reconstruction_consistency * F.kl_div(student_log, teacher,
                                                                       reduction="batchmean") * 4.0
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        val = {name: evaluate(model, loaders["val"], class_names, missing, device)
               for name, missing in CASES.items()}
        val_score = float(np.mean([v["macro_f1"] for v in val.values()]))
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "validation_mean_macro_f1": val_score})
        print(f"epoch {epoch:02d} loss={np.mean(losses):.4f} val_mean_macro_f1={val_score:.4f}", flush=True)
        if val_score > best:
            best, best_state, stale = val_score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    test = {name: evaluate(model, loaders["test"], class_names, missing, device)
            for name, missing in CASES.items()}
    payload = {
        "architecture": "group_specific_modality_dropout_cross_attention_residual_tcn",
        "protocol": args.protocol, "seed": args.seed,
        "participants_each_partition": {k: int(v[0]["subject"].nunique()) for k, v in split.items()},
        "sequences": {k: len(v) for k, v in datasets.items()},
        "best_validation_mean_macro_f1": best, "history": history, "test": test,
        "training_seconds": time.time() - start,
        "notes": ["The Empatica device mask jointly removes BVP/PPG, GSR, HR and IBI.",
                  "Test metrics are exploratory if this test split was previously inspected.",
                  "The model synthesizes no absent-modality values; it is a mask-aware direct classifier."],
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = Path.cwd() / output
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {output}")
    for name, m in test.items():
        print(f"{name}: acc={m['accuracy']:.4f} bal_acc={m['balanced_accuracy']:.4f} macro_f1={m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
