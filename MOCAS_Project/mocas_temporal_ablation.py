"""Temporal, subject-safe modality ablation on the generated MOCAS CSV splits.

The generated files contain standardized, window-level features plus recording
metadata. This adapter makes short ordered sequences within each recording and
uses one LSTM per selected modality followed by attention-based late fusion.
It is an adaptation inspired by the supplied LSTM/late-fusion code, not an
exact reproduction of the paper's MMFGM/FFM method.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset


PRESETS = {
    "all": ["EEG", "EEG_POWER", "EMOTIV_METRICS", "BVP_PPG", "GSR", "HR", "IBI", "BEHAVIOR"],
    "no_eeg": ["BVP_PPG", "GSR", "HR", "IBI", "BEHAVIOR"],
    "physio_only": ["BVP_PPG", "GSR", "HR", "IBI"],
    "minimal_physio": ["BVP_PPG", "GSR"],
    "behavior_only": ["BEHAVIOR"],
    "eeg_only": ["EEG", "EEG_POWER", "EMOTIV_METRICS"],
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def feature_groups(feature_names: Sequence[str], summary: dict) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {name: [] for name in summary["modalities"]}
    for i, column in enumerate(feature_names):
        for modality, prefixes in summary["modalities"].items():
            if any(column == p or column.startswith(p + "_") for p in prefixes):
                groups[modality].append(i)
                break
    missing = [name for name, idx in groups.items() if not idx]
    if missing:
        raise ValueError(f"No feature columns matched modalities: {missing}")
    return groups


def load_split(csv_path: Path, feature_names: Sequence[str], class_names: Sequence[str]):
    required = {"subject", "source_file", "window_start_row", "window_end_row", "sampling_rate", "target"}
    df = pd.read_csv(csv_path)
    absent = required.difference(df.columns)
    if absent:
        raise ValueError(f"{csv_path.name} is missing required metadata columns: {sorted(absent)}")
    absent_features = set(feature_names).difference(df.columns)
    if absent_features:
        raise ValueError(f"{csv_path.name} is missing {len(absent_features)} feature columns")
    x = df.loc[:, feature_names].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(np.float32)
    label_ids = {name: i for i, name in enumerate(class_names)}
    unknown = sorted(set(df["target"].astype(str)) - set(label_ids))
    if unknown:
        raise ValueError(f"Unknown labels in {csv_path.name}: {unknown}")
    y = df["target"].astype(str).map(label_ids).to_numpy(np.int64)
    return df, x, y


class WindowSequenceDataset(Dataset):
    """Index sequences within subject/recording boundaries and reject time gaps."""

    def __init__(self, frame, features, labels, sequence_length: int, sequence_stride: int, step_seconds: float):
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(np.array(labels, dtype=np.int64, copy=True))
        self.sequences: List[np.ndarray] = []
        self.endpoints: List[int] = []
        for _, group in frame.groupby(["subject", "source_file"], sort=False, dropna=False):
            group = group.sort_values(["window_start_row", "window_end_row"], kind="stable")
            rows = group.index.to_numpy(dtype=np.int64)
            starts = group["window_start_row"].to_numpy(dtype=np.float64)
            rates = group["sampling_rate"].to_numpy(dtype=np.float64)
            if len(rows) < sequence_length:
                continue
            nominal_rate = float(np.nanmedian(rates))
            step_rows = max(1, int(round(step_seconds * nominal_rate)))
            for begin in range(0, len(rows) - sequence_length + 1, sequence_stride):
                ids = rows[begin:begin + sequence_length]
                row_starts = starts[begin:begin + sequence_length]
                if not np.all(np.diff(row_starts) == step_rows):
                    continue
                self.sequences.append(ids)
                self.endpoints.append(int(ids[-1]))
        if not self.sequences:
            raise ValueError("No contiguous temporal sequences were formed. Check step_seconds and window row metadata.")
        self.sequence_indices = torch.from_numpy(np.stack(self.sequences).astype(np.int64))
        self.endpoint_indices = torch.tensor(self.endpoints, dtype=torch.long)

    def __len__(self):
        return len(self.endpoints)

    def __getitem__(self, index):
        ids = self.sequence_indices[index]
        endpoint = self.endpoint_indices[index]
        return self.features[ids], self.labels[endpoint]


class TemporalLateFusion(nn.Module):
    """Per-modality projection and LSTM encoders with learned modality attention."""

    def __init__(self, modality_dims: Sequence[int], num_classes: int, hidden: int = 48, dropout: float = 0.35):
        super().__init__()
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
            for dim in modality_dims
        ])
        self.temporal = nn.ModuleList([
            nn.LSTM(hidden, hidden, batch_first=True) for _ in modality_dims
        ])
        self.attention = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.Tanh(), nn.Linear(hidden // 2, 1))
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Dropout(dropout / 2), nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x, modality_slices):
        tokens = []
        for encoder, recurrent, indices in zip(self.encoders, self.temporal, modality_slices):
            _, (hidden, _) = recurrent(encoder(x.index_select(-1, indices)))
            tokens.append(hidden[-1])
        token_matrix = torch.stack(tokens, dim=1)
        weights = torch.softmax(self.attention(token_matrix).squeeze(-1), dim=1)
        fused = torch.sum(token_matrix * weights.unsqueeze(-1), dim=1)
        return self.classifier(fused)


def evaluate(model, loader, modality_slices, device, class_names):
    model.eval()
    truths, predictions = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            predictions.extend(model(x, modality_slices).argmax(dim=1).cpu().tolist())
            truths.extend(y.cpu().tolist())
    return {
        "accuracy": float(accuracy_score(truths, predictions)),
        "macro_f1": float(f1_score(truths, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truths, predictions, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(truths, predictions, labels=list(range(len(class_names)))).tolist(),
        "classification_report": classification_report(truths, predictions, labels=list(range(len(class_names))),
                                                        target_names=list(class_names), output_dict=True, zero_division=0),
    }


def run_preset(args, preset, selected_modalities, data, feature_map, class_names, device):
    modality_slices: List[torch.Tensor] = []
    kept_columns: List[int] = []
    modality_dims = []
    for name in selected_modalities:
        columns = feature_map[name]
        local_indices = list(range(len(kept_columns), len(kept_columns) + len(columns)))
        modality_slices.append(torch.tensor(local_indices, dtype=torch.long, device=device))
        kept_columns.extend(columns)
        modality_dims.append(len(columns))

    datasets = {}
    for split, (frame, features, labels) in data.items():
        selected_x = np.ascontiguousarray(features[:, kept_columns], dtype=np.float32)
        datasets[split] = WindowSequenceDataset(frame, selected_x, labels, args.sequence_length,
                                               args.sequence_stride, args.step_seconds)
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=device.type == "cuda"),
        "val": DataLoader(datasets["val"], batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=device.type == "cuda"),
        "test": DataLoader(datasets["test"], batch_size=args.batch_size, shuffle=False,
                           num_workers=args.num_workers, pin_memory=device.type == "cuda"),
    }
    counts = np.bincount(data["train"][2], minlength=len(class_names)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1) / len(counts)
    model = TemporalLateFusion(modality_dims, len(class_names), args.hidden, args.dropout).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device),
                                  label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_f1 = -1.0
    best_state = None
    stale_epochs = 0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            if args.input_noise > 0:
                x = x + torch.randn_like(x) * args.input_noise
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x, modality_slices), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            running_loss += loss.item() * len(y)
            seen += len(y)
        val_metrics = evaluate(model, loaders["val"], modality_slices, device, class_names)
        print(f"{preset} | epoch {epoch:03d} | train_loss {running_loss / max(1, seen):.4f} | "
              f"val_macro_f1 {val_metrics['macro_f1']:.4f}")
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(model, loaders["test"], modality_slices, device, class_names)
    return {
        "preset": preset,
        "modalities": selected_modalities,
        "features": len(kept_columns),
        "sequence_length": args.sequence_length,
        "sequence_stride": args.sequence_stride,
        "train_sequences": len(datasets["train"]),
        "validation_sequences": len(datasets["val"]),
        "test_sequences": len(datasets["test"]),
        "best_validation_macro_f1": best_f1,
        "test": test_metrics,
        "seconds": round(time.time() - start, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Temporal MOCAS modality-removal experiments using generated CSV windows")
    parser.add_argument("--data_dir", required=True, help="Folder containing train.csv, val.csv, test.csv and JSON metadata")
    parser.add_argument("--presets", nargs="+", choices=list(PRESETS), default=["all", "no_eeg", "physio_only", "minimal_physio", "behavior_only"])
    parser.add_argument("--modalities", nargs="+", help="Custom modality names, e.g. --modalities GSR HR")
    parser.add_argument("--sequence_length", type=int, default=8)
    parser.add_argument("--sequence_stride", type=int, default=1)
    parser.add_argument("--step_seconds", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--input_noise", type=float, default=0.02)
    parser.add_argument("--label_smoothing", type=float, default=0.03)
    parser.add_argument("--gradient_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="temporal_ablation_results.json")
    args = parser.parse_args()
    if args.sequence_length < 1 or args.sequence_stride < 1:
        parser.error("sequence_length and sequence_stride must be positive")

    set_seed(args.seed)
    root = Path(args.data_dir)
    with open(root / "dataset_summary.json", encoding="utf-8") as handle:
        summary = json.load(handle)
    with open(root / "scaler.json", encoding="utf-8") as handle:
        feature_names = json.load(handle)["feature_names"]
    class_names = summary["target_classes"]
    modality_map = feature_groups(feature_names, summary)
    step_seconds = args.step_seconds or float(summary["step_seconds"])
    args.step_seconds = step_seconds
    data = {
        split: load_split(root / f"{split}.csv", feature_names, class_names)
        for split in ("train", "val", "test")
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; classes: {class_names}; step: {step_seconds:g}s; "
          f"subjects: train={data['train'][0]['subject'].nunique()}, "
          f"val={data['val'][0]['subject'].nunique()}, test={data['test'][0]['subject'].nunique()}")

    experiments = []
    combinations = [("custom", args.modalities)] if args.modalities else [(name, PRESETS[name]) for name in args.presets]
    for name, modalities in combinations:
        unknown = sorted(set(modalities) - set(modality_map))
        if unknown:
            parser.error(f"Unknown modality names {unknown}; choose from {list(modality_map)}")
        experiments.append(run_preset(args, name, modalities, data, modality_map, class_names, device))

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = root / output_path
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(experiments, handle, indent=2)
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
