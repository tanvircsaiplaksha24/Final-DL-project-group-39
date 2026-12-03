"""Paper-style missing-modality recovery experiments on generated MOCAS windows.

Training receives complete modality features and learns to reconstruct the
selected missing feature groups. Evaluation withholds those groups from the
generator and classifier path; only their generated features reach fusion.
The subject-disjoint train/validation/test CSV split is preserved.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from mocas_temporal_ablation import TemporalLateFusion, feature_groups, load_split, set_seed
from dataset import MOCASCSVSequenceDataset
from models_recovery import ChannelAttentionClassifier, MissingModalityRecoveryModel
from models_paper_port import PaperFeatureFusion, PaperMissingModalityModel
from models_modality_transformer import ModalitySubsetTransformer


SCENARIOS = {
    "full": [],
    "eeg": ["EEG"],
    "bvp": ["BVP_PPG"],
    "gsr": ["GSR"],
    "hr": ["HR"],
    "ibi": ["IBI"],
    "behavior": ["BEHAVIOR"],
    "eeg_bvp": ["EEG", "BVP_PPG"],
    "eeg_gsr": ["EEG", "GSR"],
    "eeg_bvp_gsr": ["EEG", "BVP_PPG", "GSR"],
    "bvp_gsr": ["BVP_PPG", "GSR"],
    "eeg_behavior": ["EEG", "BEHAVIOR"],
    "eeg_gsr_behavior": ["EEG", "GSR", "BEHAVIOR"],
    "eeg_gsr_bvp_behavior": ["EEG", "GSR", "BVP_PPG", "BEHAVIOR"],
    "eeg_empatica": ["EEG", "BVP_PPG", "GSR", "HR", "IBI"],
}


class FullInputModel(nn.Module):
    def __init__(self, feature_dim, num_classes, hidden_dim, dropout, architecture):
        super().__init__()
        if architecture == "modality_transformer":
            self.fusion = ModalitySubsetTransformer(feature_dim, num_classes, hidden_dim, dropout=dropout)
        elif architecture in {"paper_port", "available_only"}:
            self.fusion = PaperFeatureFusion(feature_dim, num_classes, hidden_dim, dropout)
        else:
            self.fusion = ChannelAttentionClassifier(feature_dim, num_classes, hidden_dim, dropout)

    def forward(self, x):
        return self.fusion(x)


class AvailableOnlyModel(nn.Module):
    """Classifier that drops unavailable modalities instead of imputing them."""
    def __init__(self, total_features, available_indices, num_classes, hidden_dim, dropout,
                 architecture="available_only"):
        super().__init__()
        self.register_buffer("available_indices", torch.as_tensor(available_indices, dtype=torch.long))
        if architecture == "modality_transformer":
            self.fusion = ModalitySubsetTransformer(len(available_indices), num_classes,
                                                    hidden_dim, dropout=dropout)
        else:
            self.fusion = PaperFeatureFusion(len(available_indices), num_classes, hidden_dim, dropout)

    def forward(self, x):
        return self.fusion(x.index_select(-1, self.available_indices))


class LateFusionReducedModel(nn.Module):
    """LSTM late fusion over the modalities retained in an ablation."""
    def __init__(self, modality_groups, missing_names, num_classes, hidden, dropout):
        super().__init__()
        kept = [(name, indices) for name, indices in modality_groups.items() if name not in missing_names]
        self.encoder = TemporalLateFusion([len(indices) for _, indices in kept], num_classes,
                                          hidden=hidden, dropout=dropout)
        self.index_names = []
        for index, (name, indices) in enumerate(kept):
            buffer_name = f"modality_indices_{index}"
            self.register_buffer(buffer_name, torch.as_tensor(indices, dtype=torch.long))
            self.index_names.append(buffer_name)

    def forward(self, x):
        indices = [getattr(self, name) for name in self.index_names]
        return self.encoder(x, indices)


def make_groups(base_groups):
    return {
        "EEG": base_groups["EEG"] + base_groups["EEG_POWER"] + base_groups["EMOTIV_METRICS"],
        "BVP_PPG": base_groups["BVP_PPG"],
        "GSR": base_groups["GSR"],
        "HR": base_groups["HR"],
        "IBI": base_groups["IBI"],
        "BEHAVIOR": base_groups["BEHAVIOR"],
    }


def build_recovery_model(modality_groups, missing_names, num_features, num_classes, args, device,
                         use_positional_encoding):
    missing_indices = sorted(i for name in missing_names for i in modality_groups[name])
    available_indices = [i for i in range(num_features) if i not in set(missing_indices)]
    if args.architecture == "late_fusion":
        return LateFusionReducedModel(modality_groups, missing_names, num_classes,
                                      hidden=max(24, args.classifier_hidden // 2),
                                      dropout=args.dropout).to(device)
    if args.architecture in {"available_only", "modality_transformer"}:
        return AvailableOnlyModel(num_features, available_indices, num_classes,
                                  args.classifier_hidden, args.dropout,
                                  args.architecture).to(device)
    if not missing_indices:
        return FullInputModel(num_features, num_classes, args.classifier_hidden, args.dropout,
                              args.architecture).to(device)

    global_to_local = {global_index: local_index for local_index, global_index in enumerate(available_indices)}
    available_group_indices = []
    for name, indices in modality_groups.items():
        if name not in missing_names:
            available_group_indices.append([global_to_local[i] for i in indices])
    if args.architecture == "paper_port":
        return PaperMissingModalityModel(
            total_features=num_features,
            available_indices=available_indices,
            missing_indices=missing_indices,
            available_group_indices=available_group_indices,
            num_classes=num_classes,
            generator_hidden=args.generator_hidden,
            classifier_hidden=args.classifier_hidden,
            dropout=args.dropout,
        ).to(device)
    return MissingModalityRecoveryModel(
        total_features=num_features,
        available_indices=available_indices,
        missing_indices=missing_indices,
        available_group_indices=available_group_indices,
        num_classes=num_classes,
        hidden_dim=args.generator_hidden,
        classifier_hidden=args.classifier_hidden,
        dropout=args.dropout,
        use_positional_encoding=use_positional_encoding,
    ).to(device)


def make_loaders(data, args, step_seconds, device):
    datasets = {
        split: MOCASCSVSequenceDataset(frame, features, labels, args.sequence_length,
                                       args.sequence_stride, step_seconds)
        for split, (frame, features, labels) in data.items()
    }
    return datasets, {
        split: DataLoader(dataset, batch_size=args.batch_size, shuffle=(split == "train"),
                          num_workers=args.num_workers, pin_memory=device.type == "cuda")
        for split, dataset in datasets.items()
    }


def paper_style_split(frame, features, labels):
    """Make chronological 80/20 train/test partitions inside every recording.

    Reserve the final 10% of each recording's 80% development portion for
    validation (72/8/20 overall). Keeping the split chronological preserves
    temporal sequences and avoids randomly interleaving adjacent overlapping
    windows across train and test.
    """
    train_ids, val_ids, test_ids = [], [], []
    groups = frame.groupby(["subject", "source_file"], sort=False, dropna=False).indices
    constant_label_recordings = sum(
        frame.iloc[np.asarray(ids, dtype=np.int64)]["target"].nunique(dropna=False) == 1
        for ids in groups.values()
    )
    if constant_label_recordings == len(groups):
        warnings.warn(
            "Every recording has one workload label, while paper_80_20 divides each recording "
            "between train/validation/test. This can yield an optimistic same-recording score; "
            "use within_subject_recording_holdout for unseen-trial evaluation.",
            RuntimeWarning,
        )
    for ids in groups.values():
        ids = np.asarray(ids, dtype=np.int64)
        order = np.argsort(frame.iloc[ids]["window_start_row"].to_numpy(), kind="stable")
        ids = ids[order]
        n = len(ids)
        if n < 3:
            train_ids.extend(ids.tolist())
            continue
        cut_train = max(1, min(n - 1, int(round(n * 0.72))))
        cut_val = max(cut_train + 1, min(n - 1, int(round(n * 0.80))))
        train_ids.extend(ids[:cut_train].tolist())
        val_ids.extend(ids[cut_train:cut_val].tolist())
        test_ids.extend(ids[cut_val:].tolist())

    if not val_ids or not test_ids:
        raise ValueError("Paper-style split needs recordings long enough to create train/val/test windows.")

    scaler = StandardScaler()
    scaler.fit(features[np.asarray(train_ids, dtype=np.int64)])

    def select(ids):
        ids = np.asarray(ids, dtype=np.int64)
        scaled = scaler.transform(features[ids]).astype(np.float32, copy=False)
        return (frame.iloc[ids].reset_index(drop=True), scaled, labels[ids])

    return {"train": select(train_ids), "val": select(val_ids), "test": select(test_ids)}


def within_subject_purged_split(frame, features, labels, purge_windows=4):
    """Chronological 72/8/20 split inside each recording with purged boundaries.

    This is the closest sequence-safe interpretation of the reference paper's
    80/20 per-subject protocol available from the prepared windows: 80% is the
    development portion (72% train, 8% validation), and 20% is test. Four
    window rows on either side of both boundaries are excluded so 10-second
    windows sampled every 3 seconds cannot share raw time across partitions.
    Subjects and recordings still occur in all partitions by design.
    """
    train_ids, val_ids, test_ids = [], [], []
    groups = frame.groupby(["subject", "source_file"], sort=False, dropna=False).indices
    for ids in groups.values():
        ids = np.asarray(ids, dtype=np.int64)
        order = np.argsort(frame.iloc[ids]["window_start_row"].to_numpy(), kind="stable")
        ids = ids[order]
        n = len(ids)
        if n < 3:
            continue
        cut_train = int(round(n * 0.72))
        cut_val = int(round(n * 0.80))
        train_end = max(0, cut_train - purge_windows)
        val_start = min(n, cut_train + purge_windows)
        val_end = max(val_start, cut_val - purge_windows)
        test_start = min(n, cut_val + purge_windows)
        train_ids.extend(ids[:train_end].tolist())
        val_ids.extend(ids[val_start:val_end].tolist())
        test_ids.extend(ids[test_start:].tolist())

    if not train_ids or not val_ids or not test_ids:
        raise ValueError("Purged within-subject split produced an empty partition")
    scaler = StandardScaler().fit(features[np.asarray(train_ids, dtype=np.int64)])

    def select(ids):
        ids = np.asarray(ids, dtype=np.int64)
        scaled = scaler.transform(features[ids]).astype(np.float32, copy=False)
        return (frame.iloc[ids].reset_index(drop=True), scaled, labels[ids])

    return {"train": select(train_ids), "val": select(val_ids), "test": select(test_ids)}


def within_subject_60_10_20_purged_split(frame, features, labels, purge_windows=4):
    """Chronological 60/10/20 split inside each recording with a 10% guard gap.

    The 60% training portion is followed by 10% validation, a 10% unused
    guard interval, then the final 20% test portion. Four rows are additionally
    purged around train/validation and guard/test boundaries to prevent
    overlapping 10-second windows sampled every 3 seconds from crossing them.
    """
    train_ids, val_ids, test_ids = [], [], []
    groups = frame.groupby(["subject", "source_file"], sort=False, dropna=False).indices
    for ids in groups.values():
        ids = np.asarray(ids, dtype=np.int64)
        order = np.argsort(frame.iloc[ids]["window_start_row"].to_numpy(), kind="stable")
        ids = ids[order]
        n = len(ids)
        if n < 10:
            continue
        cut_train = int(round(n * 0.60))
        cut_val = int(round(n * 0.70))
        cut_test = int(round(n * 0.80))
        train_end = max(0, cut_train - purge_windows)
        val_start = min(n, cut_train + purge_windows)
        val_end = max(val_start, cut_val - purge_windows)
        test_start = min(n, cut_test + purge_windows)
        train_ids.extend(ids[:train_end].tolist())
        val_ids.extend(ids[val_start:val_end].tolist())
        test_ids.extend(ids[test_start:].tolist())

    if not train_ids or not val_ids or not test_ids:
        raise ValueError("60/10/20 purged split produced an empty partition")
    scaler = StandardScaler().fit(features[np.asarray(train_ids, dtype=np.int64)])

    def select(ids):
        ids = np.asarray(ids, dtype=np.int64)
        scaled = scaler.transform(features[ids]).astype(np.float32, copy=False)
        return (frame.iloc[ids].reset_index(drop=True), scaled, labels[ids])

    return {"train": select(train_ids), "val": select(val_ids), "test": select(test_ids)}


def within_subject_recording_holdout_split(frame, features, labels, seed=42, purge_windows=4):
    """Split within each person while keeping each test recording wholly unseen.

    Per participant, choose whole source recordings closest to 20% of their
    windows for test. The remaining recordings form the 80% development set;
    the final 10% of each development recording is validation. A purge gap
    separates train and validation windows to prevent overlapping raw windows
    crossing that boundary.
    """
    rng = np.random.default_rng(seed)
    train_ids, val_ids, test_ids = [], [], []
    records = frame.groupby(["subject", "source_file"], sort=False, dropna=False).indices
    by_subject = {}
    for (subject, source_file), ids in records.items():
        by_subject.setdefault(str(subject), []).append((str(source_file), np.asarray(ids, dtype=np.int64)))

    for subject, recordings in sorted(by_subject.items()):
        recordings = list(recordings)
        order = rng.permutation(len(recordings))
        recordings = [recordings[i] for i in order]
        total = sum(len(ids) for _, ids in recordings)
        target = 0.20 * total
        chosen = []
        chosen_n = 0
        # Greedily select whole files that most closely approach 20%, while
        # retaining at least one training recording for this participant.
        remaining = list(recordings)
        while len(remaining) > 1:
            next_idx = min(range(len(remaining)),
                           key=lambda i: abs(target - (chosen_n + len(remaining[i][1]))))
            candidate_n = chosen_n + len(remaining[next_idx][1])
            if chosen and abs(target - candidate_n) > abs(target - chosen_n):
                break
            chosen.append(remaining.pop(next_idx))
            chosen_n = candidate_n
            if chosen_n >= target:
                break
        dev = remaining
        if not chosen or not dev:
            raise ValueError(f"Could not make a recording-held-out split for {subject}")
        for _, ids in chosen:
            test_ids.extend(ids.tolist())
        for _, ids in dev:
            order_rows = np.argsort(frame.iloc[ids]["window_start_row"].to_numpy(), kind="stable")
            ids = ids[order_rows]
            n = len(ids)
            cut = int(round(n * 0.90))
            train_end = max(1, cut - purge_windows)
            val_start = min(n - 1, cut + purge_windows)
            train_ids.extend(ids[:train_end].tolist())
            val_ids.extend(ids[val_start:].tolist())

    scaler = StandardScaler().fit(features[np.asarray(train_ids, dtype=np.int64)])

    def select(ids):
        ids = np.asarray(ids, dtype=np.int64)
        scaled = scaler.transform(features[ids]).astype(np.float32, copy=False)
        return (frame.iloc[ids].reset_index(drop=True), scaled, labels[ids])

    return {"train": select(train_ids), "val": select(val_ids), "test": select(test_ids)}


def subject_group_folds(frame, features, labels, seed, n_splits, normalization):
    """Yield fold data with disjoint subjects and train-only feature scaling."""
    subjects = frame["subject"].astype(str).to_numpy()
    unique_subjects = np.unique(subjects)
    if n_splits < 2 or n_splits > len(unique_subjects):
        raise ValueError(f"cv_folds must be between 2 and {len(unique_subjects)} subjects")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_number, (trainval_ids, test_ids) in enumerate(
        splitter.split(np.zeros(len(frame)), labels, groups=subjects), start=1
    ):
        trainval_groups = subjects[trainval_ids]
        val_splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=seed + fold_number
        )
        train_rel, val_rel = next(val_splitter.split(
            np.zeros(len(trainval_ids)), labels[trainval_ids], groups=trainval_groups
        ))
        train_ids = trainval_ids[train_rel]
        val_ids = trainval_ids[val_rel]
        scaler = StandardScaler().fit(features[train_ids])

        def select(ids):
            ids = np.asarray(ids, dtype=np.int64)
            selected_frame = frame.iloc[ids].reset_index(drop=True)
            scaled = scaler.transform(features[ids]).astype(np.float32, copy=False)
            if normalization == "per_subject":
                for subject_rows in selected_frame.groupby("subject", sort=False).indices.values():
                    subject_rows = np.asarray(subject_rows, dtype=np.int64)
                    local = scaled[subject_rows]
                    mean = local.mean(axis=0, keepdims=True)
                    std = local.std(axis=0, keepdims=True)
                    scaled[subject_rows] = (local - mean) / np.where(std > 1e-6, std, 1.0)
            return selected_frame, scaled, labels[ids]

        fold_data = {"train": select(train_ids), "val": select(val_ids), "test": select(test_ids)}
        fold_subjects = {
            "train": sorted(np.unique(subjects[train_ids]).tolist()),
            "validation": sorted(np.unique(subjects[val_ids]).tolist()),
            "test": sorted(np.unique(subjects[test_ids]).tolist()),
        }
        yield fold_number, fold_data, fold_subjects


def run_subject_group_cv(frame, features, labels, modality_groups, class_names, args, device, step_seconds):
    fold_results = {scenario: [] for scenario in args.scenarios}
    fold_subjects = []
    for fold_number, data, subjects in subject_group_folds(
        frame, features, labels, args.seed, args.cv_folds, args.normalization
    ):
        fold_subjects.append({"fold": fold_number, **subjects})
        print(f"\nFold {fold_number}/{args.cv_folds}: subjects "
              f"train/val/test={len(subjects['train'])}/{len(subjects['validation'])}/{len(subjects['test'])}")
        datasets, loaders = make_loaders(data, args, step_seconds, device)
        for scenario in args.scenarios:
            set_seed(args.seed + fold_number)
            result = run_scenario(scenario, SCENARIOS[scenario], modality_groups,
                                  data, loaders, datasets, class_names, args, device)
            result["fold"] = fold_number
            result["subject_ids"] = subjects
            result["normalization"] = args.normalization
            fold_results[scenario].append(result)

    metric_names = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
                    "macro_precision", "macro_recall"]
    summaries = []
    for scenario, runs in fold_results.items():
        summary = {}
        for metric in metric_names:
            values = np.asarray([run["test"][metric] for run in runs], dtype=np.float64)
            summary[metric] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
        reconstruction_names = ("reconstruction_mse", "reconstruction_mae", "zero_baseline_mse",
                                "reconstruction_mse_reduction_vs_zero")
        reconstruction_summary = {}
        if runs and "reconstruction_mse" in runs[0]["test"]:
            for metric in reconstruction_names:
                values = np.asarray([run["test"][metric] for run in runs], dtype=np.float64)
                reconstruction_summary[metric] = {
                    "mean": float(values.mean()), "std": float(values.std(ddof=1))
                }
            modality_names = sorted(runs[0]["test"].get("reconstruction_by_modality", {}))
            reconstruction_summary["by_modality"] = {}
            for modality in modality_names:
                reconstruction_summary["by_modality"][modality] = {}
                for metric in ("mse", "mae", "zero_baseline_mse", "mse_reduction_vs_zero"):
                    values = np.asarray([
                        run["test"]["reconstruction_by_modality"][modality][metric]
                        for run in runs
                    ], dtype=np.float64)
                    reconstruction_summary["by_modality"][modality][metric] = {
                        "mean": float(values.mean()), "std": float(values.std(ddof=1))
                    }
        summaries.append({"scenario": scenario, "architecture": args.architecture,
                          "split_protocol": "subject_group_cv", "folds": runs,
                          "test_metrics_mean_std": summary,
                          "reconstruction_metrics_mean_std": reconstruction_summary})
    return {"split_protocol": "subject_group_cv", "cv_folds": args.cv_folds,
            "total_subjects": int(frame["subject"].nunique()), "fold_subjects": fold_subjects,
            "results": summaries}


def evaluate(model, loader, class_names, device, use_recovery, missing_names=None, modality_groups=None):
    model.eval()
    truth, prediction = [], []
    reconstruction_sq_error = 0.0
    reconstruction_abs_error = 0.0
    reconstruction_count = 0
    zero_baseline_sq_error = 0.0
    reconstruction_by_modality = {}
    missing_names = list(missing_names or [])
    modality_groups = modality_groups or {}
    missing_index_list = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if use_recovery:
                logits, generated, _ = model(x)
                target = x.index_select(-1, model.missing_indices)
                sq = (generated - target).square()
                reconstruction_sq_error += sq.sum().item()
                reconstruction_abs_error += (generated - target).abs().sum().item()
                zero_baseline_sq_error += target.square().sum().item()
                reconstruction_count += target.numel()
                if not missing_index_list:
                    missing_index_list = model.missing_indices.detach().cpu().tolist()
                local_position = {global_index: i for i, global_index in enumerate(missing_index_list)}
                for name in missing_names:
                    positions = [local_position[i] for i in modality_groups[name]]
                    generated_group = generated.index_select(-1, torch.as_tensor(positions, device=device))
                    target_group = target.index_select(-1, torch.as_tensor(positions, device=device))
                    group_stats = reconstruction_by_modality.setdefault(
                        name, {"squared_error": 0.0, "absolute_error": 0.0,
                               "zero_baseline_squared_error": 0.0, "count": 0})
                    group_stats["squared_error"] += (generated_group - target_group).square().sum().item()
                    group_stats["absolute_error"] += (generated_group - target_group).abs().sum().item()
                    group_stats["zero_baseline_squared_error"] += target_group.square().sum().item()
                    group_stats["count"] += target_group.numel()
            else:
                logits = model(x)
            prediction.extend(logits.argmax(dim=1).cpu().tolist())
            truth.extend(y.cpu().tolist())
    result = {
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, prediction, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(truth, prediction, labels=list(range(len(class_names)))).tolist(),
        "classification_report": classification_report(
            truth, prediction, labels=list(range(len(class_names))), target_names=list(class_names),
            output_dict=True, zero_division=0,
        ),
    }
    macro_precision, macro_recall, _, _ = precision_recall_fscore_support(
        truth, prediction, average="macro", zero_division=0,
    )
    result["macro_precision"] = float(macro_precision)
    result["macro_recall"] = float(macro_recall)
    if reconstruction_count:
        result["reconstruction_mse"] = reconstruction_sq_error / reconstruction_count
        result["reconstruction_mae"] = reconstruction_abs_error / reconstruction_count
        result["zero_baseline_mse"] = zero_baseline_sq_error / reconstruction_count
        result["reconstruction_mse_reduction_vs_zero"] = (
            1.0 - result["reconstruction_mse"] / max(result["zero_baseline_mse"], 1e-12)
        )
        result["reconstruction_by_modality"] = {
            name: {
                "mse": values["squared_error"] / max(values["count"], 1),
                "mae": values["absolute_error"] / max(values["count"], 1),
                "zero_baseline_mse": values["zero_baseline_squared_error"] / max(values["count"], 1),
                "mse_reduction_vs_zero": 1.0 - (
                    values["squared_error"] / max(values["count"], 1)
                ) / max(values["zero_baseline_squared_error"] / max(values["count"], 1), 1e-12),
            }
            for name, values in reconstruction_by_modality.items()
        }
    return result


def train_variant(name, missing_names, modality_groups, data, loaders, datasets, class_names,
                  args, device, variant, use_positional_encoding, reconstruction_weight,
                  mutual_information_weight):
    num_features = data["train"][1].shape[1]
    model = build_recovery_model(modality_groups, missing_names, num_features, len(class_names),
                                 args, device, use_positional_encoding)
    use_recovery = bool(missing_names) and args.architecture in {"paper_port", "approximate"}
    labels = datasets["train"].labels[datasets["train"].endpoint_indices].numpy()
    counts = np.bincount(labels, minlength=len(class_names)).astype(np.float32)
    class_weights = counts.sum() / np.maximum(counts, 1) / len(counts)
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best_val = -1.0
    best_val_metrics = None
    best_state = None
    stale = 0
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = 0.0
        classification_total = 0.0
        reconstruction_total = 0.0
        mutual_information_total = 0.0
        examples = 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            if use_recovery:
                logits, generated, mi_loss = model(x)
                missing_target = x.index_select(-1, model.missing_indices)
                # Balance loss terms by modality so a wide feature group such
                # as EEG does not dominate small groups such as HR or GSR.
                local_position = {int(global_index): i for i, global_index in
                                  enumerate(model.missing_indices.detach().cpu().tolist())}
                per_modality_losses = []
                for modality in missing_names:
                    positions = [local_position[i] for i in modality_groups[modality]]
                    pred_group = generated.index_select(-1, torch.as_tensor(positions, device=device))
                    true_group = missing_target.index_select(-1, torch.as_tensor(positions, device=device))
                    per_modality_losses.append(F.mse_loss(pred_group, true_group))
                reconstruction_loss = torch.stack(per_modality_losses).mean()
                classification_loss = ce_loss(logits, y)
                loss = (classification_loss + reconstruction_weight * reconstruction_loss
                        + mutual_information_weight * mi_loss)
                reconstruction_total += float(reconstruction_loss.detach()) * len(y)
                mutual_information_total += float(mi_loss.detach()) * len(y)
            else:
                logits = model(x)
                loss = ce_loss(logits, y)
                classification_loss = loss
            classification_total += float(classification_loss.detach()) * len(y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            loss_total += float(loss.detach()) * len(y)
            examples += len(y)

        val = evaluate(model, loaders["val"], class_names, device, use_recovery,
                       missing_names, modality_groups)
        print(f"{name}/{variant} | epoch {epoch:03d} | loss {loss_total / max(examples, 1):.4f} | "
              f"CE {classification_total / max(examples, 1):.4f} | "
              f"recon {reconstruction_total / max(examples, 1):.4f} | "
              f"MI {mutual_information_total / max(examples, 1):.4f} | "
              f"val_acc {val['accuracy']:.4f} | val_macro_f1 {val['macro_f1']:.4f} | "
              f"val_weighted_f1 {val['weighted_f1']:.4f}")
        if val["macro_f1"] > best_val:
            best_val = val["macro_f1"]
            best_val_metrics = {key: value for key, value in val.items()
                                if key in {"accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
                                           "macro_precision", "macro_recall"}}
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_metrics, round(time.time() - started, 2)


def run_scenario(name, missing_names, modality_groups, data, loaders, datasets, class_names, args, device):
    if args.architecture == "paper_port":
        variants = [("paper_port", True, args.reconstruction_weight, args.mutual_information_weight)]
    elif missing_names and args.try_tuned_candidate:
        variants = [
            ("baseline", False, 1.0, 0.05),
            ("tuned", True, args.reconstruction_weight, args.mutual_information_weight),
        ]
    else:
        variants = [("baseline", False, args.reconstruction_weight, args.mutual_information_weight)]
    trained = []
    for variant, positional, rec_weight, mi_weight in variants:
        set_seed(args.seed)
        model, validation, seconds = train_variant(
            name, missing_names, modality_groups, data, loaders, datasets, class_names,
            args, device, variant, positional, rec_weight, mi_weight,
        )
        trained.append({"variant": variant, "model": model, "validation": validation, "seconds": seconds})

    selected = trained[0]
    comparisons = [{"variant": item["variant"], "validation": item["validation"]} for item in trained]
    if len(trained) > 1:
        metric_keys = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"]
        candidate = trained[1]
        if all(candidate["validation"][key] >= selected["validation"][key] for key in metric_keys):
            selected = candidate
            print(f"{name}: selected tuned variant; it did not regress any monitored validation metric")
        else:
            print(f"{name}: retained baseline; tuned variant regressed at least one monitored validation metric")

    use_recovery = bool(missing_names) and args.architecture in {"paper_port", "approximate"}
    test = evaluate(selected["model"], loaders["test"], class_names, device, use_recovery,
                    missing_names, modality_groups)
    return {
        "scenario": name,
        "architecture": args.architecture,
        "split_protocol": args.split_protocol,
        "normalization": args.normalization,
        "missing_modalities": missing_names,
        "recovered_feature_count": (sum(len(modality_groups[key]) for key in missing_names)
                                    if use_recovery else 0),
        "train_sequences": len(datasets["train"]),
        "validation_sequences": len(datasets["val"]),
        "test_sequences": len(datasets["test"]),
        "selected_variant": selected["variant"],
        "validation_candidates": comparisons,
        "best_validation_metrics": selected["validation"],
        "test": test,
        "training_seconds": sum(item["seconds"] for item in trained),
    }


def main():
    parser = argparse.ArgumentParser(description="MOCAS missing-modality generation and workload classification")
    parser.add_argument("--data_dir", required=True, help="Folder containing generated CSV splits and JSON metadata")
    parser.add_argument("--architecture", choices=["paper_port", "approximate", "available_only", "late_fusion", "modality_transformer"], default="paper_port",
                        help="paper_port uses the supplied Transformer's encoder with MMFGM/FFM; "
                             "approximate keeps the earlier GRU recovery model; available_only drops "
                             "missing modalities without imputation; late_fusion uses per-modality LSTMs "
                             "with attention and no imputation; modality_transformer adapts the 2026 "
                             "latent-attention architecture to timestamped feature windows")
    parser.add_argument("--split_protocol", choices=["subject_disjoint", "paper_80_20", "within_subject_purged", "within_subject_60_10_20_purged", "within_subject_recording_holdout", "subject_group_cv"],
                        default="subject_disjoint",
                        help="subject_group_cv holds out new people in each fold; paper_80_20 splits within "
                             "each recording; within_subject_purged does the same with boundary gaps; "
                             "within_subject_recording_holdout holds out complete recordings "
                             "for known people; subject_disjoint uses the existing CSV splits")
    parser.add_argument("--cv_folds", type=int, default=5,
                        help="number of person-grouped folds for subject_group_cv")
    parser.add_argument("--normalization", choices=["global", "per_subject"], default="global",
                        help="per_subject standardizes each held-out person's unlabeled features independently")
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS),
                        default=["full", "eeg", "eeg_bvp", "eeg_gsr", "eeg_bvp_gsr"])
    parser.add_argument("--sequence_length", type=int, default=8)
    parser.add_argument("--sequence_stride", type=int, default=4)
    parser.add_argument("--step_seconds", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--generator_hidden", type=int, default=128)
    parser.add_argument("--classifier_hidden", type=int, default=96)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--learning_rate", type=float, default=8e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--reconstruction_weight", type=float, default=0.5,
                        help="reconstruction-loss weight for the tuned candidate")
    parser.add_argument("--mutual_information_weight", type=float, default=0.01,
                        help="contrastive MI-loss weight for the tuned candidate")
    parser.add_argument("--try_tuned_candidate", action="store_true",
                        help="compare positional encoding/loss weights with the baseline on validation")
    parser.add_argument("--label_smoothing", type=float, default=0.03)
    parser.add_argument("--gradient_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="missing_modality_recovery_results.json")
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
    modality_groups = make_groups(feature_groups(feature_names, summary))
    if args.split_protocol in {"paper_80_20", "within_subject_purged", "within_subject_60_10_20_purged", "within_subject_recording_holdout", "subject_group_cv"}:
        full_data = load_split(root / "mocas_all_features.csv", feature_names, class_names)
        if args.split_protocol == "paper_80_20":
            data = paper_style_split(*full_data)
        elif args.split_protocol == "within_subject_purged":
            data = within_subject_purged_split(*full_data)
        elif args.split_protocol == "within_subject_60_10_20_purged":
            data = within_subject_60_10_20_purged_split(*full_data)
        elif args.split_protocol == "within_subject_recording_holdout":
            data = within_subject_recording_holdout_split(*full_data, seed=args.seed)
        else:
            data = None
    else:
        data = {split: load_split(root / f"{split}.csv", feature_names, class_names)
                for split in ("train", "val", "test")}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    step_seconds = args.step_seconds or float(summary["step_seconds"])
    print(f"Device: {device}; step={step_seconds:g}s; sequence_length={args.sequence_length}; "
          f"stride={args.sequence_stride}; protocol={args.split_protocol}")

    if args.split_protocol == "subject_group_cv":
        results = run_subject_group_cv(*full_data, modality_groups, class_names, args, device, step_seconds)
    else:
        print(f"Train/validation/test subjects: {data['train'][0]['subject'].nunique()}/"
              f"{data['val'][0]['subject'].nunique()}/{data['test'][0]['subject'].nunique()}")
        datasets, loaders = make_loaders(data, args, step_seconds, device)
        results = []
        for scenario in args.scenarios:
            missing = SCENARIOS[scenario]
            set_seed(args.seed)
            results.append(run_scenario(scenario, missing, modality_groups, data, loaders, datasets,
                                        class_names, args, device))
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
