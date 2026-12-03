"""Leakage-safe tabular model search for MOCAS subject-held-out evaluation.

Candidate models and feature subsets are selected using only the validation
participants within each outer fold. The selected model is then evaluated on
that fold's untouched test participants.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from mocas_missing_recovery import make_groups, subject_group_folds
from mocas_temporal_ablation import feature_groups, load_split


def candidates(seed):
    return {
        "extra_trees_leaf10": ExtraTreesClassifier(
            n_estimators=100, min_samples_leaf=10, max_features=0.7,
            class_weight=None, n_jobs=-1, random_state=seed,
        ),
        "hist_gb_leaf15": HistGradientBoostingClassifier(
            max_iter=80, learning_rate=0.08, max_leaf_nodes=15,
            min_samples_leaf=100, l2_regularization=5.0,
            early_stopping=False, random_state=seed,
        ),
        "logistic_c0_2": LogisticRegression(
            C=0.2, max_iter=1200, solver="lbfgs", class_weight=None,
        ),
    }


def metrics(model, x, y):
    pred = model.predict(x)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_train_per_subject", type=int, default=1000)
    p.add_argument("--output", default="tabular_subject_cv.json")
    args = p.parse_args()

    root = Path(args.data_dir)
    summary = json.loads((root / "dataset_summary.json").read_text(encoding="utf-8"))
    feature_names = json.loads((root / "scaler.json").read_text(encoding="utf-8"))["feature_names"]
    class_names = summary["target_classes"]
    groups = make_groups(feature_groups(feature_names, summary))
    frame, features, labels = load_split(root / "mocas_all_features.csv", feature_names, class_names)

    feature_sets = {
        "all": list(range(features.shape[1])),
        "non_eeg": sorted(i for name, idx in groups.items() if name != "EEG" for i in idx),
        "bvp_hr_ibi": sorted(i for name in ("BVP_PPG", "HR", "IBI") for i in groups[name]),
    }
    results = []
    fold_subjects = []
    for fold, fold_data, people in subject_group_folds(
        frame, features, labels, args.seed, args.folds, "global"
    ):
        fold_subjects.append({"fold": fold, **people})
        (train_frame, x_train, y_train) = fold_data["train"]
        (_, x_val, y_val) = fold_data["val"]
        (_, x_test, y_test) = fold_data["test"]
        fold_candidates = []
        # Subsample training windows per subject to make this comparison tractable.
        # Validation and test participants remain complete and untouched.
        rng = np.random.default_rng(args.seed + fold)
        sampled_rows = []
        for _, indices in train_frame.groupby("subject").indices.items():
            indices = np.asarray(indices)
            if len(indices) > args.max_train_per_subject:
                indices = rng.choice(indices, args.max_train_per_subject, replace=False)
            sampled_rows.extend(indices.tolist())
        sampled_rows = np.asarray(sorted(sampled_rows), dtype=int)
        x_fit, y_fit = x_train[sampled_rows], y_train[sampled_rows]
        started = time.time()
        print(f"Fold {fold}/{args.folds}: train/validation/test subjects "
              f"{len(people['train'])}/{len(people['validation'])}/{len(people['test'])}", flush=True)
        for set_name, columns in feature_sets.items():
            for model_name, model in candidates(args.seed + fold).items():
                model_started = time.time()
                model.fit(x_fit[:, columns], y_fit)
                val = metrics(model, x_val[:, columns], y_val)
                fold_candidates.append({
                    "candidate": f"{set_name}/{model_name}",
                    "feature_set": set_name,
                    "model": model_name,
                    "validation": val,
                    "fit_seconds": round(time.time() - model_started, 2),
                    "training_rows": int(len(y_fit)),
                    "_model": model,
                    "_columns": columns,
                })
                print(f"  {set_name}/{model_name}: val_acc={val['accuracy']:.4f} "
                      f"val_macro_f1={val['macro_f1']:.4f}", flush=True)

        chosen = max(fold_candidates, key=lambda x: (x["validation"]["accuracy"],
                                                      x["validation"]["macro_f1"]))
        test_metrics = metrics(chosen["_model"], x_test[:, chosen["_columns"]], y_test)
        print(f"  SELECTED {chosen['candidate']}: test_acc={test_metrics['accuracy']:.4f} "
              f"test_macro_f1={test_metrics['macro_f1']:.4f}; "
              f"fold seconds={time.time()-started:.1f}", flush=True)
        results.append({
            "fold": fold,
            "subject_ids": people,
            "selected_candidate": chosen["candidate"],
            "selected_validation_metrics": chosen["validation"],
            "test_metrics": test_metrics,
            "candidates": [{k: v for k, v in c.items() if not k.startswith("_")}
                           for c in fold_candidates],
        })

    test_metric_names = ("accuracy", "balanced_accuracy", "macro_f1")
    summary_metrics = {
        metric: {
            "mean": float(np.mean([r["test_metrics"][metric] for r in results])),
            "std": float(np.std([r["test_metrics"][metric] for r in results], ddof=1)),
        }
        for metric in test_metric_names
    }
    payload = {
        "split_protocol": "subject_group_cv",
        "selection": "validation accuracy, tie-break macro-F1, within each outer fold",
        "fold_subjects": fold_subjects,
        "results": results,
        "test_metric_mean_std": summary_metrics,
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = Path.cwd() / output
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {output}")
    print(json.dumps(summary_metrics, indent=2))


if __name__ == "__main__":
    main()
