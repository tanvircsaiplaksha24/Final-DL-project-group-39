# MOCAS Missing-Modality Workload Classification

This folder contains the runnable research code for our MOCAS missing-sensor experiments, the model support modules, and selected JSON results. It is organized so the training scripts and their imports are together.

## Research task

Given timestamped, window-level features from MOCAS physiological and behavioral sensors, predict the workload class for the last window in a short sequence. We compare models when sensor groups are absent. The main missing-sensor case is **EEG plus the Empatica wristband** (BVP/PPG, GSR, HR, and IBI).

The repository does not include the source dataset. It can contain participant data and may be subject to access restrictions; keep it in a local folder and do not commit it. The scripts expect the prepared MOCAS files described below.

## How the pipeline works

1. **Prepared features:** each row represents an engineered time window and has numeric features, a workload target, participant ID, source recording name, start/end row, and sampling rate. The preprocessing that produced the prepared CSV is not recreated by these model scripts.
2. **Sequence building:** `dataset.py` sorts windows within each participant and recording. It only creates a sequence when the window starts are contiguous at the expected sampling interval. The label is the target at the sequence's final window.
3. **Split and scaling:** `mocas_missing_recovery.py` provides the split helpers used by the models. For purged within-recording protocols, windows around split boundaries are removed to reduce overlap from adjacent windows. For recording holdout, complete recordings are assigned to one partition. Inspect the output JSON for the exact protocol and sequence counts.
4. **Training and validation:** models train on the training partition. Validation metrics select the checkpoint / stopping point. The test partition is evaluated after selection and must not be used to tune hyperparameters.
5. **Results:** each run writes JSON with accuracy, balanced accuracy, macro-F1, confusion matrix (where implemented), split details, and run settings. The checked-in result snapshots are prior experiment outputs, not a guarantee that a fresh run will reproduce identical scores on different hardware or data preparation.

## Model descriptions

- **Temporal modality-dropout CNN** (`mocas_modality_dropout_tcn.py`): separate projection for each sensor group; modality-availability and missing-group embeddings; cross-attention over observed modality tokens; residual dilated temporal convolution blocks; pooled classifier. Training samples multiple sensor masks and uses a full-view teacher consistency term. It does not synthesize/reconstruct absent sensor values.
- **Paper-inspired recovery model** (`mocas_missing_recovery.py`, `models_paper_port.py`, `models_recovery.py`): predicts missing feature sequences from available features, then classifies using reconstructed and observed features. The `paper_port` option is an adaptation to precomputed MOCAS windows, not a bit-for-bit reproduction of the reference paper's full signal pipeline or implementation.
- **Direct available-only baseline:** same missing-sensor setting, but the classifier receives only observed features; no reconstruction. Use it as a matched control when comparing recovery.
- **Late fusion / temporal ablation** (`mocas_temporal_ablation.py`): separate per-modality LSTM encoders with attention-based fusion, plus configurable modality subsets. This is a comparison architecture, not the temporal CNN.
- **Reliability-aware and tabular comparisons** (`mocas_reliability_aware.py`, `mocas_tabular_search.py`): additional reliability/reconstruction and classical tabular baselines.
- **Modality subset Transformer** (`models_modality_transformer.py`): a direct classifier over retained modalities, used through the architecture options in `mocas_missing_recovery.py`.

## Files

### Training and comparison code

- `mocas_modality_dropout_tcn.py` — modality-dropout temporal CNN and sensor-mask evaluation.
- `mocas_missing_recovery.py` — common split utilities, missing-modality recovery, direct and late-fusion architecture routing.
- `mocas_temporal_ablation.py` — temporal LSTM late-fusion baselines and modality ablations.
- `mocas_reliability_aware.py` — reliability-aware recovery experiment.
- `mocas_tabular_search.py` — classical tabular baselines.
- `dataset.py` — readers for the original pickle format and prepared timestamped CSV sequences.
- `models_*.py` — reusable model definitions.
- `modules/` — Transformer attention and positional-embedding components used by the paper-inspired port.
- `run_repeated_recording_comparison.ps1` — PowerShell helper for repeated recovery/direct comparisons.
- `results/` — selected, previously generated JSON metrics, including the CNN confusion matrix.

## Data layout expected by the scripts

For `mocas_modality_dropout_tcn.py` and `mocas_missing_recovery.py`, `--data_dir` must point to a folder containing:

```text
mocas_all_features.csv
dataset_summary.json
scaler.json
```

The CSV must include `subject`, `source_file`, `window_start_row`, `window_end_row`, `sampling_rate`, `target`, and the numeric feature columns listed in `scaler.json`'s `feature_names`. `dataset_summary.json` supplies the workload class names, modality prefixes, and `step_seconds`.

`mocas_temporal_ablation.py` instead expects `train.csv`, `val.csv`, and `test.csv` in the data folder, along with the same two JSON metadata files.

## Setup

Use Python 3.10 or newer. From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU training, install a PyTorch build matching your CUDA version by following the official PyTorch installation selector; a generic `pip install torch` may install a CPU-only build depending on the machine.

## Run the primary temporal CNN experiment

Replace the example data path with the local folder containing the prepared files:

```powershell
python mocas_modality_dropout_tcn.py `
  --data_dir "C:\path\to\prepared_mocas_data" `
  --protocol within_subject_60_10_20_purged `
  --output results\modality_dropout_tcn_60_10_20.json
```

The script evaluates all configured masks, including `eeg_empatica` (EEG and the four Empatica groups both absent). The fixed protocol is a within-participant, within-recording temporal split with purging around boundaries; it does **not** measure generalization to new people or new recordings. For new-recording evaluation, run:

```powershell
python mocas_modality_dropout_tcn.py `
  --data_dir "C:\path\to\prepared_mocas_data" `
  --protocol within_subject_recording_holdout `
  --output results\modality_dropout_tcn_recording_holdout.json
```

To inspect available options:

```powershell
python mocas_modality_dropout_tcn.py --help
python mocas_missing_recovery.py --help
python mocas_temporal_ablation.py --help
```

## Matched recovery-vs-direct comparison

```powershell
python mocas_missing_recovery.py `
  --data_dir "C:\path\to\prepared_mocas_data" `
  --split_protocol within_subject_recording_holdout `
  --architecture paper_port `
  --scenarios full eeg eeg_bvp_gsr `
  --sequence_length 8 --sequence_stride 8 `
  --epochs 12 --patience 3 --batch_size 512 `
  --output results\recovery_recording_holdout.json

python mocas_missing_recovery.py `
  --data_dir "C:\path\to\prepared_mocas_data" `
  --split_protocol within_subject_recording_holdout `
  --architecture available_only `
  --scenarios full eeg eeg_bvp_gsr `
  --sequence_length 8 --sequence_stride 8 `
  --epochs 12 --patience 3 --batch_size 512 `
  --output results\direct_recording_holdout.json
```

Keep the split protocol, seed, scenarios, and test sequences matched. Report all tested sensor-removal cases and metrics, including cases where a proposed model loses to the direct baseline. Do not select hyperparameters using test results.

## Interpreting the saved results

The JSON files in the `results/` directory have been added to keep a record of the experiments that were previously conducted. Since these experiments follow different data-splitting approaches, their scores should not be directly compared as though they were evaluated on the same test set. Purging reduces the risk of overlapping windows across temporal boundaries, while holding out entire recordings provides a stricter evaluation of how well the model performs on a different recording of a participant it has already seen. However, neither approach by itself demonstrates the model's ability to generalize to completely unseen participants. Therefore, when presenting the results, it is important to follow the protocol and acknowledge the limitations specified in each individual result file.

## Reproducibility and attribution

Where available, the result files also include the random seeds and settings used for each run. However, exact results may vary depending on factors such as GPU libraries, nondeterministic operations, package versions, and how the input data is prepared. The code inspired by the research paper is an implementation adapted from its architecture description and the project components provided, rather than an exact reproduction of the original work. Additionally, some of the attention-related code contains a notice indicating that it was adapted from upstream Fairseq code. Before redistributing the repository, the relevant attribution and licensing requirements of the original code should be reviewed and followed. At present, the repository does not have a project-wide license unless one is explicitly added by the project owners.
