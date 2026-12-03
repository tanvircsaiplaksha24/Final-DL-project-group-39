param(
    [string]$DataDir = "C:\path\to\prepared_mocas_data",
    [int[]]$Seeds = @(42, 43, 44),
    [int]$Epochs = 8
)

$ErrorActionPreference = "Stop"
$Runner = Join-Path $PSScriptRoot "mocas_missing_recovery.py"
$Scenarios = @(
    "full", "eeg", "bvp", "gsr", "hr", "ibi", "behavior",
    "eeg_bvp", "eeg_gsr", "eeg_bvp_gsr", "eeg_gsr_behavior",
    "eeg_gsr_bvp_behavior"
)

foreach ($Seed in $Seeds) {
    foreach ($Architecture in @("paper_port", "available_only")) {
        $ResultsDir = Join-Path $PSScriptRoot "results"
        New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
        $Output = Join-Path $ResultsDir "recording_${Architecture}_seed${Seed}.json"
        Write-Host "Running seed $Seed / $Architecture -> $Output"
        $Arguments = @(
            "--data_dir", $DataDir,
            "--split_protocol", "within_subject_recording_holdout",
            "--architecture", $Architecture,
            "--scenarios"
        ) + $Scenarios + @(
            "--sequence_length", "8",
            "--sequence_stride", "8",
            "--epochs", [string]$Epochs,
            "--patience", "2",
            "--batch_size", "512",
            "--seed", [string]$Seed,
            "--output", $Output
        )
        & python -u $Runner @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "Run failed for seed $Seed / $Architecture with exit code $LASTEXITCODE"
        }
    }
}

Write-Host "Finished all matched recovery/direct runs."
