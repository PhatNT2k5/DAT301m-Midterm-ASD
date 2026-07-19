# DCASE 2025 Task 2 Optimized Midterm ASD Baseline

This folder keeps the original project structure, but the training code has been upgraded from a CPU smoke run to a more serious reproducible baseline.

The frozen-PANNs next-step implementation is intentionally separate in `asd_next_step/` and `run_panns_next_step.py`. See `../README_NEXT_STEP.md` for its Conda `torch` workflow. Nothing in that pipeline changes the commands documented below.

## What changed

The optimized version changes the parts that mattered most for the weak midterm metrics:

1. Training now uses the full normal training split by default. Use `--max-train` only for quick tests.
2. Target-domain normal clips are preserved during sampling and kept in the fit set instead of being accidentally pushed into validation.
3. Feature extraction is energy-preserving by default: no peak normalization, no per-clip `ref=np.max`, and edge padding instead of zero time padding.
4. Feature normalization is per frequency bin and per channel, not one global value per channel.
5. The default model is a regularized convolutional autoencoder with BatchNorm, GaussianNoise, L2/AdamW, a tighter bottleneck, EarlyStopping, and ReduceLROnPlateau.
6. Metrics now include overall AUC/pAUC plus source AUC, target AUC, and omega-style harmonic mean.
7. Ablations are available from CLI: Log-Mel only, MFCC only, fusion, mean score, and top-k time score.

## Environment

Use your existing Python environment with TensorFlow, librosa, scikit-learn, pandas, matplotlib, and python-docx.

Example on Windows PowerShell:

```powershell
& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" validate
```

## Validate dataset layout

```powershell
& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" validate
```

This writes:

```text
outputs/metrics/dataset_index.csv
outputs/metrics/dataset_summary.csv
outputs/metrics/dataset_validation.json
```

## Smoke feature check

```powershell
& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" smoke-feature --machine fan
```

Default feature shape is still:

```text
(320, 128, 2)
```

## Optimized development run

Recommended full run:

```powershell
& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --epochs 60 --batch-size 32 --overwrite-metrics
```

This uses all 1000 normal training clips per development machine by default.

## Quick debug run

Use this when you only want to check that the pipeline runs:

```powershell
& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" run-development --machine fan --max-train 160 --max-test 200 --epochs 4 --batch-size 16 --model-variant lite
```

## Feature ablations

```powershell
& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --feature-mode logmel --epochs 60 --batch-size 32 --overwrite-metrics

& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --feature-mode mfcc --epochs 60 --batch-size 32 --overwrite-metrics

& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --feature-mode fusion --epochs 60 --batch-size 32 --overwrite-metrics
```

## Scoring ablations

```powershell
& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --score-mode mean --epochs 60 --batch-size 32 --overwrite-metrics

& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --score-mode topk_time --top-k-ratio 0.1 --epochs 60 --batch-size 32 --overwrite-metrics
```

Do not choose different feature/score settings per machine for hidden evaluation. Use development ablations to select one global setting.

## Important CLI options

```text
--max-train None by default, uses full train split
--max-test None by default, uses full test split
--feature-mode fusion | logmel | mfcc
--score-mode mean | topk_time | mel_only | mfcc_only
--model-variant regularized | lite
--peak-normalize reproduces old amplitude normalization as an ablation
--mel-db-ref constant | max
--pad-mode edge | min | constant
--no-cache disables feature caching
--overwrite-metrics replaces development_metrics.csv
--experiment-name NAME also archives metrics, figures, models, predictions, and run configs under outputs/experiments/NAME/
```

Example experiment archive run:

```powershell
& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\train_evaluate.py" run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --epochs 60 --batch-size 32 --score-mode topk_time --top-k-ratio 0.1 --overwrite-metrics --experiment-name fusion_topk_regularized
```

## Outputs

Main files:

```text
outputs/models/*_autoencoder.keras
outputs/models/*_normalizer.npz
outputs/predictions/*_development_predictions.csv
outputs/metrics/*_metrics.csv
outputs/metrics/development_metrics.csv
outputs/metrics/*_score_summary_raw.csv
outputs/metrics/*_score_summary_normalized.csv
outputs/figures/*_loss_curve.png
outputs/figures/*_score_distribution_raw.png
outputs/figures/*_score_distribution_normalized.png
outputs/figures/*_score_distribution_domain_raw.png
outputs/figures/*_roc.png
outputs/run_configs/*_run_config.json
```

## Generate report and slides

```powershell
& "D:\Anaconda\envs\dat-slp\python.exe" "Final Project\Report 2\code\make_midterm_report.py"
node "Final Project\Report 2\code\make_midterm_slides.mjs"
```

Final files:

```text
Final Project/Report 2/Midterm_Report.docx
Final Project/Report 2/Midterm_Slides.pptx
```
