# DAT301m Midterm - DCASE 2025 Task 2 Anomalous Sound Detection

This repository contains a midterm implementation for **First-Shot Unsupervised Anomalous Sound Detection for Machine Condition Monitoring**, based on the DCASE 2025 Task 2 dataset.

The project trains one unsupervised model per machine type. Each model learns from normal training audio and assigns an anomaly score to development test audio by reconstruction error.

## Project Status

This is a **midterm baseline project**, not a final high-performance DCASE submission. The current method is a convolutional autoencoder using handcrafted audio features. It runs end-to-end, validates the dataset, trains on all development machines, saves metrics/figures/models/predictions, and provides a notebook for result exploration.

Current development results are weak and close to random for several machines, especially `valve`. This is expected for a simple reconstruction baseline on this task. Stronger systems usually use pretrained audio embeddings, Mahalanobis/KNN scoring, domain adaptation, and ensembles.

## PANNs Next-Step Pipeline

The repository now also contains a separate PyTorch pipeline that implements the next sprint shown in the Midterm slides:

```text
PANNs Cnn14_16k
 -> local/global normal-training embeddings
 -> source/target Memory Banks
 -> cosine kNN and pooled-covariance Mahalanobis scores
 -> leakage-safe OOF domain calibration
 -> empirical-rank ensemble
 -> official Development metrics and Evaluation submission files
```

The Midterm Autoencoder commands and artifacts remain unchanged. The new pipeline uses the Conda environment `torch`, writes only below `outputs/next_step/`, and is documented end to end in [README_NEXT_STEP.md](README_NEXT_STEP.md). The recommended long-run commands pass `--device cuda --amp`, while `check-env --require-cuda` prevents accidental CPU execution.

## Repository Structure

```text
.
|-- code/
|   |-- train_evaluate.py              # Main CLI: validate, smoke test, train/evaluate
|   |-- make_midterm_report.py         # Generate Word report
|   |-- make_midterm_slides.mjs        # Generate PowerPoint slides
|   `-- asd_baseline/
|       |-- config.py                  # Paths and machine lists
|       |-- dataset_index.py           # Dataset scanning and validation
|       |-- features.py                # Audio loading and feature extraction
|       |-- metrics.py                 # AUC, pAUC, omega-style metrics
|       `-- model.py                   # Autoencoder model
|-- outputs/
|   |-- metrics/                       # Latest metrics and score summaries
|   |-- figures/                       # Latest plots
|   |-- models/                        # Latest trained models and normalizers
|   |-- predictions/                   # Latest development predictions
|   |-- run_configs/                   # Latest run configuration JSON files
|   `-- experiments/                   # Archived experiment outputs
|-- Result_Explorer.ipynb              # Notebook for viewing results and plots
|-- Midterm_Report.docx                # Generated report
|-- Midterm_Slides.pptx                # Generated slides
`-- .gitignore
```

The local `Datasets/` folder and `outputs/features/` cache are intentionally ignored by Git because they are large.

## Dataset

Download the dataset from the official DCASE 2025 Task 2 page:

https://dcase.community/challenge2025/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring

This project expects the extracted data to be arranged like this:

```text
Datasets/
|-- Development dataset/
|   |-- bearing/
|   |-- fan/
|   |-- gearbox/
|   |-- slider/
|   |-- ToyCar/
|   |-- ToyTrain/
|   `-- valve/
|-- Additional training dataset/
|   |-- AutoTrash/
|   |-- BandSealer/
|   |-- CoffeeGrinder/
|   `-- ...
`-- Evaluation dataset/
    |-- AutoTrash/
    |-- BandSealer/
    |-- CoffeeGrinder/
    `-- ...
```

The downloaded Zenodo archives contain nested zip files. Extract the outer zip files first, then extract the inner machine zip files, and finally place each machine folder under the matching dataset split above.

After extraction, run validation:

```powershell
conda activate ky7env
python -u code\train_evaluate.py validate
```

Expected local dataset count after successful extraction:

```text
Development dataset: 9100 wav files
Additional training dataset: 8800 wav files
Evaluation dataset: 1600 wav files
```

## Environment

The project was tested on Windows with Conda.

Recommended environment:

```powershell
conda activate ky7env
uv pip install --upgrade --force-reinstall `
  "numpy==1.26.4" `
  "scipy==1.11.4" `
  "numba==0.59.1" `
  "llvmlite==0.42.0" `
  "pandas==2.2.3" `
  "scikit-learn==1.4.2" `
  "matplotlib==3.8.4" `
  "librosa==0.10.2.post1" `
  "soundfile==0.12.1" `
  "tensorflow==2.16.1" `
  "python-docx==1.1.2"
```

Optional notebook tools:

```powershell
uv pip install jupyter ipykernel
```

Intel Arc GPU note: the stable setup above uses TensorFlow CPU on Windows. A separate DirectML environment can detect Intel Arc GPUs, but it is experimental and may not improve this project reliably.

## Pipeline

1. **Index and validate data**
   - Scan all wav files.
   - Parse machine type, split, domain, and label.
   - Write dataset summaries to `outputs/metrics/`.

2. **Extract features**
   - Load each audio clip.
   - Convert to fixed length.
   - Extract Log-Mel and MFCC-style features.
   - Default feature tensor shape: `(320, 128, 2)`.
   - Cache extracted tensors under `outputs/features/`.

3. **Train**
   - Train one autoencoder per development machine.
   - Use only normal training clips.
   - Split normal training data into fit and validation sets.

4. **Score**
   - Reconstruct test features.
   - Compute reconstruction error.
   - Higher score means more anomalous.

5. **Evaluate**
   - Use development test labels.
   - Report AUC, pAUC at FPR <= 0.1, source AUC, target AUC, and omega-style harmonic mean.

## Quick Smoke Test

Use this to verify the pipeline without waiting for a full run:

```powershell
conda activate ky7env
python -u code\train_evaluate.py smoke-feature --machine fan
python -u code\train_evaluate.py run-development --machine fan --max-train 8 --max-test 20 --epochs 1 --batch-size 4 --model-variant lite --no-cache
```

## Full Development Run

Run all 7 development machines:

```powershell
conda activate ky7env
python -u code\train_evaluate.py run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --epochs 60 --batch-size 32 --overwrite-metrics --experiment-name fusion_mean_regularized
```

Top-k scoring experiment:

```powershell
conda activate ky7env
python -u code\train_evaluate.py run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --epochs 60 --batch-size 96 --score-mode topk_time --top-k-ratio 0.1 --overwrite-metrics --experiment-name fusion_topk_regularized
```

Patch-based Conv2D autoencoder experiment:

```powershell
conda activate tf-dml
python -u code\train_evaluate.py run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --pipeline patch_conv_ae --patch-frames 64 --patch-hop 32 --feature-mode logmel --score-mode topk_time --top-k-ratio 0.1 --epochs 60 --batch-size 128 --overwrite-metrics --experiment-name patch_logmel_topk
```

This keeps the original full-clip pipeline available, but trains the autoencoder on overlapping time patches. Each 10-second clip with 320 frames becomes 9 patches of shape `(64, 128, C)`, and `topk_time` scores a file by the highest-error patches instead of averaging the whole clip.

### Latent-distance scoring (Mahalanobis / KNN)

Reconstruction error barely separates normal from anomaly on this task because
the autoencoder reconstructs anomalies almost as well as normals. The
`--scoring` option keeps the same Conv2D autoencoder but uses it as a *feature
extractor*: it reads the bottleneck latent of each patch and scores the patch by
its distance to the distribution of normal training latents, then aggregates per
clip with top-k pooling.

```powershell
# Patch Conv2D AE + Mahalanobis latent distance (log-mel)
conda activate ky7env
python -u code\train_evaluate.py run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --pipeline patch_conv_ae --feature-mode logmel --scoring mahalanobis --top-k-ratio 0.1 --epochs 60 --batch-size 128 --overwrite-metrics --experiment-name patch_logmel_maha

# Patch Conv2D AE + Mahalanobis latent distance (fusion)
python -u code\train_evaluate.py run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --pipeline patch_conv_ae --feature-mode fusion --scoring mahalanobis --top-k-ratio 0.1 --epochs 60 --batch-size 128 --overwrite-metrics --experiment-name patch_fusion_maha

# Patch Conv2D AE + KNN latent distance (robust when target normals are scarce)
python -u code\train_evaluate.py run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --pipeline patch_conv_ae --feature-mode fusion --scoring knn --knn-k 5 --top-k-ratio 0.1 --epochs 60 --batch-size 128 --overwrite-metrics --experiment-name patch_fusion_knn
```

`--scoring recon` (default) leaves the reconstruction-error behaviour unchanged,
so all earlier commands still reproduce the same numbers.

Useful CLI options:

```text
--pipeline full_conv_ae | patch_conv_ae
--patch-frames N
--patch-hop N
--feature-mode fusion | logmel | mfcc
--score-mode mean | topk_time | mel_only | mfcc_only
--scoring recon | mahalanobis | knn
--latent-pool flatten | gap
--knn-k N
--cov-method ledoit_wolf | empirical
--model-variant regularized | lite
--max-train N
--max-test N
--no-cache
--overwrite-metrics
--experiment-name NAME
```

## Outputs

Latest run outputs:

```text
outputs/metrics/development_metrics.csv
outputs/metrics/*_metrics.csv
outputs/metrics/*_score_summary_raw.csv
outputs/metrics/*_score_summary_normalized.csv
outputs/figures/*_loss_curve.png
outputs/figures/*_roc.png
outputs/figures/*_score_distribution_raw.png
outputs/figures/*_score_distribution_normalized.png
outputs/figures/*_score_distribution_domain_raw.png
outputs/models/*_autoencoder.keras
outputs/models/*_normalizer.npz
outputs/predictions/*_development_predictions.csv
outputs/run_configs/*_run_config.json
```

Archived experiments:

```text
outputs/experiments/fusion_mean_regularized/
outputs/experiments/fusion_topk_regularized/
```

## Current Development Results

Mean metrics over 7 development machines:

| Experiment | Score mode | Mean AUC | Mean pAUC | Mean omega-style |
|---|---:|---:|---:|---:|
| `fusion_mean_regularized` | `mean` | 0.5060 | 0.5056 | 0.4990 |
| `fusion_topk_regularized` | `topk_time` | 0.4990 | 0.5131 | 0.4885 |

Best and worst observations:

- `ToyTrain` and `bearing` are the strongest machines in the current top-k experiment.
- `valve` performs very poorly, with AUC below 0.5, meaning the current reconstruction score is often reversed for that machine.
- These results confirm that the current autoencoder baseline is functional but not competitive.

## Result Explorer Notebook

Open the notebook:

```powershell
conda activate ky7env
jupyter notebook Result_Explorer.ipynb
```

The notebook loads:

- `development_metrics.csv`
- per-machine prediction CSV files
- score summary CSV files
- saved figures
- archived experiment results

It is intended for checking model comparison, score distributions, ROC plots, and output artifacts after training.

## Generate Report and Slides

```powershell
conda activate ky7env
python -u code\make_midterm_report.py
node code\make_midterm_slides.mjs
```

Generated files:

```text
Midterm_Report.docx
Midterm_Slides.pptx
```

## Git Notes

The following are ignored and should not be uploaded:

```text
datasets/
outputs/features/
__pycache__/
.ipynb_checkpoints/
```

The repository keeps code, reports, slides, notebooks, metrics, plots, predictions, run configs, and archived experiment summaries. Dataset files and large feature caches should be downloaded/regenerated locally.

## Limitations and Next Steps

Current limitations:

- Simple autoencoder reconstruction scoring is weak for this DCASE task.
- The Midterm Autoencoder CLI does not generate a blind Evaluation submission; the separate PANNs next-step CLI now provides this flow.
- Intel Arc GPU support on native Windows TensorFlow is experimental.

Possible improvements:

- Reproduce the official DCASE Mahalanobis baseline.
- Replace reconstruction features with pretrained audio embeddings.
- Add KNN or Mahalanobis scoring.
- Add domain-aware normalization/scoring.
- Add ensemble experiments across feature types and scoring modes.
