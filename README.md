<div align="center">

# Gravitational Lens Detection & Dark Matter Substructure Classification

**A two-stage astronomical machine learning pipeline combining wide-field observational lens detection, simulated dark matter substructure classification, physics-safe $D_4$ equivariance, and Conditional DCGAN augmentation.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Astropy](https://img.shields.io/badge/Astropy-FITS-1A4E8A)](https://www.astropy.org/)
[![Devices](https://img.shields.io/badge/Accelerator-CUDA%20%7C%20MPS%20%7C%20CPU-2EA043)](#installation)
[![Tests](https://img.shields.io/badge/pytest-19%20passed-brightgreen)](#testing)

[Overview](#overview) •
[Architecture](#pipeline-architecture) •
[Benchmark Results](#benchmark-results) •
[Installation](#installation) •
[Quickstart](#quickstart-mock-smoke-test) •
[Real-Data Workflow](#full-real-data-workflow) •
[References](#references)

</div>

---

## Overview

Strong gravitational lensing provides a direct probe of dark matter halos on galactic and sub-galactic scales. This repository implements a reproducible, zero-leakage PyTorch and scikit-learn framework comparing **deep CNNs** (**ResNet-18** and **DenseNet-121**), **classical ML baselines** (**RBF-Kernel SVM** and **Random Forest**), and **Conditional DCGAN augmentation** across two distinct astronomical tasks:

| Stage | Task | Dataset | Input Tensor | Classes | Best Test Result |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **Stage 1** | Observational Strong Lens Detection | DESI Legacy DR10 (`g, r, i`) — KiDS DR4 + `lenscat` + SDSS DR18 LRGs (`600` cutouts) | `(3, 101, 101)` FITS | `non_lens`, `lens` | **0.9422 ROC-AUC** · **87.78% Acc** (`DenseNet-121`) · **0.4222 TPR@1%FPR** (`ResNet-18`) |
| **Stage 2** | Simulated Dark Matter Substructure Classification | CERN ML4SCI DeepLense (`7,500` cutouts, `2,500/class`) | `(1, 128, 128)` `.npy` | `no_sub`, `subhalo`, `vortex` | **0.9923 ROC-AUC** · **95.38% Acc** · **0.9537 Macro F1** (`DenseNet-121 + cGAN`) |

> [!NOTE]
> **Scientific Scope:** Stage 1 operates on real ground-based telescope cutouts from DESI Legacy Surveys DR10, whereas Stage 2 operates on physics-simulated strong-lensing maps from CERN ML4SCI DeepLense. Because wide-field observational catalogs lack ground-truth dark matter substructure labels, the two stages are trained as separate supervised models; Stage 2 classifies simulated lensing signatures of theoretical dark matter regimes rather than claiming direct observational dark matter detection.

---

## Pipeline Architecture

```mermaid
flowchart TD
    subgraph S1["Stage 1 — Observational Strong Lens Detection (3 × 101 × 101 FITS)"]
        S1Raw["g, r, i FITS Cutouts + catalog.csv"] --> S1Prep["NaN -> 0 + Corner Sky Noise arcsinh Stretch + Min-Max [0, 1]"]
        S1Prep --> S1Split["Persisted Stratified 70 / 15 / 15 Split (420 / 90 / 90)"]
        S1Split --> S1Feat["HOG -> Train PCA(40) + Radial Profiles + Fourier m=1..4 + g-r / r-i Gradients"]
        S1Feat --> S1ML["RBF SVM & Random Forest (5-Fold Stratified CV)"]
        S1Split --> S1CNN["D4 Train Aug -> Fine-Stem ResNet-18 & DenseNet-121 -> Val Threshold + 8-View D4 TTA"]
    end

    subgraph S2["Stage 2 — Simulated Dark Matter Substructure (1 × 128 × 128 .npy)"]
        S2Raw["CERN DeepLense: no_sub / subhalo / vortex"] --> S2Split["Persisted Stratified 70 / 15 / 15 Split (5250 / 1125 / 1125)"]
        S2Split --> S2Feat["HOG -> Train PCA(40) + Radial Profiles + Azimuthal Fourier m=1..4"]
        S2Feat --> S2ML["RBF SVM & Random Forest (5-Fold Stratified CV)"]
        S2Split -->|"Train Split Only [-1, 1]"| S2GAN["128x128 EMA Conditional DCGAN (SpectralNorm D + Class-Embed G)"]
        S2GAN -->|"Export 1,500 Synthetic .npy"| S2Aug["Train-Only ConcatDataset [0, 1] + D4 Aug"]
        S2Split -->|"Real Baseline [0, 1]"| S2CNN["Fine-Stem ResNet-18 & DenseNet-121 + 8-View D4 TTA"]
        S2Aug --> S2CNN
    end

    S1ML & S1CNN & S2ML & S2CNN --> Eval["evaluate_all.py & export_failure_cases.py -> CSV, Markdown, ROC/PR/CM & Error Grids"]
```

---

## Key Design Principles

- **Strict Zero Data Leakage:** Stratified `70% Train / 15% Validation / 15% Test` splits are generated once (`seed = 42`), persisted in `data/splits/`, and shared identically across every classical model, CNN, and cGAN. `StandardScaler`, `PCA(40)`, 5-fold CV, Stage 1 threshold calibration (validation only), and the Stage 2 cGAN never see test data (enforced by `tests/test_no_leakage.py`).
- **Physics-Safe Dihedral $D_4$ Symmetry & 8-View TTA:** Training uses only exact $90^\circ / 180^\circ / 270^\circ$ rotations (`torch.rot90`) and horizontal/vertical flips—never shear, aspect-ratio distortion, or `RandomResizedCrop`—preserving Einstein ring geometry. Inference averages softmax predictions across all 8 $D_4$ group views (`use_tta: true`).
- **Fine-Scale Spatial Stem (`preserve_spatial_stem: true`):** Replaces the destructive early stride-2 `MaxPool` in ImageNet ResNet-18 and DenseNet-121 with `nn.Identity()`, preserving pretrained weights while keeping **4× larger internal feature-map area** (`16×` combined with `128×128` Stage 2 inputs) so compact 3–6 px dark matter `subhalo` perturbations are not erased by early aliasing.
- **EMA Conditional DCGAN (`128×128`):** 6-block class-conditioned `ConvTranspose2d` Generator with Exponential Moving Average (`decay = 0.995`) paired with a 6-block `SpectralNorm(Conv2d)` Discriminator trained strictly on the 70% Stage 2 split, evaluated per epoch with frozen ImageNet ResNet-18 Fréchet Distance (FID).
- **Hardware Auto-Detection & Provenance Tagging:** Automatically selects `CUDA → MPS (Apple Silicon) → CPU`, enables `pin_memory=True` strictly on CUDA, and tags every `--mock-data` run with `"data_mode": "mock"` so smoke tests never mix with real benchmarks.

---

## Benchmark Results

All numbers below are evaluated on the untouched held-out **15% real test splits** (`seed = 42`, `data_mode = "real"`).

### Stage 1 — Observational 3-Band Strong Lens Detection (`420 train / 90 val / 90 test`)

| Model | Family | ROC-AUC | PR-AUC | Macro F1 | Accuracy | TPR @ 1% FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest (`200` trees, HOG-PCA + Fourier/Color) | Classical ML | 0.8232 | 0.7864 | 0.7659 | 76.67% | 0.0222 |
| RBF SVM (HOG-PCA + Fourier/Color) | Classical ML | 0.8820 | 0.8366 | 0.8547 | 85.56% | 0.1111 |
| **ResNet-18** (Fine-Stem, CE + Dropout, $D_4$ TTA) | Deep CNN | 0.9279 | 0.9260 | 0.8776 | **87.78%** | **0.4222** |
| **DenseNet-121** (Fine-Stem, Focal + Cosine, $D_4$ TTA) | Deep CNN | **0.9422** | **0.9336** | **0.8778** | **87.78%** | 0.3333 |

### Stage 2 — CERN ML4SCI DeepLense Substructure (`5,250 train / 1,125 val / 1,125 test`, `128×128`)

| Model | Family | cGAN Aug | ROC-AUC (OvR) | PR-AUC | Macro F1 | Accuracy | $\Delta$ Macro F1 | $\Delta$ ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (`200` trees, HOG-PCA + Fourier) | Classical ML | No | 0.5318 | 0.3596 | 0.3657 | 36.62% | — | — |
| RBF SVM (HOG-PCA + Fourier) | Classical ML | No | 0.5743 | 0.4021 | 0.4062 | 40.71% | — | — |
| ResNet-18 (Fine-Stem, CE + Dropout, $D_4$ TTA) | Deep CNN | No | 0.9894 | 0.9817 | 0.9307 | 93.07% | — | — |
| ResNet-18 + cGAN (`+1,500` syn train) | Deep CNN | Yes | 0.9906 | 0.9834 | 0.9394 | 93.96% | **+0.0088** | **+0.0012** |
| DenseNet-121 (Fine-Stem, Focal + Cosine, $D_4$ TTA) | Deep CNN | No | 0.9914 | 0.9865 | 0.9457 | 94.58% | — | — |
| **DenseNet-121 + cGAN (`+1,500` syn train)** | **Deep CNN** | **Yes** | **0.9923** | **0.9878** | **0.9537** | **95.38%** | **+0.0081** | **+0.0009** |

> **Stage 2 cGAN Summary:** Trained for 40 epochs strictly on `5,250` real training cutouts (`0` val/test samples used), reaching a best ImageNet ResNet-18 FID of **315.91** at epoch 18. Adding `500` synthetic images per class (~22% mixing ratio) improved both CNN architectures consistently on the untouched 1,125-image real test set.

<details>
<summary><b>Engineering Ablation & Failure-Case Analysis (Click to expand)</b></summary>

#### Iterative Ablation: Initial Baseline vs. Upgraded Pipeline

| Benchmark Metric | Initial Prototype (`64×64`, Standard Stem) | Upgraded Pipeline (`128×128`, Fine Stem, Warmup + Cosine, $D_4$ TTA) | Gain |
| :--- | :---: | :---: | :---: |
| Stage 1 — RBF SVM ROC-AUC / Acc | `0.4578` / `53.3%` | **`0.8820`** / **`85.6%`** | `+0.4242` AUC / `+32.2%` Acc |
| Stage 1 — DenseNet-121 ROC-AUC / F1 | `0.8933` / `0.8331` | **`0.9422`** / **`0.8778`** | `+0.0489` AUC / `+0.0447` F1 |
| Stage 2 — ResNet-18 ROC-AUC / Acc | `0.5199` / `32.8%` | **`0.9894`** / **`93.1%`** | `+0.4695` AUC / `+60.3%` Acc |
| Stage 2 — DenseNet-121 ROC-AUC / Acc | `0.7059` / `51.9%` | **`0.9914`** / **`94.6%`** | `+0.2855` AUC / `+42.6%` Acc |
| Stage 2 — `subhalo` Class Recall | `28.33%` | **`93.33%`** | **`+65.0%` recall** |
| Stage 2 — cGAN FID (ImageNet ResNet-18) | `1164.87` | **`315.91`** | **`3.7×` lower FID** |
| Stage 2 — Best Model (`DenseNet-121 + cGAN`) | `0.7248` AUC / `55.6%` Acc | **`0.9923` AUC / `95.38%` Acc** | `+0.2675` AUC / `+39.8%` Acc |

#### Per-Class Test Performance & Dominant Failure Modes
- **Stage 1 (`DenseNet-121`, `11/90` errors):** Balanced per-class F1 (`non_lens`: `0.8791`, `lens`: `0.8764`). False positives stem mainly from nearby blue companion galaxies or spiral arms mimicking tangential arcs; false negatives occur on faint or small-Einstein-radius arcs blended with bright central deflectors. In high-purity screening (`TPR@1%FPR`), CNNs (`0.3333–0.4222`) outperform RBF SVM (`0.1111`) by **3–4×**.
- **Stage 2 (`DenseNet-121 + cGAN`, `52/1,125` errors):** Uniformly strong per-class F1 across all 375-sample test classes (`no_sub`: `0.9585`, `subhalo`: `0.9434`, `vortex`: `0.9592`). The remaining 4.6% errors are predominantly low-mass or off-ring `subhalo` and faint `vortex` realizations falling near the background noise floor (`predicted: no_sub`).

</details>

---

## Repository Structure

```text
├── configs/
│   └── config.yaml                  # Paths, seeds, split ratios, classical ML, CNN & cGAN hyperparameters
├── scripts/
│   ├── download_stage1_real.py      # Downloads 600 real DESI DR10 g/r/i FITS cutouts (KiDS DR4 + lenscat + SDSS LRGs)
│   ├── generate_mock_data.py        # Synthesizes mock FITS & .npy datasets for fast offline smoke tests
│   ├── generate_gan_samples.py      # Exports class-conditioned synthetic .npy cutouts from trained cGAN
│   ├── export_failure_cases.py      # Computes per-class metrics and visual grids of top misclassifications
│   └── build_poster_assets.py       # Generates high-DPI presentation/poster figures
├── src/
│   ├── datasets/                    # bologna_fits.py, deeplense_npy.py, splits.py, transforms.py (D4)
│   ├── features/                    # tabular_extractor.py (HOG-PCA + radial profiles + Fourier harmonics + color)
│   ├── models/                      # classical_ml.py, cnn_models.py, losses.py, cgan.py
│   ├── engine/                      # trainer.py (warmup/cosine + D4 TTA + threshold cal), gan_trainer.py (EMA + FID)
│   └── utils/                       # config.py, device.py, seed.py, metrics.py, plotting.py
├── tests/                           # test_datasets.py, test_models.py, test_no_leakage.py
├── train_classical.py               # CLI: Stage 1 & 2 RBF SVM + Random Forest
├── train_stage1_cnn.py              # CLI: Stage 1 Bologna/DESI CNN (ResNet-18 / DenseNet-121)
├── train_stage2_gan.py              # CLI: Stage 2 DeepLense EMA Conditional DCGAN
├── train_stage2_cnn.py              # CLI: Stage 2 DeepLense CNN (Real vs. Real + cGAN)
├── evaluate_all.py                  # CLI: Master CSV/Markdown tables & overlaid ROC/PR/CM/FID plots
├── pytest.ini
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/ScnaNner/Gravitational-Lens-Detection-and-Simulated-Dark-Matter-Substructure-Classification.git
cd Gravitational-Lens-Detection-and-Simulated-Dark-Matter-Substructure-Classification

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** On macOS/Linux, all commands below can also be run explicitly with `.venv/bin/python` and `.venv/bin/pytest` without activating the virtual environment.

---

## Quickstart (Mock Smoke Test)

Verify the complete two-stage pipeline end-to-end in under two minutes without downloading external astronomical archives:

```bash
# 1. Generate synthetic 3-band FITS (Stage 1) and .npy (Stage 2) datasets
python scripts/generate_mock_data.py

# 2. Run unit and zero-leakage tests
pytest -v

# 3. Train Stage 1 & Stage 2 classical ML baselines (RBF SVM & Random Forest)
python train_classical.py --stage 1 --mock-data
python train_classical.py --stage 2 --mock-data

# 4. Train Stage 1 & Stage 2 CNNs (ResNet-18 & DenseNet-121)
python train_stage1_cnn.py --model resnet18 --epochs 2 --mock-data
python train_stage1_cnn.py --model densenet121 --epochs 2 --mock-data
python train_stage2_cnn.py --model resnet18 --epochs 2 --mock-data
python train_stage2_cnn.py --model densenet121 --epochs 2 --mock-data

# 5. Train Stage 2 cGAN, export synthetic cutouts, and retrain augmented CNNs
python train_stage2_gan.py --epochs 2 --mock-data
python scripts/generate_gan_samples.py --samples-per-class 20 --mock-data
python train_stage2_cnn.py --model resnet18 --epochs 2 --mock-data --gan-aug-dir outputs/cgan/synthetic_train/
python train_stage2_cnn.py --model densenet121 --epochs 2 --mock-data --gan-aug-dir outputs/cgan/synthetic_train/

# 6. Aggregate all metrics and render master comparison plots
python evaluate_all.py --mock-data
```

---

## Full Real-Data Workflow

### 1. Prepare Datasets

<details open>
<summary><b>Stage 1 — Observational 3-Band FITS Cutouts (<code>data/bologna_kids/</code>)</b></summary>

Download the balanced 600-cutout real DESI Legacy Surveys DR10 (`g, r, i`, `101×101`, `0.20"/pixel`) dataset automatically via the included downloader script (pairs confirmed KiDS DR4 + `lenscat` lenses with brightness/color-matched SDSS DR18 LRGs):

```bash
python scripts/download_stage1_real.py
```

Or place any Bologna Lens Finding Challenge / KiDS FITS dataset in the matching layout:

```text
data/bologna_kids/
├── catalog.csv          # Required columns: ID,is_lens  (0 = non_lens, 1 = lens)
├── g_band/<ID>.fits     # Also supports <ID>.fits.gz or <ID>_g.fits
├── r_band/<ID>.fits
└── i_band/<ID>.fits
```

</details>

<details open>
<summary><b>Stage 2 — CERN ML4SCI DeepLense Cutouts (<code>data/deeplense/</code>)</b></summary>

Download the official 3-class [ML4SCI DeepLense](https://github.com/ML4SCI/DeepLense) dataset (`no_sub`, `subhalo`, `vortex`). Both flat and `train/` + `val/` folder structures are discovered automatically, and `150×150` cutouts are bilinearly resized to `128×128` (configured in `configs/config.yaml`):

```text
data/deeplense/
├── train/               # Optional nesting; flat data/deeplense/{no_sub,subhalo,vortex}/ also supported
│   ├── no_sub/*.npy
│   ├── subhalo/*.npy
│   └── vortex/*.npy
└── val/
    ├── no_sub/*.npy
    ├── subhalo/*.npy
    └── vortex/*.npy
```

</details>

### 2. Run Full Training & Evaluation

```bash
# Stage 1 — Classical ML & Pretrained Fine-Stem CNNs
python train_classical.py --stage 1
python train_stage1_cnn.py --model resnet18 --epochs 30 --pretrained
python train_stage1_cnn.py --model densenet121 --epochs 30 --pretrained

# Stage 2 — Classical ML & Real-Only CNN Baselines
python train_classical.py --stage 2
python train_stage2_cnn.py --model resnet18 --epochs 30 --pretrained
python train_stage2_cnn.py --model densenet121 --epochs 30 --pretrained

# Stage 2 — 128x128 EMA Conditional DCGAN & Augmented CNN Retraining
python train_stage2_gan.py --epochs 40 --pretrained-fid
python scripts/generate_gan_samples.py --samples-per-class 500
python train_stage2_cnn.py --model resnet18 --epochs 30 --pretrained --gan-aug-dir outputs/cgan/synthetic_train/
python train_stage2_cnn.py --model densenet121 --epochs 30 --pretrained --gan-aug-dir outputs/cgan/synthetic_train/

# Master Comparison Tables, Publication Plots & Error Analysis
python evaluate_all.py --data-mode real
python scripts/export_failure_cases.py --data-mode real
```

### 3. Generated Outputs

| Artifact | Description |
| :--- | :--- |
| `outputs/summary_comparison.csv` & `.md` | Master multi-stage comparison tables (ROC-AUC, PR-AUC, Macro F1, Accuracy, TPR@1%FPR, $\Delta$F1, $\Delta$AUC) |
| `outputs/plots/stage{1,2}_roc_comparison.png` | Overlaid multi-model ROC curves (binary Stage 1 & macro OvR Stage 2) |
| `outputs/plots/stage{1,2}_pr_comparison.png` | Overlaid multi-model Precision-Recall curves |
| `outputs/plots/stage{1,2}_confusion_matrices.png` | Side-by-side confusion matrix grids across all models |
| `outputs/plots/stage2_cgan_f1_comparison.png` | Stage 2 baseline vs. cGAN-augmented Macro F1 comparison |
| `outputs/plots/stage2_cgan_fid_curve.png` | Conditional DCGAN ImageNet FID progression across epochs |
| `outputs/cgan/samples_epoch_{n}.png` | Class-conditioned (`no_sub`, `subhalo`, `vortex`) synthetic sample grids per epoch |
| `outputs/error_analysis_real.json` & `outputs/plots/stage{1,2}_failure_cases_real.png` | Per-class precision/recall/F1 breakdown and highest-confidence misclassification galleries |

---

## Testing

The test suite verifies FITS/NumPy preprocessing bounds, `NaN`/`Inf` sanitization, $D_4$ pixel-multiset invariance, CNN/cGAN forward-backward shapes, FID computation, and strict zero-leakage guarantees across splits, PCA/scalers, and cGAN augmentation:

```bash
pytest -v
```

---

## References

### Datasets & Astronomical Surveys
- **DESI Legacy Imaging Surveys DR10:** Dey, A., et al. (2019). *Overview of the DESI Legacy Imaging Surveys.* The Astronomical Journal, 157(5), 168. ([legacysurvey.org](https://www.legacysurvey.org/))
- **KiDS DR4 Strong Lens Catalog & `lenscat`:** Grespan et al. (2025/2026), [margres/kids-dr4-ugri-cutouts](https://github.com/margres/kids-dr4-ugri-cutouts); Strong Gravitational Lens Catalog [lenscat/lenscat](https://github.com/lenscat/lenscat); matched non-lens LRGs from SDSS DR18.
- **Bologna Strong Gravitational Lens Finding Challenge:** Metcalf, R. B., et al. (2019). *The Strong Gravitational Lens Finding Challenge.* Astronomy & Astrophysics, 625, A119.
- **CERN ML4SCI DeepLense:** Alexander, S., Gleyzer, S., McDonough, E., Toomey, M. W., & Usai, E. (2020). *Deep Learning the Morphology of Dark Matter Substructure.* The Astrophysical Journal, 893(1), 15. ([ML4SCI/DeepLense](https://github.com/ML4SCI/DeepLense))

### Architectures & Methods
- **ResNet-18:** He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- **DenseNet-121:** Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). *Densely Connected Convolutional Networks.* CVPR.
- **Focal Loss:** Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal Loss for Dense Object Detection.* ICCV.
- **Spectral Normalization:** Miyato, T., Kataoka, T., Koyama, M., & Yoshida, Y. (2018). *Spectral Normalization for Generative Adversarial Networks.* ICLR.
