# Automated Gravitational Lens Detection & Dark Matter Classification

A modular, reproducible PyTorch and scikit-learn repository implementing a two-stage astronomical machine learning pipeline for strong gravitational lensing analysis:

1. **Stage 1 — Gravitational Lens Detection (Bologna Lens Finding Challenge / KiDS):** Binary classification (`non_lens` vs. `lens`) on 3-band ($g, r, i$) `101×101` FITS cutouts preprocessed with sky-noise $\operatorname{arcsinh}$ flux stretching.
2. **Stage 2 — Dark Matter Substructure Classification & cGAN Augmentation (CERN ML4SCI DeepLense):** 3-class classification (`no_sub`, `subhalo`, `vortex`) on single-band `64×64` `.npy` cutouts, paired with a Conditional DCGAN (SpectralNorm Discriminator + class-conditioned Generator) that synthesizes class-conditioned training cutouts.
3. **Model Comparisons:** Evaluates two deep CNN architectures (**ResNet-18** with `CrossEntropyLoss` + `Dropout(0.3)` vs. **DenseNet-121** with `FocalLoss(gamma=2.0)` + `CosineAnnealingLR`, both with and without Stage 2 cGAN augmentation) against two classical ML baselines (**RBF-Kernel SVM** and **Random Forest (200 trees)** on HOG + radial + color features with PCA-50) using identical persisted stratified splits.

---

## Key Scientific & Engineering Guarantees

- **Strict Zero Data Leakage:** Stratified `70% Train / 15% Validation / 15% Test` splits are created once (`seed=42`) and persisted to `data/splits/`. `StandardScaler`, `PCA(50)`, 5-fold CV hyperparameter search, and the Stage 2 `cGAN` are fit **exclusively** on the 70% training split. Synthetic cGAN samples are concatenated **only** into the training `Dataset`.
- **Physics-Safe Dihedral $D_4$ Augmentations Only:** Only exact $90^\circ / 180^\circ / 270^\circ$ rotations (`torch.rot90`) and horizontal/vertical flips are applied during training. Aspect-ratio distortion, shear, and `RandomResizedCrop` are prohibited so Einstein ring geometry is preserved.
- **Hardware Auto-Detection:** Automatically selects `CUDA -> MPS (Apple Silicon) -> CPU`, enabling `pin_memory=True` strictly on CUDA.
- **Mock Provenance Tagging:** Any run executed with `--mock-data` writes `"data_mode": "mock"` into its JSON logs and uses separate mock split files so smoke tests are never confused with real astronomical benchmarks.

---

## Repository Structure

```text
├── configs/
│   └── config.yaml                  # Paths, seeds, split ratios, classical/CNN/cGAN hyperparameters
├── data/
│   ├── bologna_kids/                # Real Stage 1 data: catalog.csv, g_band/, r_band/, i_band/
│   ├── deeplense/                   # Real Stage 2 data: {no_sub,subhalo,vortex}/*.npy (or train|val/...)
│   ├── mock/                        # Auto-generated synthetic FITS & .npy for CI/smoke tests
│   └── splits/                      # Persisted stratified 70/15/15 split JSON manifests
├── scripts/
│   ├── generate_mock_data.py        # Creates schema-accurate mock Bologna FITS & DeepLense .npy data
│   └── generate_gan_samples.py      # Exports class-conditioned synthetic .npy images from trained cGAN
├── src/
│   ├── datasets/                    # bologna_fits.py, deeplense_npy.py, splits.py, transforms.py
│   ├── features/                    # tabular_extractor.py (HOG + radial + color + train-only PCA-50)
│   ├── models/                      # classical_ml.py, cnn_models.py, losses.py, cgan.py
│   ├── engine/                      # trainer.py (CNN), gan_trainer.py (cGAN + FID)
│   └── utils/                       # config.py, device.py, seed.py, metrics.py, plotting.py
├── tests/                           # test_datasets.py, test_models.py, test_no_leakage.py
├── train_classical.py               # Stage 1 & 2 RBF SVM + Random Forest CLI
├── train_stage1_cnn.py              # Stage 1 Bologna CNN CLI (ResNet-18 / DenseNet-121)
├── train_stage2_gan.py              # Stage 2 DeepLense Conditional DCGAN CLI
├── train_stage2_cnn.py              # Stage 2 DeepLense CNN CLI (Real vs. Real + cGAN)
├── evaluate_all.py                  # Master CSV/Markdown tables & overlaid ROC/PR/CM/Delta-F1 plots
└── requirements.txt
```

---

## Environment Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

---

## Real Dataset Download & Placement

### 1. Stage 1 — Bologna Strong Gravitational Lens Finding Challenge (KiDS / Ground-Based)
- **Official Source:** [Bologna Strong Gravitational Lens Finding Challenge (Metcalf et al., 2019)](http://metcalf1.difa.unibo.it/blf-portal/gg_challenge.html) and KiDS strong lensing releases via [KiDS Data Release Portal](https://kids.strw.leidenuniv.nl/).
- **Placement (`data/bologna_kids/`):**
  ```text
  data/bologna_kids/
  ├── catalog.csv          # Required columns: ID,is_lens  (0 = non-lens, 1 = lens)
  ├── g_band/
  │   └── <ID>.fits        # 101x101 float32 FITS cutout (also supports <ID>.fits.gz or <ID>_g.fits)
  ├── r_band/
  │   └── <ID>.fits
  └── i_band/
      └── <ID>.fits
  ```

### 2. Stage 2 — CERN ML4SCI DeepLense (Dark Matter Substructure)
- **Official Source:** [ML4SCI DeepLense Dataset Repository / Model I–III Benchmarks](https://ml4sci.org/gsoc/projects/2021/project_DEEPLENSE.html) (and Zenodo/GitHub mirrors linked from [ML4SCI/DeepLense](https://github.com/ML4SCI/DeepLense)).
- **Placement (`data/deeplense/`):** Either flat class folders or `train/` + `val/` subdirectories are discovered automatically, and `150×150` cutouts are automatically bilinearly resized to `64×64`:
  ```text
  data/deeplense/
  ├── train/               # Optional train/val nesting; flat data/deeplense/{no_sub,subhalo,vortex}/ also works
  │   ├── no_sub/*.npy
  │   ├── subhalo/*.npy
  │   └── vortex/*.npy
  └── val/
      ├── no_sub/*.npy
      ├── subhalo/*.npy
      └── vortex/*.npy
  ```

---

## Quickstart: End-to-End Smoke Test (`--mock-data`)

Verify the entire repository without downloading external astronomical archives:

```bash
# 1. Generate synthetic FITS (Stage 1) and .npy (Stage 2) datasets
.venv/bin/python scripts/generate_mock_data.py

# 2. Run unit & zero-leakage tests
.venv/bin/pytest -v

# 3. Train Stage 1 & Stage 2 classical ML baselines (RBF SVM & Random Forest)
.venv/bin/python train_classical.py --stage 1 --mock-data
.venv/bin/python train_classical.py --stage 2 --mock-data

# 4. Train Stage 1 & Stage 2 CNNs (ResNet-18 & DenseNet-121)
.venv/bin/python train_stage1_cnn.py --model resnet18 --epochs 2 --mock-data
.venv/bin/python train_stage1_cnn.py --model densenet121 --epochs 2 --mock-data
.venv/bin/python train_stage2_cnn.py --model resnet18 --epochs 2 --mock-data
.venv/bin/python train_stage2_cnn.py --model densenet121 --epochs 2 --mock-data

# 5. Train Stage 2 Conditional DCGAN, export synthetic cutouts, and retrain augmented CNNs
.venv/bin/python train_stage2_gan.py --epochs 2 --mock-data
.venv/bin/python scripts/generate_gan_samples.py --samples-per-class 20 --mock-data
.venv/bin/python train_stage2_cnn.py --model resnet18 --epochs 2 --mock-data --gan-aug-dir outputs/cgan/synthetic_train/
.venv/bin/python train_stage2_cnn.py --model densenet121 --epochs 2 --mock-data --gan-aug-dir outputs/cgan/synthetic_train/

# 6. Aggregate metrics into CSV/Markdown and render master comparison plots
.venv/bin/python evaluate_all.py --mock-data
```

---

## Full Real-Data Training Workflow

Once real datasets are placed in `data/bologna_kids/` and `data/deeplense/`, omit `--mock-data` (and optionally pass `--pretrained` for ImageNet initialization):

```bash
# Stage 1 (Bologna / KiDS)
.venv/bin/python train_classical.py --stage 1
.venv/bin/python train_stage1_cnn.py --model resnet18 --epochs 30 --pretrained
.venv/bin/python train_stage1_cnn.py --model densenet121 --epochs 30 --pretrained

# Stage 2 (DeepLense — Real Baselines)
.venv/bin/python train_classical.py --stage 2
.venv/bin/python train_stage2_cnn.py --model resnet18 --epochs 30 --pretrained
.venv/bin/python train_stage2_cnn.py --model densenet121 --epochs 30 --pretrained

# Stage 2 (DeepLense — Conditional DCGAN & Augmented Retraining)
.venv/bin/python train_stage2_gan.py --epochs 50 --pretrained-fid
.venv/bin/python scripts/generate_gan_samples.py --samples-per-class 500
.venv/bin/python train_stage2_cnn.py --model resnet18 --epochs 30 --pretrained --gan-aug-dir outputs/cgan/synthetic_train/
.venv/bin/python train_stage2_cnn.py --model densenet121 --epochs 30 --pretrained --gan-aug-dir outputs/cgan/synthetic_train/

# Master Evaluation Report & Publication Figures
.venv/bin/python evaluate_all.py --data-mode real
```

Outputs are saved to:
- `outputs/summary_comparison.csv`
- `outputs/summary_comparison.md`
- `outputs/plots/` (overlaid ROC/PR curves, multi-model confusion matrix grids, Stage 2 cGAN F1 bar chart, and cGAN FID curve)
