# Final Project Results & Interpretation Report
**Two-Stage Gravitational Lens Detection and Simulated Dark Matter Substructure Classification Using Deep CNNs, Conventional ML Baselines, and Optional Conditional DCGAN Augmentation**

- **Author:** Yunus Emre Gamsız (`22290035`)
- **Repository:** https://github.com/ScnaNner/Gravitational-Lens-Detection-and-Simulated-Dark-Matter-Substructure-Classification
- **Reproducibility:** Global `seed = 42`, YAML-driven configuration ([configs/config.yaml](file:///Users/yunusemregamsiz/Desktop/ANN/configs/config.yaml)), persisted `70/15/15` stratified split manifests (`data/splits/`), and `15/15` passing unit & zero-leakage tests (`pytest`).

---

## 1. Problem Definition, Task Connection & Simulation Boundaries

This project addresses two distinct supervised astronomical image classification tasks connected conceptually as a **two-stage hierarchical discovery-to-characterization workflow**:

1. **Stage 1 — Strong Gravitational Lens Detection (Observational Survey Screening):** Binary classification (`non_lens` vs. `lens`) on real ground-based 3-band ($g, r, i$) `101×101` FITS cutouts (`0.20"/pixel`) from **DESI Legacy Imaging Surveys DR10 (DECam)**. Confirmed equatorial strong lenses from the **KiDS DR4 Strong Lens Catalog** (Grespan et al., 2025/2026) and **lenscat** (`100` unique systems) are paired with brightness- and color-matched **SDSS DR18 Luminous Red Galaxies (LRGs)** (`100` unique non-lens systems, $17.5 \le r \le 20.5$, $0.7 \le g-r \le 2.0$) from the exact same equatorial sky strip ($\text{RA} \in [129^\circ, 239^\circ], \text{DEC} \in [-3.4^\circ, +3.0^\circ]$). Matching LRGs eliminates trivial sky-background or color shortcuts and forces models to learn true tangential lensing arc morphology.
2. **Stage 2 — Dark Matter Substructure Classification (Controlled Simulated Characterization):** 3-class classification (`no_sub`, `subhalo`, `vortex`) on **2,400 genuine simulated strong-lensing cutouts** (`800/class`) sampled deterministically from the **CERN ML4SCI DeepLense** 37,500-image benchmark (`150×150` single-band `.npy` cutouts resized bilinearly to `64×64`). Because wide-field observational lens catalogs do not have ground-truth dark matter substructure labels, Stage 1 and Stage 2 are trained as separate supervised models. **Crucial Scientific Boundary:** All Stage 2 dark matter classes originate from physics simulations; therefore, Stage 2 classifies simulated lensing signatures of theoretical dark matter halo models under controlled conditions and **does not directly identify dark matter species in real telescope observations**.

---

## 2. Zero-Leakage Protocol, Preprocessing & Architectures

- **Zero-Leakage Splits (`data/splits/`):** Deterministic stratified `70% Train / 15% Validation / 15% Test` splits (`Stage 1`: `140 / 30 / 30`; `Stage 2`: `1,680 / 360 / 360`) persisted once and reused identically by every classical ML model, CNN, and cGAN. During dataset preparation, our automated disjoint-split guard (`_validate_disjoint_splits`) actively prevented duplicate-ID leakage before locking the manifests.
- **Astronomical Preprocessing & Physics-Safe Augmentation:**
  - *Stage 1:* `NaN`/`Inf` $\rightarrow 0$, outer $15\times 15$ corner sky-noise $\sigma_{\text{sky}}$ estimation, non-linear flux stretch $I_{\text{scaled}} = \operatorname{arcsinh}(I / (3\sigma_{\text{sky}} + 10^{-8}))$, and per-channel Min-Max normalization to `[0, 1]`.
  - *Stage 2:* Per-image normalization to `[0, 1]` for CNNs/ML and `[-1, 1]` for cGAN.
  - *Training-Only Transforms:* Dihedral $D_4$ group only (exact $90^\circ / 180^\circ / 270^\circ$ rotations via `torch.rot90` and flips); random shear and aspect-ratio crops are prohibited to preserve Einstein-ring geometry.
  - *Zero-Leakage Fitting:* `StandardScaler`, `PCA(n_components=50)`, 5-fold CV, and the Stage 2 cGAN are fit **exclusively on the 70% training split**; cGAN-generated `.npy` samples (`300/class = 900` total) are concatenated **only** into the training `Dataset` while validation and test sets remain 100% untouched.
- **Compared Architectures & Training Settings:**
  - **Classical ML Baselines:** `RBF-Kernel SVC(probability=True)` and `RandomForestClassifier(n_estimators=200)` with 5-fold Stratified CV on per-channel HOG descriptors + annular radial intensity profiles + Stage 1 $g-r$/$r-i$ color stats compressed via train-only `PCA(50)`.
  - **ANN 1 — ResNet-18 (Pretrained):** Modified `conv1` (`in_channels=3` or `1`, averaged RGB filter weights for 1-channel), ReLU residual blocks, `Dropout(0.3)` + linear logit head (`softmax` probabilities at inference), `CrossEntropyLoss`, `AdamW(lr=1e-3, wd=1e-4)`, early stopping on validation ROC-AUC.
  - **ANN 2 — DenseNet-121 (Pretrained):** Modified `features.conv0`, ReLU dense feature-concatenation blocks, linear logit head (`softmax` probabilities at inference), `FocalLoss(gamma=2.0)` to emphasize hard boundary morphologies, `AdamW(lr=3e-4, wd=1e-4)` + `CosineAnnealingLR`, early stopping on validation ROC-AUC.
  - **Optional Extension — Stage 2 Conditional DCGAN:** Class-conditioned `ConvTranspose2d` + `BatchNorm2d` + `ReLU` Generator (`Tanh` output in `[-1, 1]`) and `SpectralNorm(Conv2d)` + `LeakyReLU(0.2)` Discriminator (`BCEWithLogitsLoss`, one-sided label smoothing `0.9`), tracked via ImageNet ResNet-18 Fréchet Distance (FID).

---

## 3. Experimental Results (`data_mode = "real"`)

### Stage 1 — Observational 3-Band Strong Lens Detection (`140 train / 30 val / 30 test`)

| Model | Family | ROC-AUC | PR-AUC | Macro F1 | Accuracy | TPR@1%FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| RBF SVM (HOG + Radial + Color + PCA-50) | Classical ML | 0.4578 | 0.5186 | 0.4444 | 0.5333 | 0.0000 |
| Random Forest (200 trees, PCA-50) | Classical ML | 0.5022 | 0.5373 | 0.4223 | 0.5000 | 0.0000 |
| **ResNet-18** (Pretrained, CE + Dropout 0.3) | Deep CNN | **0.8933** | 0.8977 | 0.8316 | **0.8333** | **0.5333** |
| **DenseNet-121** (Pretrained, Focal + Cosine) | Deep CNN | **0.8933** | **0.9096** | **0.8331** | **0.8333** | **0.5333** |

### Stage 2 — Simulated Dark Matter Substructure Classification (`1,680 train / 360 val / 360 test`)

| Model | Family | cGAN Aug | ROC-AUC (OvR) | PR-AUC | Macro F1 | Accuracy | ΔMacro F1 | ΔROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RBF SVM (HOG + Radial + PCA-50) | Classical ML | No | 0.5116 | 0.3564 | 0.3330 | 0.3333 | — | — |
| Random Forest (200 trees, PCA-50) | Classical ML | No | 0.4962 | 0.3405 | 0.3385 | 0.3389 | — | — |
| ResNet-18 (Pretrained, CE + Dropout 0.3) | Deep CNN | No | 0.5199 | 0.3703 | 0.1872 | 0.3278 | — | — |
| DenseNet-121 (Pretrained, Focal + Cosine) | Deep CNN | No | 0.7059 | 0.5401 | 0.4969 | 0.5194 | — | — |
| ResNet-18 + cGAN (+900 syn train) | Deep CNN | Yes | 0.5089 | 0.3534 | 0.1667 | 0.3333 | -0.0205 | -0.0111 |
| **DenseNet-121 + cGAN (+900 syn train)** | Deep CNN | **Yes** | **0.7248** | **0.5588** | **0.5350** | **0.5556** | **+0.0382** | **+0.0189** |

- **Stage 2 cGAN Summary:** Trained strictly on the 1,680 training cutouts (`0` validation/test leakage) for 25 epochs; best ImageNet-ResNet18 Fréchet Distance **`FID = 1164.87`** (epoch 2), exporting `900` synthetic `.npy` images (`300/class`).

---

## 4. Key Scientific Interpretations, Error Analysis & Limitations

### Why Deep CNNs Decisively Outperform Classical ML
1. **Stage 1 (+0.39 to +0.44 ROC-AUC, +0.5333 TPR@1%FPR):** Because non-lens galaxies were explicitly matched to equatorial Luminous Red Galaxies of similar brightness and $g-r$ color, global HOG/radial statistics compressed by linear PCA-50 perform near chance (`0.46–0.50` ROC-AUC). Pretrained **ResNet-18** and **DenseNet-121** jump to **`0.8933` ROC-AUC** (`0.9096` PR-AUC for DenseNet-121) by capturing localized tangential blue arcs around red central deflectors.
2. **Stage 2 Architecture Sensitivity (`DenseNet-121` vs. `ResNet-18`):** On subtle simulated dark matter perturbations (`64×64`), `ResNet-18` with flat `lr=1e-3` and `CrossEntropyLoss` stalled near the uniform saddle point (`0.5199` ROC-AUC, early stopped at epoch 15), whereas **`DenseNet-121`** (`FocalLoss(gamma=2.0)` + `CosineAnnealingLR` + dense multi-scale skip concatenation preserving high-frequency early-layer features) climbed monotonically to **`0.7059` test ROC-AUC** (`+0.186` over ResNet-18 and `+0.194` over RBF-SVM).
3. **cGAN Augmentation Effect on the Unchanged 360-Sample Test Set:** Adding `900` train-only cGAN samples produced an **architecture-dependent effect**:
   - **DenseNet-121 + cGAN improved clearly** (**`+0.0382` Macro-F1** to `0.5350`, **`+0.0189` ROC-AUC** to `0.7248`, validation ROC-AUC `0.7489`), because `FocalLoss(gamma=2.0)` naturally down-weights easier synthetic samples while leveraging them for regularization.
   - **ResNet-18 + cGAN slightly degraded** (`-0.0205` Macro-F1, `-0.0111` ROC-AUC), as `train_loss` dropped to `0.78` on synthetic cutouts while `val_loss` plateaued at `1.10` (synthetic-domain overfitting).

### Error & Failure-Case Analysis ([error_analysis_real.json](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/error_analysis_real.json))
- **Stage 1 (`5/30` test errors, `16.67%` error rate — see `outputs/plots/stage1_failure_cases_real.png`):**
  - `lens` recall reached **`93.33%`** (`14/15` confirmed lenses detected), with only **1 borderline false negative** (`LENS_J111433.617-020929.17`, confidence `0.58`) showing a faint, low-contrast arc.
  - The remaining **4 errors were false positives** (`non_lens` predicted as `lens` with `0.73–0.90` confidence), typical of field LRGs with nearby projected blue companion galaxies or spiral arms that visually mimic tangential lensing arcs.
- **Stage 2 (`160/360` test errors, `44.44%` error rate — see `outputs/plots/stage2_failure_cases_real.png`):**
  - Per-class performance on `DenseNet-121 + cGAN`: **`no_sub`** achieved `0.6831` F1 (`80.8%` recall), **`vortex`** achieved `0.5750` F1 (`57.5%` precision & recall), whereas **`subhalo`** achieved `0.3469` F1 (`28.3%` recall).
  - **Dominant Failure Mode (`subhalo` $\rightarrow$ `no_sub`):** Six of the top eight highest-confidence misclassifications are `subhalo` (and low-amplitude `vortex`) cutouts predicted as `no_sub`. Physically, compact CDM subhalos perturb only a few pixels along the Einstein ring; bilinearly downsampling raw `150×150` DeepLense images to `64×64` smooths out faint subhalo peaks, making low-mass realizations appear nearly identical to smooth `no_sub` halos.

### Limitations & Future Work
1. **Spatial Resolution Trade-off in Stage 2:** Resizing `150×150` ML4SCI cutouts to `64×64` enabled rapid CPU/cGAN iteration but attenuated small-scale `subhalo` residuals. Training DenseNet-121 at native `150×150` resolution on the full 30,000-image training pool on GPU is expected to raise `subhalo` recall substantially (toward the >0.95 AUC reported in full-scale DeepLense literature).
2. **Stage 1 Test-Set Sample Size:** With 200 balanced equatorial DECam DR10 3-band cutouts (`30` test systems), test confidence intervals remain broader than 10,000-image synthetic challenges; expanding across KiDS-South and multi-survey strong-lens catalogs will further tighten `TPR@1%FPR` estimates.
3. **Simulation-to-Observation Gap & cGAN Fidelity:** Stage 2 results quantify separability on *simulated* dark matter lensing regimes only; transferring classifiers or generators to real telescope rings requires explicit PSF, noise, and baryonic-structure domain adaptation, and higher-fidelity generative models (e.g., conditional diffusion) may outperform lightweight DCGANs for subtle sub-pixel augmentation.

---

## 5. Generated Figures Ready for Poster Presentation

- **Stage 1 ROC & PR Overlays:** [stage1_roc_comparison.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage1_roc_comparison.png), [stage1_pr_comparison.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage1_pr_comparison.png)
- **Stage 1 Confusion Matrices & Failure Cases:** [stage1_confusion_matrices.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage1_confusion_matrices.png), [stage1_failure_cases_real.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage1_failure_cases_real.png)
- **Stage 2 ROC & PR Overlays:** [stage2_roc_comparison.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_roc_comparison.png), [stage2_pr_comparison.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_pr_comparison.png)
- **Stage 2 Confusion Matrices, cGAN F1 Bar Chart, FID Curve & Failure Cases:** [stage2_confusion_matrices.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_confusion_matrices.png), [stage2_cgan_f1_comparison.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_cgan_f1_comparison.png), [stage2_cgan_fid_curve.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_cgan_fid_curve.png), [stage2_failure_cases_real.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_failure_cases_real.png)
- **cGAN Visual Progression Samples:** `outputs/cgan/samples_epoch_1.png` through `outputs/cgan/samples_epoch_25.png`
