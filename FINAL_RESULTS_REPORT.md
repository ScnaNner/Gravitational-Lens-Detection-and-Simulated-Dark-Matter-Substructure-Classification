# Final Project Results & Interpretation Report
**Two-Stage Gravitational Lens Detection and Simulated Dark Matter Substructure Classification Using Deep CNNs, Conventional ML Baselines, and Optional Conditional DCGAN Augmentation**

- **Author:** Yunus Emre Gamsız (`22290035`)
- **Repository:** https://github.com/ScnaNner/Gravitational-Lens-Detection-and-Simulated-Dark-Matter-Substructure-Classification
- **Hardware & Reproducibility:** Apple M2 Pro (`MPS` GPU), global `seed = 42`, YAML configuration ([configs/config.yaml](file:///Users/yunusemregamsiz/Desktop/ANN/configs/config.yaml)), persisted `70/15/15` stratified split manifests (`data/splits/`), and **`19/19` passing `pytest` unit & zero-leakage tests** (0 warnings).

---

## 1. Problem Definition, Task Connection & Simulation Boundaries

This project benchmarks a two-stage astronomical image classification pipeline connecting **wide-field observational lens screening** with **controlled simulated dark matter substructure characterization**:

1. **Stage 1 — Strong Gravitational Lens Detection (Real Observational Survey Cutouts):** Binary classification (`non_lens` vs. `lens`) on **600 strictly unique real ground-based 3-band ($g, r, i$) `101×101` FITS cutouts** (`0.20"/pixel`) retrieved from **DESI Legacy Imaging Surveys DR10 (DECam)**. Confirmed galaxy-scale strong lenses (`300` unique systems from the **KiDS DR4 Strong Lens Catalog** [Grespan et al. 2025/2026] and **lenscat**) are paired with sky-region-, brightness-, and color-matched **SDSS DR18 Luminous Red Galaxies (LRGs)** (`300` unique non-lens systems, $17.5 \le r \le 20.5$, $0.7 \le g-r \le 2.0$, $>36''$ from all known `lenscat` lenses).
2. **Stage 2 — Dark Matter Substructure Classification (Simulated Lensing Maps):** 3-class classification (`no_sub`, `subhalo`, `vortex`) on **7,500 genuine simulated strong-lensing cutouts** (`2,500/class`) sampled deterministically (`seed=42`) from the official **CERN ML4SCI DeepLense** 37,500-image benchmark (`150×150` single-band `.npy` cutouts resized bilinearly to **`128×128`**). Because wide-field observational lens catalogs lack ground-truth substructure labels, Stage 1 and Stage 2 are trained as separate supervised models. **Scientific Boundary:** All Stage 2 dark matter classes come from physics simulations; the Stage 2 models classify simulated lensing signatures of theoretical dark matter halo regimes and **do not claim direct dark matter identification in real telescope observations**.

---

## 2. Zero-Leakage Protocol, Preprocessing & Architectural Upgrades

- **Strict Zero Data Leakage (`70% Train / 15% Validation / 15% Test`):**
  - Persisted stratified split manifests in `data/splits/` (`Stage 1`: `420 / 90 / 90`; `Stage 2`: `5,250 / 1,125 / 1,125`) shared identically across all classical ML baselines, CNNs, and the cGAN.
  - `StandardScaler`, `PCA(40)` (on HOG), 5-fold Stratified CV, Stage 1 binary decision threshold calibration (strictly on validation), Dihedral $D_4$ training transforms, and the Stage 2 `128×128` EMA cGAN are fit **exclusively on the training/validation partitions**—zero test leakage, verified by `tests/test_no_leakage.py`.
- **Physics-Safe Preprocessing & Dihedral $D_4$ Symmetry:**
  - *Stage 1:* `NaN`/`Inf` $\rightarrow 0$, outer $15\times 15$ corner sky-noise $\sigma_{\text{sky}}$ estimation, non-linear flux stretch $I_{\text{scaled}} = \operatorname{arcsinh}(I / (3\sigma_{\text{sky}} + 10^{-8}))$, per-channel `[0, 1]` normalization.
  - *Stage 2:* `128×128` bilinear resize, per-image scaling to `[0, 1]` (CNNs/ML) or `[-1, 1]` (cGAN).
  - *Training & Inference Symmetry:* Exact $D_4$ rotations (`torch.rot90`) and horizontal/vertical flips during training, plus **8-view $D_4$ Equivariant Test-Time Augmentation (TTA)** at inference (no shear, no aspect-ratio distortion, no `RandomResizedCrop`).
- **Model Configurations Compared:**
  - **Classical ML Baselines (`RBF-Kernel SVM` & `Random Forest [200 trees]`):** Per-channel HOG descriptors compressed via train-only `PCA(40)` concatenated with train-standardized physical features (annular radial profiles, **azimuthal Einstein-ring Fourier harmonics $m=1..4$**, concentration/kurtosis, and Stage 1 $g-r$/$r-i$ radial color gradients), tuned via 5-fold Stratified CV.
  - **ANN 1 — ResNet-18 (Pretrained, Fine-Scale Spatial Stem):** Replaced destructive early `maxpool` with `nn.Identity()` (preserving 100% of pretrained ImageNet weights while keeping **`4×` higher internal feature-map area**), `Dropout(0.3)` + linear logit head (`softmax` at inference), `CrossEntropyLoss(label_smoothing=0.05)`, `AdamW(lr=3e-4, wd=1e-4)`, 2-epoch linear warmup + `CosineAnnealingLR`.
  - **ANN 2 — DenseNet-121 (Pretrained, Fine-Scale Spatial Stem):** Replaced `features.pool0` with `nn.Identity()`, dense multi-scale feature concatenation, linear logit head (`softmax` at inference), `FocalLoss(gamma=2.0)`, `AdamW(lr=3e-4, wd=1e-4)`, 2-epoch warmup + `CosineAnnealingLR`.
  - **Optional Extension — Stage 2 `128×128` EMA Conditional DCGAN:** 6-block class-conditioned `ConvTranspose2d` Generator (`Tanh` output in `[-1, 1]`, Exponential Moving Average `decay = 0.995`) + 6-block `SpectralNorm(Conv2d)` Discriminator (`BCEWithLogitsLoss`, label smoothing `0.9`), trained 40 epochs strictly on the 5,250 training cutouts (`Best ImageNet FID = 315.91` at epoch 18), exporting `1,500` synthetic `.npy` cutouts (`500/class`, ~22% mixing ratio) strictly into training.

---

## 3. Final Real-Data Benchmark Results (`data_mode = "real"`)

### Stage 1 — Real Observational 3-Band Strong Lens Detection (`420 train / 90 val / 90 test`)

| Model | Family | ROC-AUC | PR-AUC | Macro F1 | Accuracy | TPR@1%FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest (200 trees, HOG-PCA + Fourier/Color) | Classical ML | 0.8232 | 0.7864 | 0.7659 | 76.67% | 0.0222 |
| RBF SVM (HOG-PCA + Fourier/Color) | Classical ML | 0.8820 | 0.8366 | 0.8547 | 85.56% | 0.1111 |
| **ResNet-18** (Fine-Stem, CE + Dropout, $D_4$ TTA) | Deep CNN | **0.9279** | 0.9260 | 0.8776 | **87.78%** | **0.4222** |
| **DenseNet-121** (Fine-Stem, Focal + Cosine, $D_4$ TTA) | Deep CNN | **0.9422** | **0.9336** | **0.8778** | **87.78%** | 0.3333 |

### Stage 2 — Official CERN ML4SCI DeepLense Substructure (`5,250 train / 1,125 val / 1,125 test`, `128×128`)

| Model | Family | cGAN Aug | ROC-AUC (OvR) | PR-AUC | Macro F1 | Accuracy | ΔMacro F1 | ΔROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (200 trees, HOG-PCA + Fourier) | Classical ML | No | 0.5318 | 0.3596 | 0.3657 | 36.62% | — | — |
| RBF SVM (HOG-PCA + Fourier) | Classical ML | No | 0.5743 | 0.4021 | 0.4062 | 40.71% | — | — |
| ResNet-18 (Fine-Stem, CE + Dropout, $D_4$ TTA) | Deep CNN | No | 0.9894 | 0.9817 | 0.9307 | 93.07% | — | — |
| ResNet-18 + cGAN (+1,500 syn train) | Deep CNN | Yes | 0.9906 | 0.9834 | 0.9394 | 93.96% | **+0.0088** | **+0.0012** |
| DenseNet-121 (Fine-Stem, Focal + Cosine, $D_4$ TTA) | Deep CNN | No | 0.9914 | 0.9865 | 0.9457 | 94.58% | — | — |
| **DenseNet-121 + cGAN (+1,500 syn train)** | **Deep CNN** | **Yes** | **0.9923** | **0.9878** | **0.9537** | **95.38%** | **+0.0081** | **+0.0009** |

---

## 4. Iterative Engineering Ablation (Before vs. After Upgrade)

A major strength of this study is the **systematic root-cause diagnosis** between our initial real-data prototype and the upgraded pipeline:

| Benchmark Metric | Initial Real Run (`64×64` S2, Std Stem, Small Subsets) | Upgraded Real Run (`128×128` S2, Fine Stem, Warmup+Cosine, $D_4$ TTA) | Improvement |
| :--- | :---: | :---: | :---: |
| **Stage 1 — RBF SVM ROC-AUC / Acc** | `0.4578` / `53.3%` | **`0.8820`** / **`85.6%`** | `+0.4242` AUC / `+32.2%` Acc |
| **Stage 1 — DenseNet-121 ROC-AUC / F1** | `0.8933` / `0.8331` (30 test) | **`0.9422`** / **`0.8778`** (90 test) | `+0.0489` AUC / `+0.0447` F1 |
| **Stage 2 — ResNet-18 ROC-AUC / Acc** | `0.5199` / `32.8%` | **`0.9894`** / **`93.1%`** | **`+0.4695` AUC / `+60.3%` Acc** |
| **Stage 2 — DenseNet-121 ROC-AUC / Acc** | `0.7059` / `51.9%` | **`0.9914`** / **`94.6%`** | **`+0.2855` AUC / `+42.6%` Acc** |
| **Stage 2 — `subhalo` Class Recall** | `28.33%` | **`93.33%`** | **`+65.0%` recall!** |
| **Stage 2 — cGAN FID (ImageNet ResNet-18)** | `1164.87` (`64×64`, 1.68k train) | **`315.91`** (`128×128` EMA, 5.25k train) | **`3.7×` lower FID** |
| **Stage 2 — Best Model (`DenseNet-121 + cGAN`)** | `0.7248` AUC / `55.6%` Acc | **`0.9923` AUC / `95.38%` Acc** | **`+0.2675` AUC / `+39.8%` Acc** |

**Why the Upgrade Worked:** Removing the early stride-2 `MaxPool` layer combined with `128×128` inputs gave a **`16×` increase in spatial feature-map area entering Block 1** (`64×64` vs. `16×16`), stopping 3–6 px CDM `subhalo` perturbations from being erased by Nyquist aliasing. Pairing that with warmup + cosine annealing fixed ResNet-18's saddle-point collapse, while upgrading to a `128×128` EMA cGAN (`3.7×` lower FID) turned cGAN augmentation into a **consistent positive gain for BOTH CNN architectures** (`+0.88%` Macro-F1 on ResNet-18 and `+0.81%` Macro-F1 on DenseNet-121 on the unchanged 1,125-sample test set).

---

## 5. Error & Failure-Case Analysis ([error_analysis_real.json](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/error_analysis_real.json))

- **Stage 1 — Best Model (`DenseNet-121`, `11/90` errors, `12.22%` error rate; see [stage1_failure_cases_real.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage1_failure_cases_real.png)):**
  - Balanced per-class performance: **`non_lens`** F1 `0.8791` (`88.9%` recall, `87.0%` precision) and **`lens`** F1 `0.8764` (`86.7%` recall, `88.6%` precision).
  - **Failure modes:** High-confidence false positives (`GAL2_1237654028713591620`, `0.90` conf) occur when non-lens LRGs have projected nearby blue companion galaxies or spiral arms mimicking tangential arcs, while false negatives (`LENS_J120608.975-001831.03`, `LENS_J084520.009-005454.78`) correspond to very faint or small-Einstein-radius arcs partially blended with the bright central deflector light.
  - **CNN vs. Classical ML Purity Advantage:** While RBF-SVM achieved `0.8820` ROC-AUC using azimuthal Fourier modes and radial color gradients, its `TPR@1%FPR` remained only `0.1111` vs. **`0.4222` (`ResNet-18`)** and **`0.3333` (`DenseNet-121`)**—nearly **`4×` higher pure-sample recovery** for real astronomical surveys where false positives are costly to follow up spectroscopically.
- **Stage 2 — Best Model (`DenseNet-121 + cGAN`, `52/1,125` errors, `4.62%` error rate; see [stage2_failure_cases_real.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_failure_cases_real.png)):**
  - Uniformly high per-class F1 across all 375-sample test classes: **`no_sub`** `0.9585` (`98.7%` recall, `93.2%` precision), **`subhalo`** `0.9434` (`93.3%` recall, `95.4%` precision), **`vortex`** `0.9592` (`94.1%` recall, `97.8%` precision).
  - **Remaining 4.6% Failure Modes:** Most remaining errors are low-mass/off-ring `subhalo` or weak-amplitude `vortex` realizations predicted as `no_sub` (`subhalo_va_1267.npy`, `vortex_tr_4406.npy`), reflecting the physical signal-to-noise floor where faint substructure sits near the background noise amplitude.

### Limitations & Practical Implications
1. **Simulation-to-Observation Gap (Stage 2):** Stage 2 achieves `95.4%` accuracy / `0.9923` ROC-AUC on controlled physics simulations (`lenstronomy` / ML4SCI DeepLense); applying substructure classifiers to real telescope images would require explicit PSF, correlated sky-noise, and baryonic-structure domain adaptation.
2. **Stage 1 Rare-Event Class Imbalance in Real Surveys:** Our balanced `1:1` Stage 1 test set (`45` lenses / `45` matched LRGs) enables clean architectural comparison; in blind wide-field sky scans where true lenses occur at $\sim 1:10{,}000$, high-purity metrics such as `TPR@1%FPR` (where CNNs beat SVM by $3\text{–}4\times$) and human/active-learning vetting remain essential.
3. **Marginal cGAN Gains at High Data Scale:** With `5,250` real DeepLense training images, cGAN augmentation still yielded consistent `+0.8–0.9%` Macro-F1 gains on both CNNs; even larger relative benefits are expected in low-label regimes or with diffusion-based generators.

---

## 6. Generated Poster Figures (`outputs/plots/`)

- **Stage 1:** [stage1_roc_comparison.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage1_roc_comparison.png) · [stage1_pr_comparison.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage1_pr_comparison.png) · [stage1_confusion_matrices.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage1_confusion_matrices.png) · [stage1_failure_cases_real.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage1_failure_cases_real.png)
- **Stage 2:** [stage2_roc_comparison.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_roc_comparison.png) · [stage2_pr_comparison.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_pr_comparison.png) · [stage2_confusion_matrices.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_confusion_matrices.png) · [stage2_cgan_f1_comparison.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_cgan_f1_comparison.png) · [stage2_cgan_fid_curve.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_cgan_fid_curve.png) · [stage2_failure_cases_real.png](file:///Users/yunusemregamsiz/Desktop/ANN/outputs/plots/stage2_failure_cases_real.png)
- **cGAN Epoch Grids:** `outputs/cgan/samples_epoch_1.png` through `outputs/cgan/samples_epoch_40.png` (best FID at epoch 18).
