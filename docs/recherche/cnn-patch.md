> **Archived study.** This page is the former README: the detailed patch-level CNN study (ConvNeXt-Tiny on PatchCamelyon). The whole product is described in the [main README](../../README.md).

<div align="center">

# 🔬 Histopathologic Cancer Detection with ConvNeXt

### Locked-Test AUC of 0.9979 on PatchCamelyon, Verified by 5-Fold Cross-Validation

<img src="../../figures_v2/gradcam/01_gradcam_comparison.png" alt="Grad-CAM Visualization: Model Interpretability on Histopathologic Tissue" width="100%"/>

<br/>

[![AUC-ROC](https://img.shields.io/badge/AUC--ROC-0.9979-brightgreen?style=for-the-badge&logo=target)](#-rigorous-re-evaluation-v2-locked-test-set--5-fold-cv)
[![Accuracy](https://img.shields.io/badge/Accuracy-98.47%25-blue?style=for-the-badge&logo=checkmarx)](#-rigorous-re-evaluation-v2-locked-test-set--5-fold-cv)
[![F1-Score](https://img.shields.io/badge/F1--Score-0.9810-orange?style=for-the-badge)](#-rigorous-re-evaluation-v2-locked-test-set--5-fold-cv)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](../../LICENSE)
[![HuggingFace](https://img.shields.io/badge/🤗_Model-HuggingFace-FFD21E?style=for-the-badge)](https://huggingface.co/hakim78/Cancer_pathos)

<br/>

**A deep learning pipeline for binary classification of metastatic cancer in histopathologic tissue patches, built with ConvNeXt-Tiny and a custom Residual Classification Head. Features comprehensive explainability through Grad-CAM analysis and PCam-specific center attention validation.**

[🇫🇷 Version Française](cnn-patch_FR.md)

</div>

---

## 📑 Table of Contents

- [Highlights](#-highlights)
- [Architecture](#-architecture)
- [Dataset](#-dataset)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Data Augmentation](#-data-augmentation)
- [Training](#-training)
- [Results](#-results)
- [Interpretability & Explainability](#-interpretability--explainability)
- [Whole-Slide Images (Camelyon16 MIL)](#-extension-to-whole-slide-images-camelyon16-mil)
- [Comparison with State of the Art](#-comparison-with-state-of-the-art)
- [Installation & Usage](#-installation--usage)
- [Project Structure](#-project-structure)
- [Lessons Learned](#-lessons-learned)
- [Future Work](#-future-work)
- [Citation](#-citation)
- [Acknowledgements](#-acknowledgements)
- [Author](#-author)

---

## 🌟 Highlights

| Feature | Details |
|:--------|:--------|
| 🏆 **Locked-Test Result** | AUC-ROC of 0.9979 on a strictly held-out test set (33,004 patches), 95 % CI [0.9975, 0.9982] |
| 🧠 **Modern Architecture** | ConvNeXt-Tiny backbone with custom Residual Head |
| 🔍 **Full Explainability** | Grad-CAM, counterfactual analysis, center attention validation |
| ⚡ **Efficient Training** | Mixed precision (AMP), cosine annealing, focal loss |
| 📊 **Rigorous Evaluation** | Locked test set, 5-fold CV (0.9975 ± 0.0001), bootstrap CIs, calibration |
| 🔬 **Whole-Slide Extension** | ABMIL + UNI on Camelyon16: test AUC 0.9954 ± 0.0039 over 5 folds (129 slides) |
| 🔄 **Test Time Augmentation** | 5-augmentation TTA, +4.5 basis points, significant (DeLong z = 6.62, p = 3.5e-11) |
| 📦 **Model Hub** | Weights available on [HuggingFace](https://huggingface.co/hakim78/Cancer_pathos) |

---

## 🏗 Architecture

### Model Overview

The model combines a **ConvNeXt-Tiny** backbone pretrained on ImageNet with a **custom Residual Classification Head** designed for binary cancer detection.

```
Input Image [B, 3, 96, 96]
         │
         ▼
┌─────────────────────────────┐
│     ConvNeXt-Tiny Backbone  │
│  (ImageNet Pretrained)      │
│                             │
│  Stage 1:  96 ch,  3 blocks │
│  Stage 2: 192 ch,  3 blocks │
│  Stage 3: 384 ch,  9 blocks │
│  Stage 4: 768 ch,  3 blocks │
└──────────┬──────────────────┘
           │
           ▼
   Global Average Pooling
        [B, 768]
           │
           ▼
┌─────────────────────────────┐
│   Residual Classification   │
│          Head               │
│                             │
│  Linear(768 → 256)          │
│  BatchNorm → GELU           │
│  Dropout(0.3)               │
│         │                   │
│         ├──── Residual ───┐ │
│         ▼                 │ │
│  Linear(256 → 256)        │ │
│  BatchNorm → GELU         │ │
│         ▼                 │ │
│       (+) ◄───────────────┘ │
│         │                   │
│  Linear(256 → 1)            │
└──────────┬──────────────────┘
           │
           ▼
     Output: Logits [B, 1]
```

### Key Design Choices

| Component | Choice | Rationale |
|:----------|:-------|:----------|
| **Backbone** | ConvNeXt-Tiny | Strong inductive biases for spatial patterns, robust to noise in histopathology images |
| **Head** | Residual FC | Better gradient flow, reduced overfitting vs. simple linear head |
| **Loss** | Focal Loss (α=0.25, γ=2.0) | Handles class imbalance, focuses on hard examples |
| **Optimizer** | AdamW (lr=1e-4, wd=1e-5) | Decoupled weight decay for better generalization |
| **Scheduler** | CosineAnnealingLR | Smooth decay from 1e-4 to 1e-7 over full training |
| **Parameters** | 28.3M (all trainable) | Full fine-tuning outperformed frozen backbone |

---

## 📊 Dataset

This project uses the **PatchCamelyon (PCam)** dataset from the [Histopathologic Cancer Detection](https://www.kaggle.com/c/histopathologic-cancer-detection) Kaggle competition.

| Property | Value |
|:---------|:------|
| **Total Images** | 220,025 |
| **Image Size** | 96 × 96 × 3 (RGB) |
| **Task** | Binary classification (cancer vs. non-cancer) |
| **Diagnostic Region** | Center 32 × 32 pixels |
| **Non-Cancer (class 0)** | 130,908 (59.5%) |
| **Cancer (class 1)** | 89,117 (40.5%) |
| **Imbalance Ratio** | 1.47:1 |
| **Train Split** | 154,017 (70%), stratified |
| **Validation Split** | 33,004 (15%), stratified |
| **Locked Test Split** | 33,004 (15%), stratified, used once |

> **Note:** In PatchCamelyon, a positive label indicates that the **center 32×32 pixel region** contains at least one pixel of tumor tissue. This is a critical domain constraint that influenced my augmentation strategy and Grad-CAM validation.

---

## 🔎 Exploratory Data Analysis

### Class Distribution

<div align="center">
<img src="../../figures/eda/01_class_distribution.png" alt="Class Distribution" width="70%"/>
<p><em>Figure 1: Class distribution showing moderate imbalance (59.5% vs 40.5%), addressed with Focal Loss.</em></p>
</div>

### Sample Images

<div align="center">
<img src="../../figures/eda/02_sample_images.png" alt="Sample Images" width="90%"/>
<p><em>Figure 2: Representative samples from both classes. Cancer patches show irregular cell morphology and dense nuclei clusters.</em></p>
</div>

### RGB Channel Analysis

<div align="center">
<img src="../../figures/eda/03_rgb_analysis.png" alt="RGB Analysis" width="85%"/>
<p><em>Figure 3: RGB channel distribution analysis revealing color differences between cancer and non-cancer tissue.</em></p>
</div>

### Pixel Intensity Distribution

<div align="center">
<img src="../../figures/eda/04_pixel_intensity.png" alt="Pixel Intensity" width="75%"/>
<p><em>Figure 4: Pixel intensity histograms showing distinct distribution patterns between classes.</em></p>
</div>

### Image Statistics

<div align="center">
<img src="../../figures/eda/05_image_statistics.png" alt="Image Statistics" width="85%"/>
<p><em>Figure 5: Summary statistics (mean, standard deviation, skewness) across the dataset.</em></p>
</div>

### Center Crop Analysis

<div align="center">
<img src="../../figures/eda/06_center_crop_analysis.png" alt="Center Crop Analysis" width="80%"/>
<p><em>Figure 6: Analysis of the diagnostic center 32×32 region vs. the full 96×96 patch, validating the PCam labeling protocol.</em></p>
</div>

---

## 🔄 Data Augmentation

I use a **heavy augmentation pipeline** built with [Albumentations](https://albumentations.ai/) to improve generalization and prevent overfitting on the relatively small 96×96 patches.

### Augmentation Pipeline

| Category | Transforms | Purpose |
|:---------|:-----------|:--------|
| **Geometric** | RandomRotate90, HorizontalFlip, VerticalFlip, Transpose, ShiftScaleRotate | Rotation/reflection invariance |
| **Morphological** | ElasticTransform, GridDistortion, OpticalDistortion | Tissue deformation robustness |
| **Color** | ColorJitter, HueSaturationValue, CLAHE, RandomBrightnessContrast | Stain variation invariance |
| **Noise** | GaussNoise, GaussianBlur | Scanner noise robustness |
| **Regularization** | CoarseDropout | Occlusion robustness |
| **Normalization** | ImageNet (μ=[0.485, 0.456, 0.406], σ=[0.229, 0.224, 0.225]) | Transfer learning compatibility |

### Augmentation Examples

<div align="center">
<img src="../../figures/augmentation/01_augmentation_examples.png" alt="Augmentation Examples" width="90%"/>
<p><em>Figure 7: Examples of augmented training samples showing the diversity of transformations applied.</em></p>
</div>

### Individual Transforms

<div align="center">
<img src="../../figures/augmentation/02_individual_transforms.png" alt="Individual Transforms" width="90%"/>
<p><em>Figure 8: Effect of each individual transform on a sample image.</em></p>
</div>

### Train/Validation Split

<div align="center">
<img src="../../figures_v2/11_data_split_70_15_15.png" alt="Data split 70/15/15" width="85%"/>
<p><em>Figure 9: Stratified 70/15/15 split of the 220,025 patches. The 15 % test set (33,004 patches) is locked and opened only once. Class balance is preserved at 40.50 % in all three subsets.</em></p>
</div>

### Sample Batch

<div align="center">
<img src="../../figures/augmentation/04_sample_batch.png" alt="Sample Batch" width="90%"/>
<p><em>Figure 10: A sample training batch after augmentation and normalization.</em></p>
</div>

---

## 🏋️ Training

### Training Configuration

| Parameter | Value |
|:----------|:------|
| **Epochs** | 20 max (final model) · 15 max per CV fold |
| **Batch Size** | 64 |
| **Optimizer** | AdamW (lr=1e-4, weight_decay=1e-5) |
| **Scheduler** | CosineAnnealingLR (T_max = epochs × steps per epoch, η_min=1e-7) |
| **Loss** | Focal Loss (α=0.25, γ=2.0) |
| **Mixed Precision** | Enabled (torch.cuda.amp) |
| **Early Stopping** | Patience = 4 epochs, on validation AUC |
| **GPU** | NVIDIA Tesla T4 |
| **Reproducibility** | All seeds fixed to 42 |

### Training Curves

<div align="center">
<img src="../../figures_v2/09_learning_curves_final.png" alt="Training Curves" width="90%"/>
<p><em>Figure 11: Final v2 model: AUC and loss per epoch over 20 epochs, early stopping on validation AUC. Training metrics are measured on augmented data, which is why they sit below the validation curve.</em></p>
</div>

### Generalization Gap

<div align="center">
<img src="../../figures_v2/10_generalization_gap_final.png" alt="Generalization Gap" width="75%"/>
<p><em>Figure 12: Generalization gap of the final v2 model. It narrows from +0.0355 to +0.0007 across the 20 epochs: no overfitting.</em></p>
</div>

---

## 📈 Results

### Summary Metrics: v1 run (validation split)

> These are **validation** metrics from the initial run. They also drove early stopping, which makes them slightly optimistic. The defensible figures are the locked-test ones reported in [Rigorous Re-evaluation](#-rigorous-re-evaluation-v2-locked-test-set--5-fold-cv).

| Metric | Without TTA | With TTA (×5) | Δ |
|:-------|:-----------:|:-------------:|:-:|
| **AUC-ROC** | 0.9980 | **0.9983** | +0.03% |
| **Accuracy** | 98.57% | **98.67%** | +0.10% |
| **F1-Score** | - | **0.9835** | - |
| **Brier Score** | - | **0.0110** | - |

### Metrics Summary

<div align="center">
<img src="../../figures/evaluation/08_metrics_summary.png" alt="Metrics Summary" width="85%"/>
<p><em>Figure 13: Comprehensive metrics summary dashboard.</em></p>
</div>

### Confusion Matrix

<div align="center">
<img src="../../figures/evaluation/01_confusion_matrix.png" alt="Confusion Matrix" width="60%"/>
<p><em>Figure 14: Confusion matrix on the validation set (44,005 samples). TN=25,936 | FP=246 | FN=339 | TP=17,484.</em></p>
</div>

### ROC Curve

<div align="center">
<img src="../../figures/evaluation/02_roc_curve.png" alt="ROC Curve" width="65%"/>
<p><em>Figure 15: Receiver Operating Characteristic curve, v1 validation split. AUC = 0.9983. The locked-test value is 0.9979.</em></p>
</div>

### Precision-Recall Curve

<div align="center">
<img src="../../figures/evaluation/03_precision_recall_curve.png" alt="Precision-Recall Curve" width="65%"/>
<p><em>Figure 16: Precision-Recall curve demonstrating strong performance even under class imbalance.</em></p>
</div>

### Calibration Curve

<div align="center">
<img src="../../figures/evaluation/04_calibration_curve.png" alt="Calibration Curve" width="65%"/>
<p><em>Figure 17: Calibration curve (reliability diagram), v1 run on the validation split (Brier Score = 0.0110). On the locked test set, the Brier Score is 0.0172.</em></p>
</div>

### Feature Embeddings (t-SNE)

<div align="center">
<img src="../../figures_v2/embeddings/01_tsne_2d.png" alt="t-SNE 2D" width="85%"/>
<p><em>Figure 18: 2D t-SNE of the 768-dimensional features, v2 weights, 5,000 locked-test patches. Left: ground truth. Right: predicted probability. The two lobes separate cleanly, and the overlap zone matches the probability gradient around 0.5.</em></p>
</div>

> 💡 **Interactive 3D t-SNE:** An interactive 3D visualization is available at [`figures/evaluation/06_tsne_3d.html`](../../figures/evaluation/06_tsne_3d.html), open it in your browser.

### Error Analysis

<div align="center">
<img src="../../figures_v2/14_error_analysis.png" alt="Error Analysis" width="95%"/>
<p><em>Figure 19: Errors on the locked test set at threshold 0.5: 506 out of 33,004 (1.53 %), split into 231 false positives and 275 false negatives. Only about 10 % of them sit far from the threshold, which is what makes uncertainty-based triage work.</em></p>
</div>

---

## 🧪 Rigorous Re-evaluation (v2, locked test set + 5-fold CV)

> **Why a v2?** The metrics above (AUC 0.9983) were measured on the **validation split**, which also drove early-stopping, making them slightly optimistic. To report a defensible, publication-grade number, the model was re-evaluated with a **strictly locked test set** and **stratified 5-fold cross-validation**.

**Protocol.** The dataset was split 70 % / 15 % / 15 % (stratified, seed 42). The **15 % test set (33,004 patches) is locked**: never used for training, epoch selection, or hyperparameter choice, and opened only once for the final metrics. Robustness was first estimated by 5-fold cross-validation on the train+validation portion (identical hyperparameters, early-stopping on each fold's own validation).

| Metric | 5-fold CV (mean ± σ) | Locked test, TTA ×5 | Test, no TTA |
|:-------|:--------------------:|:--------------------:|:-------------:|
| **AUC-ROC** | 0.9975 ± 0.0001 | **0.9979** | 0.9974 |
| **Accuracy** | 0.9821 ± 0.0008 | **0.9847** | 0.9827 |
| **F1-score** | 0.9778 ± 0.0010 | **0.9810** | 0.9787 |
| **Brier Score** | 0.0212 ± 0.0005 | **0.0172** | 0.0183 |
| **Sensitivity** | 0.9753 ± 0.0015 | **0.9794** | 0.9779 |
| **Specificity** | 0.9867 ± 0.0006 | **0.9882** | 0.9860 |

<div align="center">
<img src="../../figures_v2/02_roc_cv_confidence.png" alt="ROC across 5 CV folds" width="90%"/>
<p><em>ROC over the 5 cross-validation folds (mean AUC 0.9975 ± 0.0001). The right panel zooms the top-left corner, where the ±1σ confidence band becomes visible.</em></p>
</div>

<div align="center">
<img src="../../figures_v2/04_confusion_matrix_test.png" alt="Confusion matrix on the locked test set" width="90%"/>
<p><em>Confusion matrix on the locked test set (33,004 patches): TN=19,405 | FP=231 | FN=275 | TP=13,093, giving sensitivity 97.94 %, specificity 98.82 %.</em></p>
</div>

<div align="center">
<img src="../../figures_v2/03_calibration_reliability.png" alt="Calibration on the locked test set" width="65%"/>
<p><em>Reliability diagram on the locked test set: Brier = 0.0172, ECE = 0.0449, well-calibrated probability estimates.</em></p>
</div>

**TTA significance.** On the locked test set, TTA ×5 improves every metric; the gain is **statistically significant** (DeLong test on the AUC: z = 6.62, p < 10⁻⁴; paired bootstrap p < 0.05 for all six metrics) but **negligible in magnitude** (+0.0005 AUC). TTA is therefore retained as a robustness/calibration measure rather than a performance lever.

> Full reproducible pipeline in [`evaluation_pro/`](../../evaluation_pro/): `cancer-eval-pro.ipynb` (3-way split, 5-fold CV, locked-test evaluation), `make_figures_pro.py` (publication figures), `significance_test.py` (DeLong + paired bootstrap).

---

## 🎲 Uncertainty Quantification (MC Dropout)

To estimate epistemic uncertainty, I apply Monte Carlo Dropout on the v2 (locked-test) model: at inference the dropout layers are kept active (BatchNorm and LayerNorm stay frozen in eval mode) and the model is run 30 times per patch. The mean of the 30 sigmoid outputs is the prediction, and their standard deviation is the uncertainty.

On 20,000 locked-test patches (346 errors), 30 stochastic passes each:

- **Uncertainty is higher on mistakes.** Misclassified patches have a mean predictive std of 0.0142 versus 0.0085 for correct ones (1.68x higher, one-sided Mann-Whitney p = 5.6e-70).
- **Errors concentrate near the decision threshold.** Predictive standard deviation is lowest at the confident extremes and highest around 0.2 and 0.85, but the 346 errors cluster in the central band where the model hesitates.
- **A simple triage works.** Ranking patches by decreasing uncertainty and reviewing the top 10 % captures 20.2 % of the model's errors; that flagged set holds 3.50 % errors against 1.73 % overall, a 2.0x enrichment. This supports routing uncertain cases to a pathologist.

<div align="center">
<img src="../../figures_v2/uncertainty/02_uncertainty_vs_confidence.png" alt="Uncertainty vs mean probability" width="70%"/>
<p><em>Predictive standard deviation vs mean probability. Uncertainty is lowest at the extremes and peaks around 0.2 and 0.85, with a dip at 0.5; errors (red) concentrate near the decision threshold.</em></p>
</div>

**Limitation.** The uncertainty is estimated from the dropout located in the classification head. The ConvNeXt backbone was trained without stochastic depth (`drop_path_rate = 0`), so it stays deterministic and the absolute std values are small. The correct versus error separation remains highly significant nonetheless. A future training run including a non-zero `drop_path_rate` would enable uncertainty quantification over the whole network.

Code: [`evaluation_pro/regen_v2_kaggle.py`](../../evaluation_pro/regen_v2_kaggle.py) (20,000-patch run). Figures: [`figures_v2/uncertainty/`](../../figures_v2/uncertainty). Metrics: [`evaluation_pro/results/explainability_v2.json`](../../evaluation_pro/results/explainability_v2.json). The older `mc_dropout.json` holds a superseded 2,000-patch run.

---

## 🔎 Similarity Search (FAISS)

As an explainability-by-analogy tool, I index the 768-d backbone embeddings (the same features as the t-SNE) with FAISS and retrieve, for a query patch, its nearest cases in a reference base. The embeddings are L2-normalized and indexed with an exact `IndexFlatIP` (inner product on normalized vectors equals cosine similarity), which is instant at this scale and avoids the approximation of an IVF or PQ index.

Setup: a balanced reference base of 20,000 training patches, queried by 1,000 locked-test patches (the two sets are disjoint).

- **Retrieval precision@1 = 0.977**, **precision@5 = 0.979** (cancer 0.976, non-cancer 0.982). About 98% of the nearest neighbours share the query's true class.

This quantifies what the t-SNE only showed visually: the embedding space is semantically structured, with geometric proximity matching the biological class. It supports an explainability-by-analogy view ("here are the most similar cases in the base").

<div align="center">
<img src="../../figures_v2/similarity/01_similarity_retrieval.png" alt="Similarity retrieval: queries and their nearest neighbours" width="90%"/>
<p><em>Three query patches (left) and their 5 nearest neighbours. Confident cancer and non-cancer queries retrieve fully homogeneous neighbours, while the ambiguous query retrieves a mixed set.</em></p>
</div>

**Limitation.** The split is patch-level, not WSI-level, so nearby patches from the same slide can appear in both the base and the queries, which makes this precision an upper bound. The reference base is limited to PatchCamelyon with binary labels, so this is a proof of concept rather than a clinical case-retrieval tool. A production-scale version would rely on a dedicated vector database such as Qdrant, containerized and deployable in a certified health-data hosting (HDS) environment.

Code: [`evaluation_pro/faiss_similarity.py`](../../evaluation_pro/faiss_similarity.py). Figures: [`figures_v2/similarity/`](../../figures_v2/similarity). Metrics: [`evaluation_pro/results/faiss_similarity.json`](../../evaluation_pro/results/faiss_similarity.json).

---

## 🔍 Interpretability & Explainability

Interpretability is a cornerstone of this project. In medical imaging, understanding **why** a model makes a prediction is as important as the prediction itself. I employ three complementary explainability methods.

### Grad-CAM Visualization

Gradient-weighted Class Activation Mapping (Grad-CAM) highlights the regions most influential for the model's decision.

<div align="center">
<img src="../../figures_v2/gradcam/01_gradcam_comparison.png" alt="Grad-CAM Comparison" width="100%"/>
<p><em>Figure 20: Grad-CAM heatmaps comparing cancer and non-cancer predictions. The model focuses on morphological features consistent with pathologist diagnostic criteria.</em></p>
</div>

<div align="center">
<img src="../../figures_v2/gradcam/02_gradcam_with_center.png" alt="Grad-CAM with Center" width="90%"/>
<p><em>Figure 21: Grad-CAM overlaid with the diagnostic center 32×32 region (white box). The model's attention aligns with the PCam labeling protocol.</em></p>
</div>

### PCam Center Attention Validation

The PCam dataset labels are determined by the **center 32×32 pixels** of each 96×96 patch. I validate that the model has learned this domain constraint.

<div align="center">
<img src="../../figures_v2/gradcam/03_center_attention_analysis.png" alt="Center Attention Analysis" width="85%"/>
<p><em>Figure 22: Center vs. peripheral attention ratio analysis.</em></p>
</div>

| Class | Center/Peripheral Attention Ratio | Interpretation |
|:------|:---------------------------------:|:---------------|
| **Cancer** | **1.96** | Model strongly focuses on the diagnostic center region |
| **Non-Cancer** | 0.60 | Attention is not concentrated on the center |

Ratios measured on 300 patches.

> This validates that the model has implicitly learned the PCam labeling protocol: it concentrates attention on the center region for cancer predictions, consistent with the ground truth annotation scheme.

### Counterfactual Analysis

I mask high-attention regions and measure the drop in prediction confidence to verify that the model genuinely relies on the highlighted areas.

<div align="center">
<img src="../../figures_v2/gradcam/04_counterfactual_large.png" alt="Counterfactual Analysis" width="85%"/>
<p><em>Figure 23: Counterfactual analysis on 250 patches: masking the 20 % highest-attention pixels lowers the predicted probability by a median of 0.085 (mean 0.167; the distribution is strongly skewed).</em></p>
</div>

**Probability drop when masking the 20 % highest-attention pixels: median 0.085, mean 0.167; 44 % of patches drop by more than 0.1, 9.6 % by more than 0.5.**

This confirms that the Grad-CAM visualizations are not artifacts: the model genuinely uses these regions for its predictions.

### Error Explainability

<div align="center">
<img src="../../figures_v2/gradcam/05_gradcam_errors.png" alt="Grad-CAM Errors" width="90%"/>
<p><em>Figure 24: Grad-CAM analysis of misclassified samples. Error patterns reveal ambiguous tissue morphology at class boundaries.</em></p>
</div>

---

## 🧬 Extension to Whole-Slide Images (Camelyon16 MIL)

PatchCamelyon is a patch-level task. Real diagnosis happens at the **whole-slide** level: one gigapixel image (a WSI) carries a single slide-level label, and a metastasis can occupy a tiny fraction of the tissue. I extend the project to this setting with **weakly-supervised Multiple Instance Learning (MIL)** on **Camelyon16** (breast lymph-node WSIs), using one label per slide.

### Approach

<div align="center">
<img src="../../figures_v2/wsi/schema_pipeline.png" alt="ABMIL + UNI pipeline" width="100%"/>
<p><em>Each tissue tile is encoded by a frozen UNI foundation model (ViT-L, 1024-d). A gated-attention head (ABMIL) weights the tiles and pools them into a slide embedding, which a small classifier maps to P(tumor).</em></p>
</div>

A slide is treated as a **bag of tiles**. I use **pre-extracted UNI features** (a pathology foundation model, ViT-L/16, kept frozen) rather than raw pixels: the raw Camelyon16 slides total about 700 GB (impractical to store and re-tile), and shared features make the comparison with published foundation-model results fair and reproducible. An **ABMIL gated-attention** head (Ilse et al., 2018) learns one weight per tile and aggregates them into a single slide-level prediction. Only the lightweight attention head is trained; the encoder stays frozen.

### Data and protocol

Camelyon16 has 270 training slides (111 tumor, 159 normal) and 130 official test slides. The UNI feature release used here (`kaczmarj/camelyon16-uni`, CC-BY-NC-SA 4.0, academic use) provides features for **129 of the 130 test slides** (test_049 is absent from that release), so the test metrics are reported on 129 slides. To report a defensible number rather than a single lucky run, I use **5-fold stratified cross-validation** on the training slides and evaluate **each fold's model on the same official test set**.

### Result

<div align="center">
<img src="../../figures_v2/wsi/cv_roc.png" alt="5-fold ROC on the Camelyon16 test set" width="70%"/>
<p><em>ROC of the five independently trained folds on the official Camelyon16 test set (129 slides). Mean test AUC 0.9954 ± 0.0039.</em></p>
</div>

| Metric (official test, 5 folds) | Value |
|:--------------------------------|:-----:|
| **AUC-ROC** | **0.9954 ± 0.0039** (min 0.9890, max 0.9995) |
| Accuracy (threshold 0.5) | 0.9876 ± 0.0069 |
| Sensitivity (threshold 0.5) | 0.9755 ± 0.0091 |
| Specificity (threshold 0.5) | 0.9950 ± 0.0068 |

The very small standard deviation across folds shows the result is **stable, not a single lucky draw**. It is **consistent with, and at the upper end of, published ABMIL + UNI on Camelyon16 (about 0.97 to 0.977)**. I do not present it as beating the state of the art: this is slide-level binary AUC (the most favourable metric, not the lesion-level FROC task), the evaluation covers 129 of 130 slides, and the strength mostly reflects the quality of the UNI features rather than a new method.

### Attention localization

<div align="center">
<img src="../../figures_v2/wsi/heatmap_test_064.png" alt="Spatial attention map" width="100%"/>
<p><em>Attention weights reprojected onto tile coordinates for a tumor test slide (test_064): the model concentrates on a small focal region (left), with the top 1% of tiles highlighted (right).</em></p>
</div>

<div align="center">
<img src="../../figures_v2/wsi/overlay_test_064.png" alt="Attention overlaid on H&E tissue" width="100%"/>
<p><em>The same attention overlaid on the real H&E tissue (raw WSI from the public AWS Open Data mirror). The hot focus lands on a dense tissue region.</em></p>
</div>

The attention is **very concentrated**: on test_064 the **top 1% of tiles carry about 99.9% of the attention mass**. This cuts both ways. As a **strength**, it gives a precise, focal localization: the model points at a small region instead of spreading attention over the whole slide. As a **robustness caveat**, the slide-level decision then rests on very few tiles, so it is more sensitive to those tiles (noise, an artifact, or an extraction error there weighs heavily). These maps are **illustrative of the model's internal weighting; they are not validated against the Camelyon16 lesion annotations** (no FROC or IoU overlap), so they should not be read as a certified tumor-localization map.

### Limitations

This is one cross-validation set on a single dataset: the cross-fold spread captures training variance but not dataset shift. The features are third-party, pre-extracted and non-commercial (CC-BY-NC-SA), so the result reflects representation quality rather than an end-to-end system trained from pixels. Slide-level AUC is not the lesion-level FROC metric. The validation AUC saturates within a few epochs (UNI makes the internal train/val split trivially separable), so model selection carries little signal and the test AUC is the reported headline.

> Reproducible pipeline in [`evaluation_pro/`](../../evaluation_pro/): `wsi_step1_data.py` (features and alignment check), `wsi_step2_train.py` (single run), `wsi_step2_cv.py` (5-fold cross-validation), `wsi_step3_overlay.py` (tissue overlay), plus `make_wsi_schema.py` and `make_wsi_heatmap.py` for the figures.

---

## 🏅 Comparison with State of the Art

### PCam / Histopathologic Cancer Detection Leaderboard Context

| Method | AUC-ROC | Accuracy | Year | Notes |
|:-------|:-------:|:--------:|:----:|:------|
| B. S. Veeling et al. (PCam baseline) | 0.963 | - | 2018 | DenseNet, original PCam paper |
| **Mine (ConvNeXt-Tiny + TTA)** | **0.9979** | **98.47%** | **2026** | **Locked test set, single model, no ensembling** |

> **A word of caution.** Community results on the Kaggle version of PatchCamelyon are not centrally published, so no reliable distribution exists to compare against. The only sourced reference here is the original PCam paper. My figure is a locked-test AUC from a single model with no ensembling, and is reported as such rather than as a ranking claim.

---

## 🚀 Installation & Usage

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended: 8GB+ VRAM)

### Installation

```bash
# Clone the repository
git clone https://github.com/Hakim78/histopathologic-cancer-detection.git
cd CNN_Cancer_classification

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Download the Dataset

Download the dataset from [Kaggle](https://www.kaggle.com/c/histopathologic-cancer-detection/data):

```bash
kaggle competitions download -c histopathologic-cancer-detection
```

### Load Pretrained Model

```python
from model import build_model

# Automatically downloads weights from HuggingFace
model = build_model(pretrained_weights=True)
```

### Training

```bash
# Quick start
python main.py --data-path /path/to/histopathologic-cancer-detection

# Full configuration
python main.py \
    --data-path /path/to/data \
    --batch-size 64 \
    --epochs 50 \
    --lr 1e-4 \
    --output-dir ./outputs

# Or use the shell launcher
bash train.sh
```

### Evaluation

```bash
python evaluate.py \
    --model-path outputs/models/best_model.pth \
    --data-path /path/to/data \
    --output-dir outputs \
    --tta
```

### Grad-CAM Explainability

```bash
python gradcam.py \
    --model-path outputs/models/best_model.pth \
    --data-path /path/to/data \
    --output-dir outputs
```

### Run the Full Pipeline (Notebook)

Open and execute the notebook:

```bash
jupyter notebook notebooks/notebook_complet_8step.ipynb
```

The notebook contains all 8 steps:
1. **Setup & Imports**: Environment configuration
2. **EDA**: Exploratory Data Analysis
3. **Data Augmentation**: Albumentations pipeline
4. **Dataset & DataLoader**: PyTorch data pipeline
5. **Model & Loss**: ConvNeXt + Residual Head + Focal Loss
6. **Training**: 50 epochs with mixed precision
7. **Evaluation**: Metrics, ROC, PR, t-SNE, calibration
8. **Grad-CAM**: Explainability & center attention validation

---

## 📁 Project Structure

```
CNN_Cancer_classification/
│
├── README.md                           # This file (English)
├── README_FR.md                        # Version française
├── LICENSE                             # MIT License
├── requirements.txt                    # Python dependencies
├── .env                                # HuggingFace API token
├── .gitignore                          # Git ignore rules
│
├── config.py                           # Configuration & hyperparameters
├── model.py                            # CancerClassifier, ResidualHead, FocalLoss
├── datasets.py                         # PCamDataset, TTADataset, transforms
├── engine.py                           # train_one_epoch, validate
├── utils.py                            # Visualization helpers, denormalize
├── main.py                             # Training entry point (argparse CLI)
├── evaluate.py                         # Evaluation pipeline (metrics, plots)
├── gradcam.py                          # Grad-CAM explainability analysis
├── train.sh                            # Shell launcher for training
│
├── Instructions.ipynb                  # Colab quickstart notebook
├── CustomDataset.md                    # Usage guide for custom datasets
│
├── notebooks/
│   └── notebook_complet_8step.ipynb    # Complete 8-step pipeline
│
├── models/
│   └── .gitkeep                        # Weights hosted on HuggingFace
│
├── evaluation_pro/                     # Rigorous re-evaluation (v2) and WSI/MIL extension
│   ├── cancer-eval-pro.ipynb           # 3-way split, 5-fold CV, locked-test evaluation
│   ├── mc_dropout_analysis.py          # MC Dropout uncertainty
│   ├── faiss_similarity.py             # FAISS similarity search
│   ├── wsi_step1_data.py               # Camelyon16: UNI features + coords prep
│   ├── wsi_step2_train.py              # ABMIL + UNI single run
│   ├── wsi_step2_cv.py                 # ABMIL + UNI 5-fold cross-validation
│   ├── wsi_step3_overlay.py            # attention overlay on the raw WSI tissue
│   ├── make_wsi_schema.py              # MIL pipeline schematic
│   └── make_wsi_heatmap.py             # spatial attention figure
│
├── figures_v2/                         # v2 figures + WSI extension
│   └── wsi/                            # Camelyon16 MIL: schema, ROC, heatmap, overlay
│
└── figures/
    ├── eda/                            # Exploratory Data Analysis (6 figures)
    │   ├── 01_class_distribution.png
    │   ├── 02_sample_images.png
    │   ├── 03_rgb_analysis.png
    │   ├── 04_pixel_intensity.png
    │   ├── 05_image_statistics.png
    │   └── 06_center_crop_analysis.png
    │
    ├── augmentation/                   # Augmentation Analysis (4 figures)
    │   ├── 01_augmentation_examples.png
    │   ├── 02_individual_transforms.png
    │   ├── 03_train_val_split.png
    │   └── 04_sample_batch.png
    │
    ├── training/                       # Training Progress (2 figures)
    │   ├── 01_training_curves.png
    │   └── 02_generalization_gap.png
    │
    ├── evaluation/                     # Evaluation Metrics (8 files)
    │   ├── 01_confusion_matrix.png
    │   ├── 02_roc_curve.png
    │   ├── 03_precision_recall_curve.png
    │   ├── 04_calibration_curve.png
    │   ├── 05_tsne_2d.png
    │   ├── 06_tsne_3d.html
    │   ├── 07_error_analysis.png
    │   └── 08_metrics_summary.png
    │
    └── gradcam/                        # Explainability (5 figures)
        ├── 01_center_attention_analysis.png
        ├── 02_counterfactual_analysis.png
        ├── 03_gradcam_with_center.png
        ├── 04_gradcam_comparison.png
        └── 05_gradcam_errors.png
```

---

## 💡 Lessons Learned

1. **Focal Loss > BCE for imbalanced medical data.** Even with moderate imbalance (1.47:1), Focal Loss consistently outperformed standard Binary Cross-Entropy by focusing the model on hard-to-classify boundary cases.

2. **Center attention matters for PCam.** Validating that the model focuses on the diagnostic center 32×32 region was crucial. Early experiments without center-aware validation showed high metrics but poor Grad-CAM alignment: the model was exploiting peripheral artifacts.

3. **Heavy augmentation prevents overfitting on small patches.** With only 96×96 pixels of context, the model quickly memorizes training data. Aggressive geometric + color augmentation was essential to close the generalization gap.

4. **Residual Head > Linear Head.** Adding a residual connection in the classification head improved validation AUC by ~0.2% over a simple linear layer, likely due to better gradient flow during fine-tuning.

5. **Test Time Augmentation is cheap, not decisive.** TTA with 5 views added +4.5 basis points of AUC on the locked test set (paired DeLong z = 6.62, p = 3.5 × 10⁻¹¹): statistically significant, negligible in magnitude.

6. **Calibration has to be measured, not assumed.** A model that says "90% cancer" should be right 90% of the time. The locked-test Brier Score is 0.0172. A good score on public patches says nothing yet about calibration on hospital slides, which requires a prospective validation.

---

## 🔮 Future Work

- [ ] **Multi-scale analysis**: Incorporate patches at different magnification levels for richer context
- [ ] **Vision Transformer comparison**: Benchmark against ViT, Swin Transformer, and MedViT
- [ ] **External validation**: Test on Camelyon16/17 whole-slide images for clinical generalizability
- [ ] **Uncertainty quantification**: Add Monte Carlo Dropout or ensemble-based confidence intervals
- [ ] **Streamlit/Gradio demo**: Build an interactive web application for real-time inference
- [ ] **ONNX/TensorRT export**: Optimize for production deployment
- [ ] **Attention rollout**: Compare Grad-CAM with attention-based explainability methods

---

## 📝 Citation

If you find this work useful, please consider citing:

```bibtex
@misc{djaalal2026histocancer,
  title     = {Histopathologic Cancer Detection with ConvNeXt:
               Locked-Test AUC 0.9979 with Full Interpretability},
  author    = {Djaalal, Hakim},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/Hakim78/histopathologic-cancer-detection}
}
```

### References

```
[1] B. S. Veeling, J. Linmans, J. Winkens, T. Cohen, M. Welling.
    "Rotation Equivariant CNNs for Digital Pathology."
    arXiv:1806.03962, 2018.

[2] Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, S. Xie.
    "A ConvNet for the 2020s." CVPR 2022.

[3] T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár.
    "Focal Loss for Dense Object Detection." ICCV 2017.

[4] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra.
    "Grad-CAM: Visual Explanations from Deep Networks via
     Gradient-based Localization." ICCV 2017.
```

---

## 🙏 Acknowledgements

- [PatchCamelyon (PCam)](https://github.com/basveeling/pcam) for the dataset
- [Kaggle](https://www.kaggle.com/c/histopathologic-cancer-detection) for hosting the competition
- [timm](https://github.com/huggingface/pytorch-image-models) for the ConvNeXt implementation
- [Albumentations](https://albumentations.ai/) for the augmentation pipeline
- [HuggingFace Hub](https://huggingface.co/) for model hosting

---

## 👤 Author

<div align="center">

**Hakim Djaalal**

*Master's in Big Data & AI Development: IPSSI*

[![GitHub](https://img.shields.io/badge/GitHub-Hakim78-181717?style=for-the-badge&logo=github)](https://github.com/Hakim78)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-hakim78-FFD21E?style=for-the-badge)](https://huggingface.co/hakim78)

</div>

---

<div align="center">

**If you found this project useful, please consider giving it a ⭐**

<a href="https://github.com/Hakim78/histopathologic-cancer-detection/stargazers">
<img src="https://img.shields.io/github/stars/Hakim78/CNN_Cancer_classification?style=social" alt="GitHub Stars"/>
</a>

</div>
