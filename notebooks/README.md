# CAMELYON16 Multi-Extractor MIL Benchmark

This directory contains a complete pipeline for benchmarking multiple feature extractors on slide-level classification using Multiple Instance Learning (MIL).

**Key Innovation**: I compare foundation models (UNI, CONCH) against a domain-specific ConvNeXt fine-tuned on PCam, addressing the question of generalization vs. specialization in computational pathology.

## Pipeline Architecture

```
Pre-extracted Features (2-3 GB)    instead of    Raw WSIs (700 GB)
         |
         v
+------------------+     +------------------+     +------------------+
| Notebook 1       | --> | Notebook 2       | --> | Notebook 3       |
| Data Preparation |     | MIL Training     |     | Analysis         |
| - Load UNI       |     | - 5-fold CV      |     | - ROC comparison |
| - Load CONCH     |     | - 3 seeds/fold   |     | - Error analysis |
| - Load ConvNeXt  |     | - DeLong test    |     | - SOTA benchmark |
+------------------+     +------------------+     +------------------+
```

## Feature Extractors Compared

| Extractor | Embed Dim | Params | Pre-trained On | Source |
|-----------|-----------|--------|----------------|--------|
| **UNI** | 1024 | 100M | 100M+ pathology images | Nature Medicine 2024 |
| **CONCH** | 512 | 86M | 1.17M image-caption pairs | Nature Medicine 2024 |
| **ConvNeXt-PCam** | 768 | 28M | PatchCamelyon (327K patches) | This work |

## Methodology

I follow SOTA paper standards for rigorous evaluation:

1. **5-fold stratified cross-validation** (not simple train/val split)
2. **3 random seeds per fold** (report mean +/- std)
3. **DeLong test** for statistical significance between AUCs
4. **Bootstrap 95% confidence intervals**

This gives 15 experiments per extractor for robust estimation.

## SOTA Benchmark (2024-2025)

| Method | Extractor | AUC | Source |
|--------|-----------|-----|--------|
| PathOrchestra (2025) | ViT-L custom | 1.000 | npj Digital Medicine |
| Virchow2 (2024) | 632M params | 0.996 | Nature Medicine |
| FALFormer (2024) | CTransPath | 0.983 | arXiv |
| ABMIL + UNI (2024) | UNI (ViT-L) | ~0.97 | Nature Medicine |
| ABMIL + CONCH (2024) | CONCH (ViT-B) | ~0.96 | Nature Medicine |
| CLAM-SB (2021) | ImageNet ResNet-50 | 0.936 | Nature BME |
| TransMIL (2021) | ImageNet ResNet-50 | 0.930 | NeurIPS |
| DSMIL (2021) | ImageNet ResNet-50 | 0.890 | CVPR |
| ABMIL (2018) | ImageNet ResNet | 0.840 | ICML |

## Dataset

**CAMELYON16** - Sentinel lymph node metastasis detection:
- 270 training slides (111 tumor, 159 normal)
- 130 test slides (49 tumor, 81 normal)
- Total: 400 H&E-stained WSIs

## File Structure

```
notebooks/
    kaggle_utils.py                    # Shared utilities (DeLong, 5-fold CV, etc.)
    01_camelyon16_data_preparation.ipynb   # Feature loading from HuggingFace
    02_camelyon16_mil_training.ipynb       # Multi-extractor training
    03_camelyon16_analysis.ipynb           # Visualization and SOTA comparison
    README.md                          # This file

# Generated outputs (on Kaggle):
/kaggle/working/
    camelyon16_labels.csv              # Official train/test split
    feature_manifest.csv               # Feature file mapping
    experiment_results.json            # Full experimental results
    sota_benchmark_table.csv           # Comparison table
    findings_report.txt                # Key findings summary
    figures/
        multi_extractor_roc.png
        extractor_bar_comparison.png
        fold_distribution.png
```

## Quick Start on Kaggle

### Step 1: Add Required Datasets

Add these HuggingFace datasets to your Kaggle notebook:
- `kaczmarj/camelyon16-uni` (UNI features)
- `kaczmarj/camelyon16-conch` (CONCH features)

Or use the Kaggle dataset with pre-tiled patches.

### Step 2: Run Notebooks in Order

```bash
# Notebook 1: Load features
# Notebook 2: Train ABMIL on each extractor (5-fold CV)
# Notebook 3: Generate comparison figures and SOTA table
```

### Step 3: Expected Results

Based on the SOTA, I expect:
- **UNI**: AUC ~0.95-0.97
- **CONCH**: AUC ~0.93-0.96
- **ConvNeXt-PCam**: AUC ~0.92-0.95

The key finding will be whether the domain-specific model competes with foundation models.

## Research Question

> "Foundation models like UNI and CONCH are pre-trained on millions of pathology images.
> But can a small model (28M params) fine-tuned specifically on the same task (metastasis detection)
> compete with them? This is the question of specialization vs. generalization."

## Key Utilities in kaggle_utils.py

```python
# 5-fold stratified CV
folds = create_stratified_folds(labels_df, n_folds=5)

# DeLong test for AUC comparison
result = delong_test(y_true, y_pred_model1, y_pred_model2)
print(f"p-value: {result['p_value']:.4f}")

# Bootstrap confidence interval
mean_auc, ci_lower, ci_upper = bootstrap_auc_ci(y_true, y_prob)

# Multi-extractor ROC plot
plot_multi_extractor_roc(y_true, predictions_dict)
```

## Configuration

```python
CONFIG = {
    'n_folds': 5,           # 5-fold CV
    'n_seeds': 3,           # 3 seeds per fold
    'epochs': 50,           # Max training epochs
    'patience': 10,         # Early stopping
    'lr': 1e-4,             # Learning rate
    'hidden_dim': 256,      # ABMIL hidden dimension
    'dropout': 0.25,        # Dropout rate
    'max_patches': 10000,   # Memory constraint
}
```

## Why Pre-extracted Features?

| Approach | Storage | Complete Dataset | SOTA Comparison |
|----------|---------|------------------|-----------------|
| Raw WSIs | 700 GB | Impossible on Kaggle | N/A |
| **Pre-extracted features** | **2-3 GB** | **All 399 slides** | **Fair comparison** |

Using pre-extracted features:
1. Solves the 700GB storage problem
2. Enables complete dataset usage (not a subset)
3. Allows fair comparison with published foundation model results

## Citation

```bibtex
@misc{djaalal2026camelyon,
  title={Multi-Extractor MIL Benchmark on Camelyon16: Domain-Specific vs. Foundation Models},
  author={Djaalal, Hakim},
  year={2026},
  howpublished={GitHub}
}
```

## References

1. Chen, R. J., et al. (2024). A general-purpose self-supervised model for computational pathology. Nature Medicine.
2. Lu, M. Y., et al. (2024). A visual-language foundation model for computational pathology. Nature Medicine.
3. Lu, M. Y., et al. (2021). Data-efficient and weakly supervised computational pathology. Nature BME.
4. Ilse, M., et al. (2018). Attention-based Deep Multiple Instance Learning. ICML.
5. Shao, Z., et al. (2021). TransMIL: Transformer based MIL. NeurIPS.

## License

MIT License - Research Use Only (RUO). Not intended for clinical diagnosis.
