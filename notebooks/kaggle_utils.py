"""
Kaggle Utilities for Camelyon16 Multi-Extractor MIL Benchmark
==============================================================

This module provides utilities for the multi-extractor MIL benchmark on Camelyon16.
I use PRE-EXTRACTED FEATURES from HuggingFace instead of processing raw WSIs because:
1. Raw WSIs are ~700GB - impossible to store on Kaggle (70GB limit)
2. Pre-extracted features enable fair comparison with published foundation model results
3. Reproducibility - everyone uses the same embeddings

Key components:
- Multi-format feature loading (.pt for UNI/CONCH, .h5 for others)
- 5-fold stratified cross-validation with multiple seeds
- DeLong test for statistical comparison of AUCs (with proper covariance)
- ABMIL model (Gated Attention) - single source of truth
- SOTA 2024-2025 benchmarks

Author: Hakim DJAALAL
Date: February 2026
"""

import os
import sys
import json
import random
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import h5py

from tqdm.auto import tqdm


# =============================================================================
# CONFIGURATION & REPRODUCIBILITY
# =============================================================================

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility across all libraries.
    I fix all seeds to ensure my results are reproducible.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def get_device() -> torch.device:
    """
    Get the best available device (GPU if available).
    I check for GPU availability and log the device specs.
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU] Using {gpu_name} with {gpu_memory:.1f} GB memory")
    else:
        device = torch.device('cpu')
        print("[CPU] No GPU available, using CPU")
    return device


def setup_logging(log_file: Optional[str] = None) -> logging.Logger:
    """
    Configure logging for the pipeline.
    """
    logger = logging.getLogger('camelyon16_pipeline')
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# =============================================================================
# SOTA BENCHMARKS 2024-2025
# =============================================================================

SOTA_BENCHMARKS = {
    # Classic MIL methods (ImageNet extractors)
    'ABMIL (Ilse 2018)': {
        'extractor': 'ImageNet ResNet',
        'auc': 0.840,
        'source': 'ICML 2018',
        'category': 'classic'
    },
    'DSMIL (Li 2021)': {
        'extractor': 'ImageNet ResNet-50',
        'auc': 0.890,
        'source': 'CVPR 2021',
        'category': 'classic'
    },
    'TransMIL (Shao 2021)': {
        'extractor': 'ImageNet ResNet-50',
        'auc': 0.930,
        'source': 'NeurIPS 2021',
        'category': 'classic'
    },
    'CLAM-SB (Lu 2021)': {
        'extractor': 'ImageNet ResNet-50',
        'auc': 0.936,
        'source': 'Nature BME 2021',
        'category': 'classic'
    },
    # Foundation model era (2024-2025)
    'ABMIL + CONCH (Lu 2024)': {
        'extractor': 'CONCH (ViT-B)',
        'auc': 0.960,
        'source': 'Nature Med 2024',
        'category': 'foundation'
    },
    'ABMIL + UNI (Chen 2024)': {
        'extractor': 'UNI (ViT-L, 100M params)',
        'auc': 0.970,
        'source': 'Nature Med 2024',
        'category': 'foundation'
    },
    'FALFormer (2024)': {
        'extractor': 'CTransPath',
        'auc': 0.983,
        'source': 'arXiv 2024',
        'category': 'advanced'
    },
    'Virchow2 (Vorontsov 2024)': {
        'extractor': 'Virchow2 (632M params)',
        'auc': 0.996,
        'source': 'Nature Med 2024',
        'category': 'foundation'
    },
}

# Feature extractor configurations available on HuggingFace
FEATURE_EXTRACTORS = {
    'uni': {
        'hf_repo': 'MahmoodLab/hest-benchmark',
        'subfolder': 'embed/CAMELYON16/uni_v1',
        'file_pattern': '*.pt',
        'embed_dim': 1024,
        'description': 'UNI - Universal pathology foundation model (Nature Medicine 2024)',
        'params': '~304M (ViT-L/16)',
        'trained_on': '100M+ pathology images'
    },
    'conch': {
        'hf_repo': 'MahmoodLab/hest-benchmark',
        'subfolder': 'embed/CAMELYON16/conch_v1',
        'file_pattern': '*.pt',
        'embed_dim': 512,
        'description': 'CONCH - Vision-language foundation model (Nature Medicine 2024)',
        'params': '86M',
        'trained_on': '1.17M image-caption pairs',
        'mode': 'vision-only'  # Use vision-only for ABMIL slide classification
    },
    'resnet50': {
        'hf_repo': 'MahmoodLab/hest-benchmark',
        'subfolder': 'embed/CAMELYON16/resnet50',
        'file_pattern': '*.pt',
        'embed_dim': 1024,
        'description': 'ResNet-50 ImageNet pretrained (baseline)',
        'params': '25M',
        'trained_on': 'ImageNet-1K'
    },
    'convnext_pcam': {
        'hf_repo': 'hakim78/Cancer_pathos',
        'subfolder': None,
        'file_pattern': '*.h5',
        'embed_dim': 768,
        'description': 'ConvNeXt-Tiny fine-tuned on PCam (AUC 0.9983)',
        'params': '28M',
        'trained_on': 'PatchCamelyon (327K patches)'
    }
}


# =============================================================================
# CAMELYON16 OFFICIAL LABELS
# =============================================================================

# Official Camelyon16 test set labels from the challenge reference.csv
# Source: https://github.com/jafarinia/snuffy/blob/main/datasets/camelyon16/reference.csv
# Original source: https://camelyon16.grand-challenge.org/
# The test set has 130 slides named test_001.tif to test_130.tif
# Labels: 0 = Normal (negative), 1 = Tumor (contains metastasis: macro or micro)
# Note: test_049 is sometimes excluded from evaluation (per NCRF/Baidu Research)
# Distribution: 49 tumor + 81 normal = 130 slides
CAMELYON16_TEST_LABELS = {
    'test_001': 1, 'test_002': 1, 'test_003': 0, 'test_004': 1, 'test_005': 0,
    'test_006': 0, 'test_007': 0, 'test_008': 1, 'test_009': 0, 'test_010': 1,
    'test_011': 1, 'test_012': 0, 'test_013': 1, 'test_014': 0, 'test_015': 0,
    'test_016': 1, 'test_017': 0, 'test_018': 0, 'test_019': 0, 'test_020': 0,
    'test_021': 1, 'test_022': 0, 'test_023': 0, 'test_024': 0, 'test_025': 0,
    'test_026': 1, 'test_027': 1, 'test_028': 0, 'test_029': 1, 'test_030': 1,
    'test_031': 0, 'test_032': 0, 'test_033': 1, 'test_034': 0, 'test_035': 0,
    'test_036': 0, 'test_037': 0, 'test_038': 1, 'test_039': 0, 'test_040': 1,
    'test_041': 0, 'test_042': 0, 'test_043': 0, 'test_044': 0, 'test_045': 0,
    'test_046': 1, 'test_047': 0, 'test_048': 1, 'test_049': 0, 'test_050': 0,
    'test_051': 1, 'test_052': 1, 'test_053': 0, 'test_054': 0, 'test_055': 0,
    'test_056': 0, 'test_057': 0, 'test_058': 0, 'test_059': 0, 'test_060': 0,
    'test_061': 1, 'test_062': 0, 'test_063': 0, 'test_064': 1, 'test_065': 1,
    'test_066': 1, 'test_067': 0, 'test_068': 1, 'test_069': 1, 'test_070': 0,
    'test_071': 1, 'test_072': 0, 'test_073': 1, 'test_074': 1, 'test_075': 1,
    'test_076': 0, 'test_077': 0, 'test_078': 0, 'test_079': 1, 'test_080': 0,
    'test_081': 0, 'test_082': 1, 'test_083': 0, 'test_084': 1, 'test_085': 0,
    'test_086': 0, 'test_087': 0, 'test_088': 0, 'test_089': 0, 'test_090': 1,
    'test_091': 0, 'test_092': 1, 'test_093': 0, 'test_094': 1, 'test_095': 0,
    'test_096': 0, 'test_097': 1, 'test_098': 0, 'test_099': 1, 'test_100': 0,
    'test_101': 0, 'test_102': 1, 'test_103': 0, 'test_104': 1, 'test_105': 1,
    'test_106': 0, 'test_107': 0, 'test_108': 1, 'test_109': 0, 'test_110': 1,
    'test_111': 0, 'test_112': 0, 'test_113': 1, 'test_114': 1, 'test_115': 0,
    'test_116': 1, 'test_117': 1, 'test_118': 0, 'test_119': 0, 'test_120': 0,
    'test_121': 1, 'test_122': 1, 'test_123': 0, 'test_124': 0, 'test_125': 0,
    'test_126': 0, 'test_127': 0, 'test_128': 0, 'test_129': 0, 'test_130': 0,
}


def create_camelyon16_labels() -> pd.DataFrame:
    """
    Create the official Camelyon16 labels DataFrame.

    Training set (270 slides):
    - tumor_001 to tumor_111 (111 slides, label=1)
    - normal_001 to normal_159 (159 slides, label=0)

    Test set (130 slides):
    - test_001 to test_130 (labels from official reference.csv)

    I use the official split from the Camelyon16 challenge.
    """
    data = []

    # Training set: 111 tumor + 159 normal = 270 slides
    for i in range(1, 112):
        data.append({
            'slide_id': f'tumor_{i:03d}',
            'label': 1,
            'split': 'train'
        })

    for i in range(1, 160):
        data.append({
            'slide_id': f'normal_{i:03d}',
            'label': 0,
            'split': 'train'
        })

    # Test set: 130 slides with labels from official reference
    for slide_id, label in CAMELYON16_TEST_LABELS.items():
        data.append({
            'slide_id': slide_id,
            'label': label,
            'split': 'test'
        })

    df = pd.DataFrame(data)

    # Verify counts
    train_df = df[df['split'] == 'train']
    test_df = df[df['split'] == 'test']

    assert len(train_df) == 270, f"Expected 270 training slides, got {len(train_df)}"
    assert len(test_df) == 130, f"Expected 130 test slides, got {len(test_df)}"
    assert train_df['label'].sum() == 111, f"Expected 111 tumor in train, got {train_df['label'].sum()}"
    assert test_df['label'].sum() == 49, f"Expected 49 tumor in test, got {test_df['label'].sum()}"

    return df


# =============================================================================
# MULTI-FORMAT FEATURE LOADING
# =============================================================================

def load_features_auto(path: str) -> Tuple[torch.Tensor, Optional[List[str]]]:
    """
    Load features automatically detecting the format (.pt or .h5).
    I support both PyTorch tensors (.pt) from HuggingFace and HDF5 (.h5) from custom extraction.

    Args:
        path: Path to feature file

    Returns:
        Tuple of (features_tensor, patch_names or None)
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Feature file not found: {path}")

    try:
        if path.suffix == '.pt':
            # PyTorch format (UNI, CONCH from HuggingFace)
            data = torch.load(path, map_location='cpu', weights_only=True)
            if isinstance(data, torch.Tensor):
                features = data.float()
            elif isinstance(data, dict):
                # Some repos store as {'features': tensor, 'coords': ...}
                if 'features' in data:
                    features = data['features'].float()
                elif 'embeddings' in data:
                    features = data['embeddings'].float()
                else:
                    # Try first tensor-like value
                    for v in data.values():
                        if isinstance(v, torch.Tensor) and v.ndim == 2:
                            features = v.float()
                            break
                    else:
                        raise ValueError(f"Cannot find features tensor in {path}")
            else:
                raise ValueError(f"Unexpected data type in {path}: {type(data)}")

            return features, None

        elif path.suffix == '.h5':
            # HDF5 format (custom extraction)
            with h5py.File(path, 'r') as f:
                features = torch.from_numpy(f['features'][:]).float()
                patch_names = None
                if 'patch_names' in f:
                    patch_names = [
                        name.decode() if isinstance(name, bytes) else name
                        for name in f['patch_names'][:]
                    ]
            return features, patch_names

        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

    except Exception as e:
        raise RuntimeError(f"Failed to load features from {path}: {e}")


def load_extractor_features(
    features_dir: Path,
    extractor_name: str,
    slide_ids: List[str],
    expected_dim: Optional[int] = None
) -> Dict[str, torch.Tensor]:
    """
    Load features for a specific extractor and set of slides.
    I handle different file formats and naming conventions.

    Args:
        features_dir: Directory containing feature files
        extractor_name: Name of the extractor (for logging)
        slide_ids: List of slide IDs to load
        expected_dim: Expected embedding dimension (for validation)

    Returns:
        Dictionary mapping slide_id to features tensor
    """
    features_dict = {}
    slide_ids_set = set(slide_ids)

    # Find all feature files
    feature_files = list(features_dir.glob('*.pt')) + list(features_dir.glob('*.h5'))

    if not feature_files:
        print(f"[WARN] No feature files found in {features_dir}")
        return features_dict

    for file_path in tqdm(feature_files, desc=f"Loading {extractor_name}"):
        # Extract slide_id from filename
        slide_id = file_path.stem

        # Handle different naming conventions
        # Some repos use: tumor_001.pt, others: CAMELYON16_tumor_001.pt
        matched_id = None
        if slide_id in slide_ids_set:
            matched_id = slide_id
        else:
            # Try to find a match by substring
            for s_id in slide_ids_set:
                if s_id in slide_id or slide_id.endswith(s_id):
                    matched_id = s_id
                    break

        if matched_id is None:
            continue

        try:
            features, _ = load_features_auto(str(file_path))

            # Validate dimensions
            if features.ndim != 2:
                print(f"[WARN] {file_path.name}: expected 2D tensor, got {features.ndim}D")
                continue

            if expected_dim is not None and features.shape[1] != expected_dim:
                print(f"[WARN] {file_path.name}: expected dim {expected_dim}, got {features.shape[1]}")

            features_dict[matched_id] = features

        except Exception as e:
            print(f"[ERROR] Failed to load {file_path.name}: {e}")
            continue

    return features_dict


# =============================================================================
# ABMIL MODEL (SINGLE SOURCE OF TRUTH)
# =============================================================================

class GatedAttention(nn.Module):
    """
    Gated Attention mechanism for MIL.
    I use both tanh and sigmoid gates for more expressive attention weights.
    Reference: Ilse et al., ICML 2018
    """
    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float = 0.25):
        super().__init__()
        self.attention_V = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh()
        )
        self.attention_U = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Sigmoid()
        )
        self.attention_w = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [N_patches, embed_dim]
        Returns:
            attention_weights: [N_patches, 1]
            gated_features: [N_patches, hidden_dim]
        """
        V = self.attention_V(x)
        U = self.attention_U(x)
        gated = V * U
        gated = self.dropout(gated)
        scores = self.attention_w(gated)
        attention_weights = F.softmax(scores, dim=0)
        return attention_weights, gated


class ABMIL(nn.Module):
    """
    Attention-Based Multiple Instance Learning.
    I aggregate patch embeddings into slide-level predictions using learned attention.

    This is the SINGLE source of truth for the ABMIL model in this pipeline.
    Import from kaggle_utils instead of redefining in notebooks.
    """
    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 256,
        n_classes: int = 1,
        dropout: float = 0.25
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        # Feature transformation
        self.feature_extractor = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Gated attention
        self.attention = GatedAttention(hidden_dim, hidden_dim // 2, dropout)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_classes)
        )

    def forward(
        self,
        bag: torch.Tensor,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for a single bag (slide).

        Args:
            bag: [N_patches, embed_dim]
            return_attention: Whether to return attention weights

        Returns:
            Dictionary with 'logits', optionally 'attention' and 'slide_embedding'
        """
        h = self.feature_extractor(bag)
        attention_weights, _ = self.attention(h)
        slide_embedding = torch.sum(attention_weights * h, dim=0)
        logits = self.classifier(slide_embedding)

        output = {'logits': logits}
        if return_attention:
            output['attention'] = attention_weights.squeeze(-1)
            output['slide_embedding'] = slide_embedding

        return output


# =============================================================================
# 5-FOLD CROSS-VALIDATION
# =============================================================================

def create_stratified_folds(
    labels_df: pd.DataFrame,
    n_folds: int = 5,
    label_col: str = 'label',
    slide_id_col: str = 'slide_id',
    random_state: int = 42
) -> List[Tuple[List[str], List[str]]]:
    """
    Create stratified k-fold splits.
    I use stratification to ensure balanced folds.
    """
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    slide_ids = labels_df[slide_id_col].values
    labels = labels_df[label_col].values

    folds = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(slide_ids, labels)):
        train_ids = slide_ids[train_idx].tolist()
        val_ids = slide_ids[val_idx].tolist()
        folds.append((train_ids, val_ids))

        n_pos_train = sum(labels[train_idx])
        n_pos_val = sum(labels[val_idx])
        print(f"  Fold {fold_idx + 1}: Train {len(train_ids)} (pos={n_pos_train}) | "
              f"Val {len(val_ids)} (pos={n_pos_val})")

    return folds


def train_single_fold(
    model: nn.Module,
    train_features: Dict[str, torch.Tensor],
    val_features: Dict[str, torch.Tensor],
    train_labels: Dict[str, int],
    val_labels: Dict[str, int],
    epochs: int = 50,
    lr: float = 1e-4,
    patience: int = 10,
    max_patches: int = 10000,
    device: str = 'cuda'
) -> Tuple[float, Dict[str, Any]]:
    """
    Train ABMIL for a single fold.
    I return the best validation AUC and the predictions for analysis.
    """
    from sklearn.metrics import roc_auc_score

    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_auc = 0
    best_val_predictions = None
    patience_counter = 0

    train_slide_ids = list(train_features.keys())

    for epoch in range(epochs):
        # Training
        model.train()
        np.random.shuffle(train_slide_ids)

        for slide_id in train_slide_ids:
            features = train_features[slide_id].to(device)
            label = torch.tensor([train_labels[slide_id]], dtype=torch.float32).to(device)

            # Subsample if too many patches
            if len(features) > max_patches:
                indices = torch.randperm(len(features))[:max_patches]
                features = features[indices]

            optimizer.zero_grad()
            output = model(features)
            loss = criterion(output['logits'].unsqueeze(0), label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Validation
        model.eval()
        val_preds = []
        val_true = []
        val_slide_ids = []

        with torch.no_grad():
            for slide_id, features in val_features.items():
                features = features.to(device)
                if len(features) > max_patches:
                    indices = torch.randperm(len(features))[:max_patches]
                    features = features[indices]

                output = model(features)
                prob = torch.sigmoid(output['logits']).item()

                val_preds.append(prob)
                val_true.append(val_labels[slide_id])
                val_slide_ids.append(slide_id)

        val_auc = roc_auc_score(val_true, val_preds) if len(set(val_true)) > 1 else 0.5
        scheduler.step()

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_val_predictions = {
                'slide_ids': val_slide_ids,
                'y_true': val_true,
                'y_prob': val_preds,
                'y_pred': [1 if p > 0.5 else 0 for p in val_preds]
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    return best_val_auc, best_val_predictions


# =============================================================================
# DELONG TEST (CORRECT IMPLEMENTATION WITH COVARIANCE)
# =============================================================================

def compute_midrank(x: np.ndarray) -> np.ndarray:
    """
    Compute midranks for DeLong test.
    """
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N)
    T2[J] = T + 1
    return T2


def compute_delong_components(
    y_true: np.ndarray,
    y_score: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Compute AUC and placement values for DeLong test.

    Returns:
        auc: Area under ROC curve
        v10: Placement values for positive samples
        v01: Placement values for negative samples
    """
    positive_idx = np.where(y_true == 1)[0]
    negative_idx = np.where(y_true == 0)[0]

    m = len(positive_idx)
    n = len(negative_idx)

    if m == 0 or n == 0:
        raise ValueError("Both classes must be present")

    # Compute AUC using Mann-Whitney U statistic
    positive_scores = y_score[positive_idx]
    negative_scores = y_score[negative_idx]

    # V10: for each positive, proportion of negatives ranked below
    v10 = np.zeros(m)
    for i, pos_score in enumerate(positive_scores):
        v10[i] = np.mean(pos_score > negative_scores) + 0.5 * np.mean(pos_score == negative_scores)

    # V01: for each negative, proportion of positives ranked above
    v01 = np.zeros(n)
    for j, neg_score in enumerate(negative_scores):
        v01[j] = np.mean(positive_scores > neg_score) + 0.5 * np.mean(positive_scores == neg_score)

    auc = np.mean(v10)

    return auc, v10, v01


def delong_test(
    y_true: np.ndarray,
    y_pred_1: np.ndarray,
    y_pred_2: np.ndarray
) -> Dict[str, float]:
    """
    Perform DeLong test to compare two ROC curves.
    I implement the CORRECT version with proper covariance estimation.

    Reference: DeLong et al. (1988) - Comparing the Areas Under Two or More
    Correlated Receiver Operating Characteristic Curves

    Args:
        y_true: Ground truth labels (same samples for both models)
        y_pred_1: Predictions from model 1
        y_pred_2: Predictions from model 2

    Returns:
        Dictionary with AUCs, z-statistic, and p-value
    """
    from scipy import stats

    y_true = np.asarray(y_true)
    y_pred_1 = np.asarray(y_pred_1)
    y_pred_2 = np.asarray(y_pred_2)

    # Compute components for both models
    auc1, v10_1, v01_1 = compute_delong_components(y_true, y_pred_1)
    auc2, v10_2, v01_2 = compute_delong_components(y_true, y_pred_2)

    m = len(v10_1)
    n = len(v01_1)

    # Variance of AUC1
    s10_1 = np.var(v10_1, ddof=1)
    s01_1 = np.var(v01_1, ddof=1)
    var1 = s10_1 / m + s01_1 / n

    # Variance of AUC2
    s10_2 = np.var(v10_2, ddof=1)
    s01_2 = np.var(v01_2, ddof=1)
    var2 = s10_2 / m + s01_2 / n

    # Covariance between AUC1 and AUC2 (CRITICAL - not zero!)
    # This accounts for the correlation when models are tested on the same data
    cov10 = np.cov(v10_1, v10_2, ddof=1)[0, 1]
    cov01 = np.cov(v01_1, v01_2, ddof=1)[0, 1]
    cov = cov10 / m + cov01 / n

    # Variance of the difference
    var_diff = var1 + var2 - 2 * cov

    # Z-statistic
    if var_diff > 0:
        z = (auc1 - auc2) / np.sqrt(var_diff)
    else:
        z = 0.0

    # Two-sided p-value
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    return {
        'auc_1': auc1,
        'auc_2': auc2,
        'auc_diff': auc1 - auc2,
        'var_1': var1,
        'var_2': var2,
        'covariance': cov,
        'z_statistic': z,
        'p_value': p_value,
        'significant_005': p_value < 0.05,
        'significant_001': p_value < 0.01
    }


def compare_extractors_delong(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    reference: str = 'convnext_pcam'
) -> pd.DataFrame:
    """
    Compare all extractors against a reference using DeLong test.
    """
    from sklearn.metrics import roc_auc_score

    if reference not in predictions:
        raise ValueError(f"Reference '{reference}' not in predictions")

    ref_preds = np.asarray(predictions[reference])
    results = []

    # Add reference first
    ref_auc = roc_auc_score(y_true, ref_preds)
    results.append({
        'Extractor': f'{reference} (ref)',
        'AUC': ref_auc,
        'Diff vs ref': 0.0,
        'p-value': 1.0,
        'Significant': ''
    })

    for name, preds in predictions.items():
        if name == reference:
            continue

        preds = np.asarray(preds)
        comparison = delong_test(y_true, ref_preds, preds)

        results.append({
            'Extractor': name,
            'AUC': comparison['auc_2'],
            'Diff vs ref': comparison['auc_diff'],
            'p-value': comparison['p_value'],
            'Significant': '**' if comparison['significant_001'] else ('*' if comparison['significant_005'] else '')
        })

    return pd.DataFrame(results).sort_values('AUC', ascending=False)


# =============================================================================
# METRICS & EVALUATION
# =============================================================================

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray
) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.
    """
    from sklearn.metrics import (
        roc_auc_score, accuracy_score, f1_score,
        precision_score, recall_score, confusion_matrix
    )

    metrics = {
        'auc': roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5,
        'accuracy': accuracy_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
    }

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['tn'] = int(tn)
        metrics['fp'] = int(fp)
        metrics['fn'] = int(fn)
        metrics['tp'] = int(tp)

    return metrics


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
    Compute AUC with confidence interval via bootstrapping.
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.RandomState(seed)
    bootstrapped_aucs = []

    for _ in range(n_bootstraps):
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            continue
        auc = roc_auc_score(y_true[indices], y_prob[indices])
        bootstrapped_aucs.append(auc)

    bootstrapped_aucs = np.array(bootstrapped_aucs)
    alpha = (1 - ci) / 2
    lower = np.percentile(bootstrapped_aucs, alpha * 100)
    upper = np.percentile(bootstrapped_aucs, (1 - alpha) * 100)
    mean_auc = np.mean(bootstrapped_aucs)

    return mean_auc, lower, upper


# =============================================================================
# VISUALIZATION
# =============================================================================

def setup_plot_style():
    """Configure matplotlib for professional plots."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'figure.dpi': 150,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'font.family': 'sans-serif',
    })


def plot_multi_extractor_roc(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    output_path: Optional[str] = None,
    title: str = 'Multi-Extractor ROC Comparison'
) -> plt.Figure:
    """
    Plot REAL ROC curves for multiple extractors.
    I use actual predictions, not simulated curves.
    """
    from sklearn.metrics import roc_curve, roc_auc_score

    fig, ax = plt.subplots(figsize=(10, 10))

    colors = {
        'convnext_pcam': '#E64A19',
        'uni': '#1976D2',
        'conch': '#388E3C',
        'resnet50': '#7B1FA2'
    }

    for name, preds in predictions.items():
        preds = np.asarray(preds)
        fpr, tpr, _ = roc_curve(y_true, preds)
        auc = roc_auc_score(y_true, preds)
        color = colors.get(name, 'gray')
        ax.plot(fpr, tpr, color=color, linewidth=2.5, label=f'{name} (AUC={auc:.4f})')

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC=0.500)')

    # Add CLAM baseline
    ax.axhline(y=0.936, color='gray', linestyle=':', alpha=0.5, linewidth=1)
    ax.text(0.02, 0.94, 'CLAM (0.936)', fontsize=9, color='gray')

    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')

    return fig


def plot_extractor_comparison_bar(
    results: Dict[str, Dict[str, float]],
    output_path: Optional[str] = None,
    title: str = 'Feature Extractor Comparison'
) -> plt.Figure:
    """
    Plot bar chart comparing extractors with error bars.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    names = list(results.keys())
    means = [results[n]['mean_auc'] for n in names]
    stds = [results[n].get('std_auc', 0) for n in names]

    sorted_indices = np.argsort(means)[::-1]
    names = [names[i] for i in sorted_indices]
    means = [means[i] for i in sorted_indices]
    stds = [stds[i] for i in sorted_indices]

    colors = ['#E64A19' if 'convnext' in n else '#1976D2' for n in names]
    bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, edgecolor='black', linewidth=1)

    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.005,
                f'{mean:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylabel('AUC-ROC')
    ax.set_title(title)
    ax.set_ylim([0.7, 1.05])
    ax.axhline(y=0.936, color='red', linestyle='--', alpha=0.7, label='CLAM baseline (0.936)')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')

    return fig


def plot_attention_comparison(
    attention_dict: Dict[str, np.ndarray],
    slide_id: str,
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Compare attention distributions from different extractors.
    """
    n_extractors = len(attention_dict)
    fig, axes = plt.subplots(1, n_extractors, figsize=(5 * n_extractors, 4))

    if n_extractors == 1:
        axes = [axes]

    for ax, (name, attention) in zip(axes, attention_dict.items()):
        sorted_att = np.sort(attention)[::-1]
        n_show = min(100, len(sorted_att))
        ax.bar(range(n_show), sorted_att[:n_show], width=1.0, color='steelblue')
        ax.set_xlabel('Patch Rank (Top 100)')
        ax.set_ylabel('Attention Weight')
        entropy = -np.sum(attention * np.log(attention + 1e-8))
        ax.set_title(f'{name}\nMax={attention.max():.4f}, Entropy={entropy:.2f}')

    plt.suptitle(f'Attention Comparison - {slide_id}', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')

    return fig


def create_full_benchmark_table(
    my_results: Dict[str, Dict[str, float]],
    include_sota: bool = True
) -> pd.DataFrame:
    """
    Create benchmark table with my results and SOTA.
    """
    data = []

    for extractor, metrics in my_results.items():
        mean_auc = metrics['mean_auc']
        std_auc = metrics.get('std_auc', 0)
        auc_str = f"{mean_auc:.4f}" + (f" +/- {std_auc:.4f}" if std_auc > 0 else "")

        data.append({
            'Method': f'ABMIL + {extractor}',
            'Feature Extractor': FEATURE_EXTRACTORS.get(extractor, {}).get('description', extractor),
            'AUC': auc_str,
            'AUC_num': mean_auc,
            'Source': 'This work',
            'Category': 'this_work'
        })

    if include_sota:
        for method, info in SOTA_BENCHMARKS.items():
            data.append({
                'Method': method,
                'Feature Extractor': info['extractor'],
                'AUC': f"{info['auc']:.3f}",
                'AUC_num': info['auc'],
                'Source': info['source'],
                'Category': info['category']
            })

    df = pd.DataFrame(data)
    df = df.sort_values('AUC_num', ascending=False).reset_index(drop=True)

    return df[['Method', 'Feature Extractor', 'AUC', 'Source']]


# =============================================================================
# ADVANCED VISUALIZATIONS (30 Publication-Quality Figures)
# =============================================================================

# Global color scheme for consistency
COLORS = {
    'convnext_pcam': '#E64A19',  # Deep orange - our model
    'uni': '#1976D2',             # Blue
    'conch': '#388E3C',           # Green
    'resnet50': '#7B1FA2',        # Purple
    'owkin': '#7B1FA2',           # Purple (alias)
    'tumor': '#D32F2F',           # Red
    'normal': '#1565C0',          # Blue
}


def save_figure(fig: plt.Figure, output_path: str, dpi: int = 300) -> None:
    """Standard figure saving with consistent settings."""
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    print(f"[SAVED] {output_path}")


# ---------------------------------------------------------------------------
# NOTEBOOK 1: DATA PREPARATION (Assets 1-5)
# ---------------------------------------------------------------------------

def plot_dataset_split_distribution(
    labels_df: pd.DataFrame,
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 1: Bar chart of Tumor vs Normal distribution in Train vs Test.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Compute counts
    train_df = labels_df[labels_df['split'] == 'train']
    test_df = labels_df[labels_df['split'] == 'test']

    train_tumor = train_df['label'].sum()
    train_normal = len(train_df) - train_tumor
    test_tumor = test_df['label'].sum()
    test_normal = len(test_df) - test_tumor

    x = np.arange(2)
    width = 0.35

    tumor_counts = [train_tumor, test_tumor]
    normal_counts = [train_normal, test_normal]

    bars1 = ax.bar(x - width/2, tumor_counts, width, label='Tumor (Metastatic)',
                   color=COLORS['tumor'], edgecolor='black', linewidth=1)
    bars2 = ax.bar(x + width/2, normal_counts, width, label='Normal',
                   color=COLORS['normal'], edgecolor='black', linewidth=1)

    # Annotate counts
    for bar, count in zip(bars1, tumor_counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                str(count), ha='center', va='bottom', fontsize=12, fontweight='bold')
    for bar, count in zip(bars2, normal_counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                str(count), ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_ylabel('Number of Slides', fontsize=12)
    ax.set_title('Camelyon16 Dataset Distribution\nTrain vs Test Split', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Training\n(n={len(train_df)})', f'Test\n(n={len(test_df)})'], fontsize=11)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, max(train_normal, test_normal) * 1.15])

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_patches_per_slide_distribution(
    patch_counts: Dict[str, Dict[str, int]],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 2: Violin plot of patches per slide distribution by extractor.

    Args:
        patch_counts: {extractor: {slide_id: n_patches}}
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    data = []
    labels = []
    medians = {}

    for extractor, counts in patch_counts.items():
        values = list(counts.values())
        data.append(values)
        labels.append(extractor)
        medians[extractor] = np.median(values)

    parts = ax.violinplot(data, positions=range(len(labels)), showmeans=True, showmedians=True)

    # Color the violins
    for i, (pc, label) in enumerate(zip(parts['bodies'], labels)):
        pc.set_facecolor(COLORS.get(label, 'gray'))
        pc.set_alpha(0.7)

    # Add median lines and annotations
    for i, (label, median) in enumerate(medians.items()):
        ax.axhline(y=median, xmin=(i+0.3)/len(labels), xmax=(i+0.7)/len(labels),
                   color=COLORS.get(label, 'gray'), linestyle='--', linewidth=2, alpha=0.8)
        min_val = min(patch_counts[label].values())
        max_val = max(patch_counts[label].values())
        ax.text(i, max_val + 500, f'Med: {int(median)}\n[{min_val}-{max_val}]',
                ha='center', va='bottom', fontsize=9)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace('_', '\n') for l in labels], fontsize=11)
    ax.set_ylabel('Number of Patches per Slide', fontsize=12)
    ax.set_title('Patch Distribution by Feature Extractor', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_embedding_dim_comparison(
    extractors_info: Dict[str, Dict],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 3: Styled table figure showing extractor specifications.
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis('off')

    # Prepare data
    columns = ['Extractor', 'Architecture', 'Params', 'Embed Dim', 'Training Data', 'Source']
    cell_data = []
    cell_colors = []

    for i, (name, info) in enumerate(extractors_info.items()):
        row = [
            name,
            info.get('architecture', 'ViT'),
            info.get('params', 'N/A'),
            str(info.get('embed_dim', 'N/A')),
            info.get('trained_on', 'N/A'),
            info.get('source', 'N/A')
        ]
        cell_data.append(row)

        # Alternate colors, highlight our model
        if 'convnext' in name.lower():
            cell_colors.append(['#FFCCBC'] * len(columns))  # Light orange
        elif i % 2 == 0:
            cell_colors.append(['#E3F2FD'] * len(columns))  # Light blue
        else:
            cell_colors.append(['white'] * len(columns))

    table = ax.table(
        cellText=cell_data,
        colLabels=columns,
        cellColours=cell_colors,
        colColours=['#1976D2'] * len(columns),
        loc='center',
        cellLoc='center'
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Bold headers
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(fontweight='bold', color='white')
        # Bold ConvNeXt row
        if row > 0 and 'convnext' in cell_data[row-1][0].lower():
            cell.set_text_props(fontweight='bold')

    ax.set_title('Feature Extractor Comparison', fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_feature_coverage_heatmap(
    coverage_matrix: np.ndarray,
    slide_ids: List[str],
    extractors: List[str],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 4: Binary heatmap of feature availability.

    Args:
        coverage_matrix: [n_slides, n_extractors] binary matrix
        slide_ids: List of slide IDs
        extractors: List of extractor names
    """
    fig, ax = plt.subplots(figsize=(8, 12))

    # Custom colormap: red for missing, green for available
    cmap = LinearSegmentedColormap.from_list('coverage', ['#FFCDD2', '#C8E6C9'])

    im = ax.imshow(coverage_matrix, cmap=cmap, aspect='auto')

    ax.set_xticks(range(len(extractors)))
    ax.set_xticklabels(extractors, rotation=45, ha='right', fontsize=10)

    # Show only subset of slide labels
    n_show = min(40, len(slide_ids))
    step = max(1, len(slide_ids) // n_show)
    ax.set_yticks(range(0, len(slide_ids), step))
    ax.set_yticklabels([slide_ids[i] for i in range(0, len(slide_ids), step)], fontsize=8)

    ax.set_xlabel('Feature Extractor', fontsize=12)
    ax.set_ylabel('Slide ID', fontsize=12)
    ax.set_title('Feature Coverage Matrix\n(Green = Available, Red = Missing)',
                 fontsize=14, fontweight='bold')

    # Add coverage percentages at bottom
    coverage_pct = coverage_matrix.mean(axis=0) * 100
    for i, pct in enumerate(coverage_pct):
        ax.text(i, len(slide_ids) + 2, f'{pct:.1f}%', ha='center', fontsize=10, fontweight='bold')

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_tsne_embeddings(
    embeddings_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 5: t-SNE visualization of slide-level embeddings.

    Args:
        embeddings_dict: {extractor: (coords_2d, labels)}
    """
    from sklearn.metrics import silhouette_score

    n_extractors = len(embeddings_dict)
    fig, axes = plt.subplots(1, n_extractors, figsize=(6 * n_extractors, 5))

    if n_extractors == 1:
        axes = [axes]

    for ax, (extractor, (coords, labels)) in zip(axes, embeddings_dict.items()):
        # Plot points
        for label, color, name in [(1, COLORS['tumor'], 'Tumor'), (0, COLORS['normal'], 'Normal')]:
            mask = labels == label
            ax.scatter(coords[mask, 0], coords[mask, 1], c=color, label=name,
                      alpha=0.6, s=50, edgecolors='white', linewidth=0.5)

        # Compute silhouette score
        sil_score = silhouette_score(coords, labels)

        ax.set_xlabel('t-SNE 1', fontsize=11)
        ax.set_ylabel('t-SNE 2', fontsize=11)
        ax.set_title(f'{extractor}\nSilhouette = {sil_score:.3f}', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle('t-SNE of Mean Slide Embeddings', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


# ---------------------------------------------------------------------------
# NOTEBOOK 2: TRAINING (Assets 6-18)
# ---------------------------------------------------------------------------

def plot_training_curves(
    history: Dict[str, List[float]],
    extractor_name: str,
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Assets 6-8: Training curves for a single extractor.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history['train_loss']) + 1)
    color = COLORS.get(extractor_name, '#1976D2')

    # Loss subplot
    ax = axes[0]
    ax.plot(epochs, history['train_loss'], color=color, linewidth=2, label='Train Loss')
    if 'val_loss' in history:
        ax.plot(epochs, history['val_loss'], color=color, linewidth=2, linestyle='--', label='Val Loss')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.set_title('Training & Validation Loss', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    # AUC subplot
    ax = axes[1]
    ax.plot(epochs, history['train_auc'], color=color, linewidth=2, label='Train AUC')
    ax.plot(epochs, history['val_auc'], color=color, linewidth=2, linestyle='--', label='Val AUC')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('AUC-ROC', fontsize=11)
    ax.set_title('Training & Validation AUC', fontsize=12, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1.0])

    # Mark best validation AUC
    best_epoch = np.argmax(history['val_auc'])
    best_auc = history['val_auc'][best_epoch]
    ax.axvline(x=best_epoch + 1, color='green', linestyle=':', alpha=0.7)
    ax.scatter([best_epoch + 1], [best_auc], color='green', s=100, zorder=10, marker='*')
    ax.annotate(f'Best: {best_auc:.4f}', xy=(best_epoch + 1, best_auc),
                xytext=(best_epoch + 3, best_auc - 0.05), fontsize=10,
                arrowprops=dict(arrowstyle='->', color='green'))

    plt.suptitle(f'Training Curves - {extractor_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_convergence_comparison(
    histories: Dict[str, Dict[str, List[float]]],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 9: Convergence comparison across extractors.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    for extractor, history in histories.items():
        epochs = range(1, len(history['val_auc']) + 1)
        color = COLORS.get(extractor, 'gray')
        final_auc = history['val_auc'][-1]
        best_auc = max(history['val_auc'])
        ax.plot(epochs, history['val_auc'], color=color, linewidth=2.5,
                label=f'{extractor} (final={final_auc:.4f}, best={best_auc:.4f})')

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Validation AUC', fontsize=12)
    ax.set_title('Convergence Comparison Across Extractors', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1.0])

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    extractor_name: str,
    output_path: Optional[str] = None,
    show_percentages: bool = True
) -> plt.Figure:
    """
    Assets 10-12: Confusion matrix for a single extractor.
    """
    from sklearn.metrics import confusion_matrix as compute_cm

    fig, ax = plt.subplots(figsize=(8, 6))

    cm = compute_cm(y_true, y_pred)
    total = cm.sum()

    # Create annotation with counts and percentages
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = 100 * count / total
            annot[i, j] = f'{count}\n({pct:.1f}%)'

    color = COLORS.get(extractor_name, '#1976D2')
    cmap = LinearSegmentedColormap.from_list('custom', ['white', color])

    sns.heatmap(cm, annot=annot, fmt='', cmap=cmap, ax=ax,
                xticklabels=['Non-Metastatic', 'Metastatic'],
                yticklabels=['Non-Metastatic', 'Metastatic'],
                linewidths=2, linecolor='black',
                annot_kws={'fontsize': 14, 'fontweight': 'bold'})

    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(f'Confusion Matrix - {extractor_name}', fontsize=14, fontweight='bold')

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_confusion_matrices_grid(
    results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 13: Grid of confusion matrices.

    Args:
        results: {extractor: (y_true, y_pred)}
    """
    from sklearn.metrics import confusion_matrix as compute_cm

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))

    if n == 1:
        axes = [axes]

    vmax = 0
    cms = {}
    for extractor, (y_true, y_pred) in results.items():
        cm = compute_cm(y_true, y_pred)
        cms[extractor] = cm
        vmax = max(vmax, cm.max())

    for ax, (extractor, cm) in zip(axes, cms.items()):
        color = COLORS.get(extractor, '#1976D2')
        cmap = LinearSegmentedColormap.from_list('custom', ['white', color])

        total = cm.sum()
        annot = np.empty_like(cm, dtype=object)
        for i in range(2):
            for j in range(2):
                annot[i, j] = f'{cm[i,j]}\n({100*cm[i,j]/total:.1f}%)'

        sns.heatmap(cm, annot=annot, fmt='', cmap=cmap, ax=ax, vmin=0, vmax=vmax,
                    xticklabels=['Normal', 'Tumor'], yticklabels=['Normal', 'Tumor'],
                    annot_kws={'fontsize': 11, 'fontweight': 'bold'}, linewidths=1)
        ax.set_title(extractor, fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')

    plt.suptitle('Test Set Confusion Matrices — Multi-Extractor Comparison',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_roc_curve_with_optimal(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 14: ROC curves with optimal threshold (Youden's J) marked.
    """
    from sklearn.metrics import roc_curve, roc_auc_score

    fig, ax = plt.subplots(figsize=(10, 10))

    for extractor, y_prob in predictions.items():
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        mean_auc, ci_lower, ci_upper = bootstrap_auc_ci(y_true, y_prob)

        color = COLORS.get(extractor, 'gray')

        # Find optimal threshold (Youden's J)
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        optimal_fpr = fpr[optimal_idx]
        optimal_tpr = tpr[optimal_idx]
        optimal_thresh = thresholds[optimal_idx]

        ax.plot(fpr, tpr, color=color, linewidth=2.5,
                label=f'{extractor} (AUC={auc:.4f} [{ci_lower:.3f}-{ci_upper:.3f}])')

        # Mark optimal point
        ax.scatter([optimal_fpr], [optimal_tpr], color=color, s=150, marker='o',
                   edgecolors='black', linewidth=2, zorder=10)
        ax.annotate(f'θ={optimal_thresh:.2f}', xy=(optimal_fpr, optimal_tpr),
                    xytext=(optimal_fpr + 0.05, optimal_tpr - 0.05), fontsize=9,
                    arrowprops=dict(arrowstyle='->', color=color))

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC=0.500)')

    # Reference lines
    ax.axhline(y=0.936, color='gray', linestyle=':', alpha=0.5)
    ax.text(0.02, 0.94, 'CLAM (0.936)', fontsize=9, color='gray')
    ax.axhline(y=0.970, color='lightblue', linestyle=':', alpha=0.5)
    ax.text(0.02, 0.975, 'UNI SOTA (0.970)', fontsize=9, color='steelblue')

    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    ax.set_title('ROC Curves with Optimal Operating Points (Test Set, n=130)',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_precision_recall_curves(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 15: Precision-Recall curves.
    """
    from sklearn.metrics import precision_recall_curve, average_precision_score

    fig, ax = plt.subplots(figsize=(10, 8))

    for extractor, y_prob in predictions.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        color = COLORS.get(extractor, 'gray')
        ax.plot(recall, precision, color=color, linewidth=2.5,
                label=f'{extractor} (AP={ap:.4f})')

    # Baseline
    baseline = y_true.sum() / len(y_true)
    ax.axhline(y=baseline, color='gray', linestyle='--', label=f'Baseline ({baseline:.3f})')

    ax.set_xlabel('Recall (Sensitivity)', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves (Test Set)', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left', fontsize=10)
    ax.set_xlim([0, 1.02])
    ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_calibration_curves(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 16: Calibration curves (reliability diagrams).
    """
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfect Calibration')

    for extractor, y_prob in predictions.items():
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
        brier = brier_score_loss(y_true, y_prob)
        color = COLORS.get(extractor, 'gray')
        ax.plot(prob_pred, prob_true, marker='o', linewidth=2, markersize=8,
                color=color, label=f'{extractor} (Brier={brier:.4f})')

    ax.set_xlabel('Mean Predicted Probability', fontsize=12)
    ax.set_ylabel('Fraction of Positives', fontsize=12)
    ax.set_title('Calibration Curves (Reliability Diagram)', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_fold_auc_heatmap(
    fold_results: Dict[str, List[List[float]]],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 17: Heatmap of AUCs across folds and seeds.

    Args:
        fold_results: {extractor: [[seed1_f1, seed2_f1, seed3_f1], [seed1_f2, ...], ...]}
    """
    n = len(fold_results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))

    if n == 1:
        axes = [axes]

    vmin, vmax = 0.85, 1.0

    for ax, (extractor, fold_data) in zip(axes, fold_results.items()):
        data = np.array(fold_data)  # [n_folds, n_seeds]

        color = COLORS.get(extractor, '#1976D2')
        cmap = LinearSegmentedColormap.from_list('custom', ['white', color])

        sns.heatmap(data, annot=True, fmt='.4f', cmap=cmap, ax=ax,
                    vmin=vmin, vmax=vmax, linewidths=1, linecolor='black',
                    xticklabels=[f'Seed {i+1}' for i in range(data.shape[1])],
                    yticklabels=[f'Fold {i+1}' for i in range(data.shape[0])],
                    annot_kws={'fontsize': 10})
        ax.set_title(f'{extractor}\nmean={data.mean():.4f}±{data.std():.4f}',
                     fontsize=12, fontweight='bold')

    plt.suptitle('AUC Distribution Across Folds and Seeds',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_extractor_comparison_bar_advanced(
    results: Dict[str, Dict[str, float]],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 18: Advanced bar chart with SOTA reference lines.
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    # Sort by AUC
    sorted_items = sorted(results.items(), key=lambda x: x[1]['mean_auc'], reverse=True)
    names = [item[0] for item in sorted_items]
    means = [item[1]['mean_auc'] for item in sorted_items]
    stds = [item[1].get('std_auc', 0) for item in sorted_items]

    colors = [COLORS.get(n, '#1976D2') for n in names]
    x = np.arange(len(names))

    bars = ax.bar(x, means, yerr=stds, capsize=8, color=colors,
                  edgecolor='black', linewidth=1.5, alpha=0.85)

    # Annotate values
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.008,
                f'{mean:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # SOTA reference lines
    sota_refs = [
        ('CLAM (2021)', 0.936, 'gray'),
        ('TransMIL (2021)', 0.930, 'lightgray'),
        ('ABMIL+UNI SOTA', 0.970, 'lightblue'),
    ]

    for name, auc, color in sota_refs:
        ax.axhline(y=auc, color=color, linestyle='--', linewidth=1.5, alpha=0.8)
        ax.text(len(names) - 0.5, auc + 0.003, name, fontsize=9, color=color, ha='right')

    ax.set_xticks(x)
    ax.set_xticklabels([n.replace('_', '\n') for n in names], fontsize=11)
    ax.set_ylabel('AUC-ROC', fontsize=12)
    ax.set_title('Feature Extractor Performance on Camelyon16\n(5-fold CV, 3 seeds per fold)',
                 fontsize=14, fontweight='bold')
    ax.set_ylim([0.75, 1.02])
    ax.grid(True, alpha=0.3, axis='y')

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#E64A19', edgecolor='black', label='Domain-specific (Ours)'),
        mpatches.Patch(facecolor='#1976D2', edgecolor='black', label='Foundation Model')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


# ---------------------------------------------------------------------------
# NOTEBOOK 3: ANALYSIS (Assets 19-30)
# ---------------------------------------------------------------------------

def plot_sota_benchmark_table(
    benchmark_df: pd.DataFrame,
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 19: SOTA benchmark table as figure.
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')

    # Prepare cell colors
    cell_colors = []
    for i, row in benchmark_df.iterrows():
        if 'This work' in str(row.get('Source', '')):
            cell_colors.append(['#C8E6C9'] * len(benchmark_df.columns))  # Light green
        elif i % 2 == 0:
            cell_colors.append(['#E3F2FD'] * len(benchmark_df.columns))
        else:
            cell_colors.append(['white'] * len(benchmark_df.columns))

    table = ax.table(
        cellText=benchmark_df.values,
        colLabels=benchmark_df.columns,
        cellColours=cell_colors,
        colColours=['#1976D2'] * len(benchmark_df.columns),
        loc='center',
        cellLoc='center'
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Bold headers and best AUC
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(fontweight='bold', color='white')

    ax.set_title('Camelyon16 Slide-Level Classification Benchmark',
                 fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_attention_distribution_grid(
    attention_data: Dict[str, Dict[str, np.ndarray]],
    slide_ids: List[str],
    labels: List[int],
    label_name: str,
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Assets 20-21: 3x3 grid of attention distributions.
    """
    extractors = list(attention_data.keys())
    n_slides = len(slide_ids)
    n_ext = len(extractors)

    fig, axes = plt.subplots(n_slides, n_ext, figsize=(5 * n_ext, 4 * n_slides))

    if n_slides == 1:
        axes = axes.reshape(1, -1)

    for i, slide_id in enumerate(slide_ids):
        for j, extractor in enumerate(extractors):
            ax = axes[i, j]

            if slide_id in attention_data[extractor]:
                att = np.array(attention_data[extractor][slide_id])
                color = COLORS.get(extractor, 'gray')

                ax.hist(att, bins=50, color=color, alpha=0.7, edgecolor='black')

                max_att = att.max()
                entropy = -np.sum(att * np.log(att + 1e-10))
                ax.set_title(f'{extractor}\nmax={max_att:.4f}, H={entropy:.2f}', fontsize=10)
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=12)
                ax.set_title(extractor, fontsize=10)

            if j == 0:
                ax.set_ylabel(f'{slide_id}', fontsize=10)
            ax.grid(True, alpha=0.3)

    plt.suptitle(f'Attention Distribution - {label_name} Slides',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_attention_entropy_comparison(
    entropy_data: pd.DataFrame,
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 22: Grouped box plot of attention entropy by label.

    Args:
        entropy_data: DataFrame with columns [extractor, slide_id, entropy, label]
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    extractors = entropy_data['extractor'].unique()
    n_ext = len(extractors)

    # Prepare data for grouped boxplot
    positions = []
    data_tumor = []
    data_normal = []

    for i, ext in enumerate(extractors):
        ext_data = entropy_data[entropy_data['extractor'] == ext]
        data_tumor.append(ext_data[ext_data['label'] == 1]['entropy'].values)
        data_normal.append(ext_data[ext_data['label'] == 0]['entropy'].values)
        positions.append(i)

    width = 0.35
    bp1 = ax.boxplot(data_tumor, positions=np.array(positions) - width/2, widths=width,
                     patch_artist=True, boxprops=dict(facecolor=COLORS['tumor'], alpha=0.7))
    bp2 = ax.boxplot(data_normal, positions=np.array(positions) + width/2, widths=width,
                     patch_artist=True, boxprops=dict(facecolor=COLORS['normal'], alpha=0.7))

    ax.set_xticks(positions)
    ax.set_xticklabels([e.replace('_', '\n') for e in extractors], fontsize=11)
    ax.set_ylabel('Attention Entropy', fontsize=12)
    ax.set_title('Attention Entropy by Slide Label\n(Lower = More Focused)',
                 fontsize=14, fontweight='bold')
    ax.legend([bp1['boxes'][0], bp2['boxes'][0]], ['Tumor', 'Normal'], loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_attention_concentration_curves(
    attention_data: Dict[str, Dict[str, np.ndarray]],
    labels_dict: Dict[str, int],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 23: Cumulative attention concentration curves.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    for extractor, slides in attention_data.items():
        color = COLORS.get(extractor, 'gray')

        # Aggregate by label
        for label, linestyle, label_name in [(1, '-', 'Tumor'), (0, '--', 'Normal')]:
            cumulative_curves = []

            for slide_id, att in slides.items():
                if labels_dict.get(slide_id, -1) == label:
                    att = np.array(att)
                    sorted_att = np.sort(att)[::-1]
                    cumsum = np.cumsum(sorted_att) / sorted_att.sum()
                    # Normalize to % of patches
                    x = np.linspace(0, 100, len(cumsum))
                    cumulative_curves.append(np.interp(np.arange(0, 101), x, cumsum * 100))

            if cumulative_curves:
                mean_curve = np.mean(cumulative_curves, axis=0)
                ax.plot(np.arange(0, 101), mean_curve, color=color, linestyle=linestyle,
                        linewidth=2, label=f'{extractor} - {label_name}')

    ax.set_xlabel('% of Patches (sorted by attention)', fontsize=12)
    ax.set_ylabel('% of Cumulative Attention', fontsize=12)
    ax.set_title('Attention Concentration Curves', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 100])
    ax.set_ylim([0, 100])

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_error_analysis_upset(
    errors: Dict[str, List[str]],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 24: UpSet-style plot for error overlap.

    Args:
        errors: {extractor: [list of misclassified slide_ids]}
    """
    from itertools import combinations

    fig, ax = plt.subplots(figsize=(12, 6))

    extractors = list(errors.keys())
    error_sets = {e: set(errors[e]) for e in extractors}

    # Calculate overlaps
    overlap_data = []

    # Single extractor only
    for ext in extractors:
        only_this = error_sets[ext].copy()
        for other in extractors:
            if other != ext:
                only_this -= error_sets[other]
        overlap_data.append((f'{ext} only', len(only_this)))

    # Pairwise
    for e1, e2 in combinations(extractors, 2):
        intersection = error_sets[e1] & error_sets[e2]
        only_pair = intersection.copy()
        for other in extractors:
            if other not in [e1, e2]:
                only_pair -= error_sets[other]
        if len(only_pair) > 0:
            overlap_data.append((f'{e1} ∩ {e2}', len(only_pair)))

    # All three
    if len(extractors) >= 3:
        all_three = set.intersection(*error_sets.values())
        if len(all_three) > 0:
            overlap_data.append(('All models', len(all_three)))

    # Sort and plot
    overlap_data.sort(key=lambda x: x[1], reverse=True)
    labels, counts = zip(*overlap_data) if overlap_data else ([], [])

    y_pos = np.arange(len(labels))
    colors = ['#E64A19' if 'convnext' in l.lower() else '#1976D2' for l in labels]

    bars = ax.barh(y_pos, counts, color=colors, edgecolor='black', alpha=0.8)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                str(count), va='center', fontsize=11, fontweight='bold')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel('Number of Errors', fontsize=12)
    ax.set_title('Error Overlap Analysis', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    ax.invert_yaxis()

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_error_analysis_matrix(
    predictions: Dict[str, Dict[str, Tuple[int, int]]],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 25: Binary error matrix heatmap.

    Args:
        predictions: {extractor: {slide_id: (y_true, y_pred)}}
    """
    extractors = list(predictions.keys())

    # Get all slide IDs
    all_slides = set()
    for ext_preds in predictions.values():
        all_slides.update(ext_preds.keys())

    # Build error matrix
    slide_ids = sorted(all_slides)
    error_matrix = np.zeros((len(slide_ids), len(extractors)))
    labels = []

    for i, slide_id in enumerate(slide_ids):
        for j, ext in enumerate(extractors):
            if slide_id in predictions[ext]:
                y_true, y_pred = predictions[ext][slide_id]
                error_matrix[i, j] = 1 if y_true == y_pred else 0
                if j == 0:
                    labels.append(y_true)

    # Sort: errors first
    error_counts = (1 - error_matrix).sum(axis=1)
    sorted_idx = np.argsort(-error_counts)
    error_matrix = error_matrix[sorted_idx]
    slide_ids = [slide_ids[i] for i in sorted_idx]
    labels = [labels[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(8, 12))

    cmap = LinearSegmentedColormap.from_list('correct', ['#FFCDD2', '#C8E6C9'])

    im = ax.imshow(error_matrix, cmap=cmap, aspect='auto')

    ax.set_xticks(range(len(extractors)))
    ax.set_xticklabels(extractors, fontsize=11)

    # Show subset of slides
    n_show = min(50, len(slide_ids))
    step = max(1, len(slide_ids) // n_show)
    ax.set_yticks(range(0, len(slide_ids), step))
    ax.set_yticklabels([f'{slide_ids[i]}' for i in range(0, len(slide_ids), step)], fontsize=8)

    # Error counts at bottom
    error_counts_ext = (1 - error_matrix).sum(axis=0).astype(int)
    for i, count in enumerate(error_counts_ext):
        ax.text(i, len(slide_ids) + 1, f'{count} errors', ha='center', fontsize=10, fontweight='bold')

    ax.set_xlabel('Extractor', fontsize=12)
    ax.set_ylabel('Slide ID', fontsize=12)
    ax.set_title('Error Analysis Matrix\n(Green = Correct, Red = Error)',
                 fontsize=14, fontweight='bold')

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_prediction_correlation_scatter(
    predictions: Dict[str, np.ndarray],
    y_true: np.ndarray,
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 26: Scatter plots of prediction correlations.
    """
    extractors = list(predictions.keys())
    if len(extractors) < 2:
        return None

    n_plots = len(extractors) - 1
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))

    if n_plots == 1:
        axes = [axes]

    ref = extractors[0]

    for ax, ext in zip(axes, extractors[1:]):
        x = predictions[ref]
        y = predictions[ext]

        # Color by true label
        for label, color, name in [(1, COLORS['tumor'], 'Tumor'), (0, COLORS['normal'], 'Normal')]:
            mask = y_true == label
            ax.scatter(x[mask], y[mask], c=color, label=name, alpha=0.6, s=60, edgecolors='white')

        # Diagonal and threshold lines
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='y=x')
        ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5)
        ax.axvline(0.5, color='gray', linestyle=':', alpha=0.5)

        # Correlation
        corr = np.corrcoef(x, y)[0, 1]
        ax.text(0.05, 0.95, f'r = {corr:.3f}', transform=ax.transAxes, fontsize=11,
                verticalalignment='top', fontweight='bold')

        ax.set_xlabel(f'{ref} Probability', fontsize=11)
        ax.set_ylabel(f'{ext} Probability', fontsize=11)
        ax.set_title(f'Prediction Correlation: {ref} vs {ext}', fontsize=12, fontweight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([-0.05, 1.05])
        ax.set_ylim([-0.05, 1.05])

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_auc_vs_params_scatter(
    models_data: Dict[str, Dict[str, Any]],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 27: AUC vs model parameters scatter plot.

    Args:
        models_data: {model_name: {'params': int, 'auc': float, 'data': str, 'ours': bool}}
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    for name, info in models_data.items():
        params = info['params']
        auc = info['auc']
        is_ours = info.get('ours', False)

        color = COLORS['convnext_pcam'] if is_ours else COLORS['uni']
        marker = '*' if is_ours else 'o'
        size = 200 if is_ours else 100

        ax.scatter(params, auc, c=color, s=size, marker=marker, edgecolors='black',
                   linewidth=1.5, zorder=10 if is_ours else 5)

        # Annotate
        offset = (0.1, 0.005) if not is_ours else (0.1, -0.015)
        ax.annotate(name, xy=(params, auc), xytext=(params * 1.2, auc + offset[1]),
                    fontsize=9, ha='left')

    ax.set_xscale('log')
    ax.set_xlabel('Model Parameters (log scale)', fontsize=12)
    ax.set_ylabel('AUC on Camelyon16', fontsize=12)
    ax.set_title('AUC vs Model Size: Efficiency Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.8, 1.02])

    # Legend
    legend_elements = [
        plt.scatter([], [], c=COLORS['convnext_pcam'], s=200, marker='*', label='Ours'),
        plt.scatter([], [], c=COLORS['uni'], s=100, marker='o', label='Other Methods')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_radar_chart_metrics(
    metrics: Dict[str, Dict[str, float]],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 28: Radar/spider chart of multiple metrics.

    Args:
        metrics: {extractor: {'AUC': float, 'F1': float, 'Precision': float, 'Recall': float, 'Specificity': float}}
    """
    categories = ['AUC', 'F1', 'Precision', 'Recall', 'Specificity']
    n_cats = len(categories)

    angles = np.linspace(0, 2 * np.pi, n_cats, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

    for extractor, m in metrics.items():
        values = [m.get(cat, 0) for cat in categories]
        values += values[:1]  # Close the polygon

        color = COLORS.get(extractor, 'gray')
        ax.plot(angles, values, 'o-', linewidth=2, color=color, label=extractor)
        ax.fill(angles, values, alpha=0.15, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim([0.5, 1.0])
    ax.set_title('Multi-Metric Performance Comparison', fontsize=14, fontweight='bold', y=1.08)
    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0), fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_delong_pvalue_matrix(
    pvalues: Dict[Tuple[str, str], float],
    extractors: List[str],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 29: DeLong p-value triangular heatmap.

    Args:
        pvalues: {(ext1, ext2): p_value}
    """
    n = len(extractors)
    matrix = np.full((n, n), np.nan)

    for i, ext1 in enumerate(extractors):
        for j, ext2 in enumerate(extractors):
            if i > j:
                key = (ext1, ext2) if (ext1, ext2) in pvalues else (ext2, ext1)
                if key in pvalues:
                    matrix[i, j] = pvalues[key]

    fig, ax = plt.subplots(figsize=(8, 8))

    # Custom colormap: green for significant, red for not significant
    cmap = LinearSegmentedColormap.from_list('pval', ['#C8E6C9', '#FFCDD2'])

    # Mask upper triangle
    mask = np.triu(np.ones_like(matrix, dtype=bool))

    sns.heatmap(matrix, mask=mask, annot=True, fmt='.4f', cmap=cmap,
                xticklabels=extractors, yticklabels=extractors, ax=ax,
                vmin=0, vmax=0.1, linewidths=1, linecolor='black',
                annot_kws={'fontsize': 12, 'fontweight': 'bold'},
                cbar_kws={'label': 'p-value'})

    ax.set_title('DeLong Test P-Values\n(Green: p<0.05, Red: p≥0.05)',
                 fontsize=14, fontweight='bold')

    plt.tight_layout()

    if output_path:
        save_figure(fig, output_path)

    return fig


def plot_pipeline_summary(
    results_summary: Dict[str, float],
    key_findings: List[str],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Asset 30: Pipeline summary infographic.
    """
    fig = plt.figure(figsize=(16, 10))

    # Top: Pipeline diagram (60% height)
    ax_pipeline = fig.add_axes([0.05, 0.45, 0.9, 0.5])
    ax_pipeline.axis('off')
    ax_pipeline.set_xlim([0, 10])
    ax_pipeline.set_ylim([0, 5])

    # Draw pipeline boxes
    boxes = [
        (0.5, 2, 'WSI\n399 slides', '#E3F2FD'),
        (2.5, 2, 'Patches\n~10K/slide', '#E8F5E9'),
        (4.5, 2, 'Extractors\nUNI/CONCH/\nConvNeXt', '#FFF3E0'),
        (6.5, 2, 'ABMIL\nAggregation', '#F3E5F5'),
        (8.5, 2, 'Prediction\nTumor/Normal', '#FFEBEE'),
    ]

    for x, y, text, color in boxes:
        rect = mpatches.FancyBboxPatch((x, y), 1.5, 1.5, boxstyle='round,pad=0.1',
                                        facecolor=color, edgecolor='black', linewidth=2)
        ax_pipeline.add_patch(rect)
        ax_pipeline.text(x + 0.75, y + 0.75, text, ha='center', va='center',
                        fontsize=10, fontweight='bold')

    # Arrows
    for i in range(len(boxes) - 1):
        ax_pipeline.annotate('', xy=(boxes[i+1][0], boxes[i][1] + 0.75),
                            xytext=(boxes[i][0] + 1.5, boxes[i][1] + 0.75),
                            arrowprops=dict(arrowstyle='->', color='black', lw=2))

    ax_pipeline.set_title('CAMELYON16 Multi-Extractor MIL Pipeline',
                         fontsize=16, fontweight='bold', y=0.95)

    # Bottom left: Results bar chart (40% width, 35% height)
    ax_results = fig.add_axes([0.08, 0.08, 0.4, 0.3])

    names = list(results_summary.keys())
    values = list(results_summary.values())
    colors = [COLORS.get(n, '#1976D2') for n in names]

    bars = ax_results.bar(names, values, color=colors, edgecolor='black')
    for bar, val in zip(bars, values):
        ax_results.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{val:.4f}', ha='center', fontsize=10, fontweight='bold')

    ax_results.set_ylabel('Test AUC', fontsize=11)
    ax_results.set_title('Results Summary', fontsize=12, fontweight='bold')
    ax_results.set_ylim([0.8, 1.0])
    ax_results.axhline(0.936, color='gray', linestyle='--', alpha=0.7)
    ax_results.grid(True, alpha=0.3, axis='y')

    # Bottom right: Key findings (50% width, 35% height)
    ax_findings = fig.add_axes([0.55, 0.08, 0.4, 0.3])
    ax_findings.axis('off')

    findings_text = "Key Findings:\n" + "\n".join([f"• {f}" for f in key_findings])
    ax_findings.text(0, 1, findings_text, transform=ax_findings.transAxes,
                    fontsize=11, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='#E8F5E9', alpha=0.8))

    if output_path:
        save_figure(fig, output_path)

    return fig


# =============================================================================
# TEST
# =============================================================================

if __name__ == '__main__':
    print("Testing Kaggle utilities...")

    set_seed(42)
    print("[OK] Seed set")

    device = get_device()
    print(f"[OK] Device: {device}")

    # Test labels
    labels_df = create_camelyon16_labels()
    print(f"[OK] Labels: {len(labels_df)} total, "
          f"{len(labels_df[labels_df['split'] == 'train'])} train, "
          f"{len(labels_df[labels_df['split'] == 'test'])} test")

    # Test ABMIL
    model = ABMIL(embed_dim=768, hidden_dim=256)
    test_bag = torch.randn(1000, 768)
    output = model(test_bag, return_attention=True)
    print(f"[OK] ABMIL: logits={output['logits'].shape}, attention={output['attention'].shape}")

    # Test DeLong
    y_true = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1, 0])
    y_pred_1 = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 0.6, 0.25, 0.75, 0.35])
    y_pred_2 = np.array([0.15, 0.25, 0.35, 0.65, 0.75, 0.85, 0.55, 0.3, 0.7, 0.4])
    result = delong_test(y_true, y_pred_1, y_pred_2)
    print(f"[OK] DeLong: AUC1={result['auc_1']:.4f}, AUC2={result['auc_2']:.4f}, "
          f"cov={result['covariance']:.6f}, p={result['p_value']:.4f}")

    print("\n[OK] All utilities working!")
