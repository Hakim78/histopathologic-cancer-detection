"""
Histopathologic Cancer Detection — Configuration
Author: Hakim DJAALAL
"""

import os
import numpy as np
import torch


class Config:
    # Paths
    DATA_DIR = '/kaggle/input/histopathologic-cancer-detection'
    TRAIN_DIR = f'{DATA_DIR}/train'
    TEST_DIR = f'{DATA_DIR}/test'
    LABELS_PATH = f'{DATA_DIR}/train_labels.csv'
    OUTPUT_DIR = '/kaggle/working/outputs'

    # Model
    MODEL_NAME = 'convnext_tiny'
    NUM_CLASSES = 2
    IMG_SIZE = 96  # PCam = 96x96

    # Training
    BATCH_SIZE = 64
    EPOCHS = 50
    LR = 1e-4
    WEIGHT_DECAY = 1e-5
    PATIENCE = 10  # Early stopping

    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Seed
    SEED = 42

    # Colors
    COLOR_PALETTE = ['#2ecc71', '#e74c3c']  # Green, Red
    COLOR_POSITIVE = '#e74c3c'  # Red = Cancer
    COLOR_NEGATIVE = '#2ecc71'  # Green = Non-Cancer
    FIGURE_DPI = 150


def seed_everything(seed=42):
    """Set seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def setup_dirs(output_dir=None):
    """Create output directory structure."""
    base = output_dir or Config.OUTPUT_DIR
    for d in ['figures/eda', 'figures/augmentation', 'figures/training',
              'figures/evaluation', 'figures/gradcam', 'models', 'logs']:
        os.makedirs(os.path.join(base, d), exist_ok=True)
