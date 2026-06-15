"""
MIL Training Script for Slide-Level Classification
===================================================

Trains Attention-Based MIL on pre-extracted patch embeddings for
slide-level cancer prediction.

Usage:
    python train_mil.py --features_dir ./features --labels_csv ./labels.csv

Author: Hakim DJAALAL
"""

import os
import argparse
import json
import h5py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    precision_score, recall_score, confusion_matrix
)
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from mil_model import build_mil_model, ABMIL


class SlideDataset(Dataset):
    """
    Dataset for MIL training with pre-extracted features.

    Each sample is a bag (slide) containing variable number of patch embeddings.
    """

    def __init__(
        self,
        features_dir: str,
        labels_df: pd.DataFrame,
        slide_id_col: str = 'slide_id',
        label_col: str = 'label',
        max_patches: Optional[int] = None
    ):
        """
        Args:
            features_dir: Directory containing .h5 feature files
            labels_df: DataFrame with slide_id and label columns
            slide_id_col: Name of slide ID column
            label_col: Name of label column
            max_patches: Maximum patches to sample (for memory management)
        """
        self.features_dir = Path(features_dir)
        self.max_patches = max_patches

        # Filter to slides that have both features and labels
        available_slides = set(f.stem for f in self.features_dir.glob('*.h5'))
        labels_df = labels_df[labels_df[slide_id_col].isin(available_slides)].copy()

        self.slide_ids = labels_df[slide_id_col].tolist()
        self.labels = labels_df[label_col].tolist()

        print(f"[SlideDataset] Loaded {len(self.slide_ids)} slides")
        print(f"  Positive: {sum(self.labels)} | Negative: {len(self.labels) - sum(self.labels)}")

    def __len__(self) -> int:
        return len(self.slide_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        slide_id = self.slide_ids[idx]
        label = self.labels[idx]

        # Load features
        h5_path = self.features_dir / f"{slide_id}.h5"
        with h5py.File(h5_path, 'r') as f:
            features = torch.from_numpy(f['features'][:]).float()

        # Optionally subsample patches
        if self.max_patches and len(features) > self.max_patches:
            indices = torch.randperm(len(features))[:self.max_patches]
            features = features[indices]

        return features, label, slide_id


def collate_fn(batch: List[Tuple[torch.Tensor, int, str]]) -> Tuple[List[torch.Tensor], torch.Tensor, List[str]]:
    """
    Custom collate function for variable-size bags.

    Returns:
        bags: List of [N_i, embed_dim] tensors
        labels: [batch_size] tensor
        slide_ids: List of slide IDs
    """
    bags = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.float32)
    slide_ids = [item[2] for item in batch]
    return bags, labels, slide_ids


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
    accumulation_steps: int = 1
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    optimizer.zero_grad()

    pbar = tqdm(dataloader, desc="Training")
    for batch_idx, (bags, labels, _) in enumerate(pbar):
        labels = labels.to(device)

        # Forward pass for each bag
        batch_logits = []
        for bag in bags:
            bag = bag.to(device)
            output = model(bag)
            batch_logits.append(output['logits'])

        logits = torch.stack(batch_logits).squeeze(-1)
        loss = criterion(logits, labels)

        # Backward pass with gradient accumulation
        loss = loss / accumulation_steps
        loss.backward()

        if (batch_idx + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * accumulation_steps

        # Track predictions
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_preds.extend(probs.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

        pbar.set_postfix({'loss': f'{loss.item() * accumulation_steps:.4f}'})

    # Compute metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    metrics = {
        'loss': total_loss / len(dataloader),
        'auc': roc_auc_score(all_labels, all_preds) if len(np.unique(all_labels)) > 1 else 0.5,
        'accuracy': accuracy_score(all_labels, (all_preds > 0.5).astype(int)),
    }

    return metrics


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: str
) -> Dict[str, float]:
    """Validate model."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_slide_ids = []

    for bags, labels, slide_ids in tqdm(dataloader, desc="Validating"):
        labels = labels.to(device)

        batch_logits = []
        for bag in bags:
            bag = bag.to(device)
            output = model(bag)
            batch_logits.append(output['logits'])

        logits = torch.stack(batch_logits).squeeze(-1)
        loss = criterion(logits, labels)

        total_loss += loss.item()

        probs = torch.sigmoid(logits).cpu().numpy()
        all_preds.extend(probs.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
        all_slide_ids.extend(slide_ids)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    pred_labels = (all_preds > 0.5).astype(int)

    # Compute comprehensive metrics
    metrics = {
        'loss': total_loss / len(dataloader),
        'auc': roc_auc_score(all_labels, all_preds) if len(np.unique(all_labels)) > 1 else 0.5,
        'accuracy': accuracy_score(all_labels, pred_labels),
        'f1': f1_score(all_labels, pred_labels),
        'precision': precision_score(all_labels, pred_labels, zero_division=0),
        'recall': recall_score(all_labels, pred_labels, zero_division=0),
    }

    # Confusion matrix
    cm = confusion_matrix(all_labels, pred_labels)
    if cm.shape == (2, 2):
        metrics['tn'], metrics['fp'], metrics['fn'], metrics['tp'] = cm.ravel()
        metrics['specificity'] = metrics['tn'] / (metrics['tn'] + metrics['fp']) if (metrics['tn'] + metrics['fp']) > 0 else 0

    return metrics


def train_mil(
    features_dir: str,
    labels_csv: str,
    output_dir: str,
    model_type: str = 'abmil',
    embed_dim: int = 768,
    epochs: int = 50,
    batch_size: int = 1,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    max_patches: Optional[int] = None,
    val_split: float = 0.2,
    seed: int = 42,
    device: str = 'cuda'
):
    """
    Main training function for MIL.

    Args:
        features_dir: Directory with .h5 feature files
        labels_csv: CSV file with slide_id and label columns
        output_dir: Directory to save checkpoints and logs
        model_type: Type of MIL model ('abmil', 'transmil', 'clam')
        embed_dim: Input embedding dimension
        epochs: Number of training epochs
        batch_size: Batch size (usually 1 for MIL due to variable bag sizes)
        lr: Learning rate
        weight_decay: Weight decay for optimizer
        max_patches: Maximum patches per slide (for memory)
        val_split: Validation split ratio
        seed: Random seed
        device: Device for training
    """
    # Set seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Load labels
    labels_df = pd.read_csv(labels_csv)
    print(f"\nLoaded labels from {labels_csv}")
    print(f"  Total slides: {len(labels_df)}")

    # Split into train/val
    train_df, val_df = train_test_split(
        labels_df, test_size=val_split, stratify=labels_df['label'], random_state=seed
    )

    print(f"  Train: {len(train_df)} | Val: {len(val_df)}")

    # Create datasets
    train_dataset = SlideDataset(features_dir, train_df, max_patches=max_patches)
    val_dataset = SlideDataset(features_dir, val_df, max_patches=max_patches)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )

    # Build model
    model = build_mil_model(model_type, embed_dim=embed_dim, n_classes=1)
    model.to(device)

    print(f"\nModel: {model_type.upper()}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training loop
    best_auc = 0
    history = {'train': [], 'val': []}

    print(f"\n{'='*60}")
    print(f"Starting training for {epochs} epochs")
    print(f"{'='*60}\n")

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("-" * 40)

        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        history['train'].append(train_metrics)

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)
        history['val'].append(val_metrics)

        # Step scheduler
        scheduler.step()

        # Print metrics
        print(f"  Train - Loss: {train_metrics['loss']:.4f} | AUC: {train_metrics['auc']:.4f} | Acc: {train_metrics['accuracy']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f} | AUC: {val_metrics['auc']:.4f} | Acc: {val_metrics['accuracy']:.4f}")
        print(f"          Sens: {val_metrics['recall']:.4f} | Spec: {val_metrics.get('specificity', 0):.4f} | F1: {val_metrics['f1']:.4f}")

        # Save best model
        if val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': best_auc,
                'val_metrics': val_metrics,
                'config': {
                    'model_type': model_type,
                    'embed_dim': embed_dim,
                    'lr': lr,
                }
            }
            torch.save(checkpoint, os.path.join(output_dir, f'best_model_{model_type}.pth'))
            print(f"  ★ New best model saved (AUC: {best_auc:.4f})")

    # Save final model and history
    torch.save(model.state_dict(), os.path.join(output_dir, f'final_model_{model_type}.pth'))

    with open(os.path.join(output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # Final summary
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}")
    print(f"  Best Val AUC: {best_auc:.4f}")
    print(f"  Model saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MIL model for slide-level classification")
    parser.add_argument("--features_dir", type=str, required=True,
                        help="Directory containing .h5 feature files")
    parser.add_argument("--labels_csv", type=str, required=True,
                        help="CSV file with slide_id and label columns")
    parser.add_argument("--output_dir", type=str, default="./mil_checkpoints",
                        help="Directory to save checkpoints")
    parser.add_argument("--model_type", type=str, default="abmil",
                        choices=["abmil", "transmil", "clam"],
                        help="Type of MIL model")
    parser.add_argument("--embed_dim", type=int, default=768,
                        help="Embedding dimension (768 for ConvNeXt-Tiny)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size (usually 1 for MIL)")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--max_patches", type=int, default=None,
                        help="Maximum patches per slide")
    parser.add_argument("--val_split", type=float, default=0.2,
                        help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for training")

    args = parser.parse_args()

    train_mil(
        features_dir=args.features_dir,
        labels_csv=args.labels_csv,
        output_dir=args.output_dir,
        model_type=args.model_type,
        embed_dim=args.embed_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_patches=args.max_patches,
        val_split=args.val_split,
        seed=args.seed,
        device=args.device
    )
