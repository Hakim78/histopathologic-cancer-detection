"""
Histopathologic Cancer Detection — Utilities
Author: Hakim DJAALAL
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt


def denormalize(tensor):
    """Denormalize an image tensor for display."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * std + mean
    return np.clip(img, 0, 1)


def apply_gradcam_heatmap(img, cam, alpha=0.5):
    """Apply Grad-CAM heatmap overlay on image."""
    cam_resized = cv2.resize(cam, (img.shape[1], img.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    result = alpha * heatmap + (1 - alpha) * img
    return np.clip(result, 0, 1), cam_resized


def compute_center_attention_ratio(cam, img_size=96, center_size=32):
    """
    Compute attention ratio in center vs periphery.
    PCam: the label depends ONLY on the center 32x32 region.
    """
    cam_resized = cv2.resize(cam, (img_size, img_size))

    margin = (img_size - center_size) // 2
    center_mask = np.zeros((img_size, img_size), dtype=bool)
    center_mask[margin:margin + center_size, margin:margin + center_size] = True

    center_attention = cam_resized[center_mask].mean()
    peripheral_attention = cam_resized[~center_mask].mean()

    ratio = center_attention / (peripheral_attention + 1e-8)

    return ratio, center_attention, peripheral_attention


def plot_training_curves(history, best_epoch, best_auc, best_acc, output_dir):
    """Plot training curves (loss, accuracy, AUC, LR)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    epochs_range = range(1, len(history['train_loss']) + 1)

    # Loss
    axes[0, 0].plot(epochs_range, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0, 0].plot(epochs_range, history['val_loss'], 'r-', label='Val', linewidth=2)
    axes[0, 0].axvline(x=best_epoch, color='g', linestyle='--', alpha=0.7, label=f'Best: {best_epoch}')
    axes[0, 0].set_title('Loss', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Accuracy
    axes[0, 1].plot(epochs_range, history['train_acc'], 'b-', label='Train', linewidth=2)
    axes[0, 1].plot(epochs_range, history['val_acc'], 'r-', label='Val', linewidth=2)
    axes[0, 1].axhline(y=best_acc, color='g', linestyle='--', alpha=0.7, label=f'Best: {best_acc:.4f}')
    axes[0, 1].set_title('Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # AUC
    axes[1, 0].plot(epochs_range, history['train_auc'], 'b-', label='Train', linewidth=2)
    axes[1, 0].plot(epochs_range, history['val_auc'], 'r-', label='Val', linewidth=2)
    axes[1, 0].axhline(y=best_auc, color='g', linestyle='--', alpha=0.7, label=f'Best: {best_auc:.4f}')
    axes[1, 0].set_title('AUC-ROC', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('AUC')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Learning Rate
    axes[1, 1].plot(epochs_range, history['lr'], 'g-', linewidth=2)
    axes[1, 1].set_title('Learning Rate (Cosine Annealing)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle(f'Training History | Best AUC: {best_auc:.4f} @ Epoch {best_epoch}',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/figures/training/01_training_curves.png',
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("[OK] Saved: 01_training_curves.png")


def plot_generalization_gap(history, output_dir):
    """Plot generalization gap (train loss vs val loss)."""
    epochs_range = range(1, len(history['train_loss']) + 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(history['train_loss'], history['val_loss'],
                         c=list(epochs_range), cmap='viridis', s=100, edgecolors='black')
    ax.plot([0, max(history['train_loss'])], [0, max(history['train_loss'])],
            'r--', label='Perfect generalization')
    ax.set_xlabel('Train Loss', fontsize=12)
    ax.set_ylabel('Val Loss', fontsize=12)
    ax.set_title('Generalization Gap', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter)
    cbar.set_label('Epoch')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/figures/training/02_generalization_gap.png',
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("[OK] Saved: 02_generalization_gap.png")
