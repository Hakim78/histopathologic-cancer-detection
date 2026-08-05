"""
Histopathologic Cancer Detection — Grad-CAM Analysis
Author: Hakim DJAALAL

Usage:
    python gradcam.py --model-path models/best_model.pth --data-path /path/to/data
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
import torch
import torch.nn.functional as F
from tqdm import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split

from config import seed_everything, setup_dirs
from model import CancerClassifier
from datasets import build_dataloaders
from utils import denormalize, apply_gradcam_heatmap, compute_center_attention_ratio


class GradCAM:
    """Grad-CAM with proper hook cleanup (no memory leak)."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.handles = []

        self.handles.append(
            target_layer.register_forward_hook(self._save_activation)
        )
        self.handles.append(
            target_layer.register_full_backward_hook(self._save_gradient)
        )

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        self.model.eval()

        output = self.model(input_tensor)
        self.model.zero_grad()

        target = output.squeeze()
        target.backward(retain_graph=True)

        gradients = self.gradients
        activations = self.activations

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.squeeze().cpu().numpy()

    def remove_hooks(self):
        """Remove hooks to avoid memory leak."""
        for handle in self.handles:
            handle.remove()
        self.handles = []
        print("[OK] Hooks removed")


def counterfactual_test(model, img_tensor, cam, device, threshold=0.5):
    """
    Mask high-attention regions and measure prediction change.
    If prediction drops, the model genuinely relies on those features.
    """
    model.eval()
    with torch.no_grad():
        original_prob = torch.sigmoid(model(img_tensor)).item()

    cam_resized = cv2.resize(cam, (96, 96))
    mask = cam_resized > threshold

    img_masked = img_tensor.clone()
    mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float().to(device)
    mask_tensor = mask_tensor.expand_as(img_masked)

    gray_value = 0.0  # After normalization, 0 = mean gray
    img_masked = img_masked * (1 - mask_tensor) + gray_value * mask_tensor

    with torch.no_grad():
        masked_prob = torch.sigmoid(model(img_masked)).item()

    prob_change = original_prob - masked_prob
    return original_prob, masked_prob, prob_change, mask


def get_args_parser():
    parser = argparse.ArgumentParser('Grad-CAM analysis', add_help=False)
    parser.add_argument('--model-path', required=True, type=str)
    parser.add_argument('--data-path', required=True, type=str)
    parser.add_argument('--output-dir', default='outputs', type=str)
    parser.add_argument('--batch-size', default=64, type=int)
    parser.add_argument('--num-workers', default=4, type=int)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--n-samples', default=100, type=int, help='Samples per class for center analysis')
    return parser


def main(args):
    seed_everything(args.seed)
    setup_dirs(args.output_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Data
    train_dir = os.path.join(args.data_path, 'train')
    labels_path = os.path.join(args.data_path, 'train_labels.csv')
    df = pd.read_csv(labels_path)
    # Split v2 : 70/15/15 stratifie, seed 42 (identique a build_notebook.py:103-110).
    # Les exemples Grad-CAM sont pris dans le TEST VERROUILLE, jamais vu a l'entrainement.
    # (v1 utilisait un simple 80/20 : reutiliser ce split avec les poids v2 ferait tomber
    #  les exemples dans le train du run v2.)
    trainval_df, val_df = train_test_split(
        df, test_size=0.15, random_state=42, stratify=df['label'])

    _, val_loader, _, val_dataset = build_dataloaders(
        val_df, val_df, train_dir,
        batch_size=args.batch_size, num_workers=args.num_workers
    )

    # Model
    model = CancerClassifier(pretrained=False)
    # Deux formats coexistent :
    #  - v1 (main.py)  : dict {'model_state_dict', 'optimizer_state_dict', 'history', ...}
    #  - v2 (build_notebook.py:392) : state_dict NU, sauve via torch.save(model.state_dict(), ...)
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    state = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    model = model.to(device)

    # Get predictions for selecting examples
    print("[1/7] Running predictions...")
    all_probs, all_preds, all_labels = [], [], []
    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Predicting"):
            images = images.to(device)
            with torch.cuda.amp.autocast():
                outputs = model(images).squeeze(1)
            probs = torch.sigmoid(outputs).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend((probs > 0.5).astype(int))
            all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Initialize Grad-CAM
    target_layer = model.backbone.stages[-1]
    gradcam = GradCAM(model, target_layer)

    # Select examples
    n_examples = 8
    tp_indices = np.where((all_preds == 1) & (all_labels == 1))[0]
    tn_indices = np.where((all_preds == 0) & (all_labels == 0))[0]
    fp_indices = np.where((all_preds == 1) & (all_labels == 0))[0]
    fn_indices = np.where((all_preds == 0) & (all_labels == 1))[0]

    tp_high = tp_indices[np.argsort(all_probs[tp_indices])[::-1][:n_examples]]
    tn_high = tn_indices[np.argsort(all_probs[tn_indices])[:n_examples]]
    fp_examples = fp_indices[np.argsort(all_probs[fp_indices])[::-1][:n_examples]] if len(fp_indices) > 0 else []
    fn_examples = fn_indices[np.argsort(all_probs[fn_indices])[:n_examples]] if len(fn_indices) > 0 else []

    # --- Center Attention Analysis ---
    print("\n[3/7] Center attention analysis...")
    center_ratios_cancer, center_ratios_non_cancer = [], []
    sample_size = min(args.n_samples, len(tp_indices), len(tn_indices))

    for idx in tqdm(tp_indices[:sample_size], desc="Cancer"):
        img_tensor, _ = val_dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        cam = gradcam.generate(img_tensor)
        ratio, _, _ = compute_center_attention_ratio(cam)
        center_ratios_cancer.append(ratio)

    for idx in tqdm(tn_indices[:sample_size], desc="Non-Cancer"):
        img_tensor, _ = val_dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        cam = gradcam.generate(img_tensor)
        ratio, _, _ = compute_center_attention_ratio(cam)
        center_ratios_non_cancer.append(ratio)

    avg_ratio_cancer = np.mean(center_ratios_cancer)
    avg_ratio_non_cancer = np.mean(center_ratios_non_cancer)

    print(f"   Cancer center ratio: {avg_ratio_cancer:.2f}")
    print(f"   Non-Cancer center ratio: {avg_ratio_non_cancer:.2f}")

    # Plot center attention
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(center_ratios_cancer, bins=30, alpha=0.7, color='#e74c3c', label='Cancer', density=True)
    axes[0].hist(center_ratios_non_cancer, bins=30, alpha=0.7, color='#2ecc71', label='Non-Cancer', density=True)
    axes[0].axvline(x=1.0, color='black', linestyle='--', linewidth=2, label='Ratio = 1')
    axes[0].axvline(x=avg_ratio_cancer, color='#e74c3c', linestyle='-', linewidth=2, label=f'Cancer: {avg_ratio_cancer:.2f}')
    axes[0].axvline(x=avg_ratio_non_cancer, color='#2ecc71', linestyle='-', linewidth=2, label=f'Non-Cancer: {avg_ratio_non_cancer:.2f}')
    axes[0].set_xlabel('Center/Peripheral Attention Ratio')
    axes[0].set_ylabel('Density')
    axes[0].set_title('Attention Distribution', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    bars = axes[1].bar(['Cancer', 'Non-Cancer'], [avg_ratio_cancer, avg_ratio_non_cancer],
                        color=['#e74c3c', '#2ecc71'], edgecolor='black', linewidth=2)
    axes[1].axhline(y=1.0, color='black', linestyle='--', linewidth=2)
    axes[1].set_ylabel('Center/Peripheral Ratio')
    axes[1].set_title('Average Ratio by Class', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    for bar, ratio in zip(bars, [avg_ratio_cancer, avg_ratio_non_cancer]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                     f'{ratio:.2f}', ha='center', fontsize=14, fontweight='bold')

    plt.suptitle('PCam: Does the Model Focus on Center? (32x32 diagnostic region)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{args.output_dir}/figures/gradcam/01_center_attention_analysis.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("[OK] Saved: 01_center_attention_analysis.png")

    # --- Counterfactual Analysis ---
    print("\n[4/7] Counterfactual analysis...")
    counterfactual_results = []
    for idx in tp_high[:10]:
        img_tensor, _ = val_dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        cam = gradcam.generate(img_tensor)
        orig, masked, change, _ = counterfactual_test(model, img_tensor, cam, device)
        counterfactual_results.append({'idx': idx, 'original_prob': orig, 'masked_prob': masked, 'prob_change': change})

    avg_change = np.mean([r['prob_change'] for r in counterfactual_results])
    print(f"   Avg probability drop: {avg_change:.4f}")

    fig, axes = plt.subplots(3, 6, figsize=(20, 10))
    for i, result in enumerate(counterfactual_results[:6]):
        idx = result['idx']
        img_tensor, _ = val_dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        cam = gradcam.generate(img_tensor)
        orig_prob, masked_prob, prob_change, mask = counterfactual_test(model, img_tensor, cam, device)
        img_np = denormalize(img_tensor.squeeze())
        overlay, _ = apply_gradcam_heatmap(img_np, cam, alpha=0.4)
        cam_resized = cv2.resize(cam, (96, 96))
        img_masked = img_np.copy()
        img_masked[cam_resized > 0.5] = 0.5

        axes[0, i].imshow(img_np)
        axes[0, i].set_title(f'Original\nP={orig_prob:.3f}', fontsize=10, fontweight='bold')
        axes[0, i].axis('off')
        axes[1, i].imshow(overlay)
        axes[1, i].set_title('Grad-CAM', fontsize=10)
        axes[1, i].axis('off')
        color = 'green' if prob_change > 0.1 else 'orange'
        axes[2, i].imshow(img_masked)
        axes[2, i].set_title(f'Masked\nP={masked_prob:.3f} (d={prob_change:.3f})', fontsize=10, color=color, fontweight='bold')
        axes[2, i].axis('off')

    plt.suptitle(f'Counterfactual: Avg Drop = {avg_change:.4f}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{args.output_dir}/figures/gradcam/02_counterfactual_analysis.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("[OK] Saved: 02_counterfactual_analysis.png")

    # --- Grad-CAM with center region ---
    print("\n[5/7] Grad-CAM with center region...")
    fig, axes = plt.subplots(2, 8, figsize=(24, 6))
    for i, idx in enumerate(tp_high[:8]):
        img_tensor, _ = val_dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        cam = gradcam.generate(img_tensor)
        img_np = denormalize(img_tensor.squeeze())
        overlay, _ = apply_gradcam_heatmap(img_np, cam, alpha=0.4)
        ratio, _, _ = compute_center_attention_ratio(cam)

        axes[0, i].imshow(img_np)
        rect = patches.Rectangle((32, 32), 32, 32, linewidth=2, edgecolor='yellow', facecolor='none', linestyle='--')
        axes[0, i].add_patch(rect)
        axes[0, i].set_title(f'P={all_probs[idx]:.3f}', fontsize=10)
        axes[0, i].axis('off')

        axes[1, i].imshow(overlay)
        rect2 = patches.Rectangle((32, 32), 32, 32, linewidth=2, edgecolor='yellow', facecolor='none', linestyle='--')
        axes[1, i].add_patch(rect2)
        color = 'green' if ratio > 1 else 'red'
        axes[1, i].set_title(f'Ratio: {ratio:.2f}', fontsize=10, color=color, fontweight='bold')
        axes[1, i].axis('off')

    plt.suptitle('Grad-CAM: Cancer Detection with 32x32 Diagnostic Region', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{args.output_dir}/figures/gradcam/03_gradcam_with_center.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("[OK] Saved: 03_gradcam_with_center.png")

    # --- Cancer vs Non-Cancer comparison ---
    print("\n[6/7] Cancer vs Non-Cancer comparison...")
    fig, axes = plt.subplots(2, 8, figsize=(24, 6))
    for i, idx in enumerate(tp_high[:8]):
        img_tensor, _ = val_dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        cam = gradcam.generate(img_tensor)
        img_np = denormalize(img_tensor.squeeze())
        overlay, _ = apply_gradcam_heatmap(img_np, cam, alpha=0.4)
        axes[0, i].imshow(overlay)
        axes[0, i].set_title(f'P={all_probs[idx]:.3f}', fontsize=10, color='red', fontweight='bold')
        axes[0, i].axis('off')

    for i, idx in enumerate(tn_high[:8]):
        img_tensor, _ = val_dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        cam = gradcam.generate(img_tensor)
        img_np = denormalize(img_tensor.squeeze())
        overlay, _ = apply_gradcam_heatmap(img_np, cam, alpha=0.4)
        axes[1, i].imshow(overlay)
        axes[1, i].set_title(f'P={all_probs[idx]:.3f}', fontsize=10, color='green', fontweight='bold')
        axes[1, i].axis('off')

    axes[0, 0].set_ylabel('CANCER', fontsize=14, fontweight='bold', color='red')
    axes[1, 0].set_ylabel('NON-CANCER', fontsize=14, fontweight='bold', color='green')
    plt.suptitle('Grad-CAM: Cancer vs Non-Cancer', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{args.output_dir}/figures/gradcam/04_gradcam_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("[OK] Saved: 04_gradcam_comparison.png")

    # --- Error analysis ---
    print("\n[7/7] Error analysis...")
    fig, axes = plt.subplots(2, 6, figsize=(18, 6))
    for i, idx in enumerate(fp_examples[:6] if len(fp_examples) >= 6 else fp_examples):
        img_tensor, _ = val_dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        cam = gradcam.generate(img_tensor)
        img_np = denormalize(img_tensor.squeeze())
        overlay, _ = apply_gradcam_heatmap(img_np, cam, alpha=0.4)
        ratio, _, _ = compute_center_attention_ratio(cam)
        axes[0, i].imshow(overlay)
        axes[0, i].set_title(f'FP: P={all_probs[idx]:.3f}\nRatio={ratio:.2f}', fontsize=9, color='red', fontweight='bold')
        axes[0, i].axis('off')

    for i, idx in enumerate(fn_examples[:6] if len(fn_examples) >= 6 else fn_examples):
        img_tensor, _ = val_dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        cam = gradcam.generate(img_tensor)
        img_np = denormalize(img_tensor.squeeze())
        overlay, _ = apply_gradcam_heatmap(img_np, cam, alpha=0.4)
        ratio, _, _ = compute_center_attention_ratio(cam)
        axes[1, i].imshow(overlay)
        axes[1, i].set_title(f'FN: P={all_probs[idx]:.3f}\nRatio={ratio:.2f}', fontsize=9, color='orange', fontweight='bold')
        axes[1, i].axis('off')

    for ax in axes.flat:
        if not ax.images:
            ax.axis('off')

    axes[0, 0].set_ylabel('False Positives', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('False Negatives', fontsize=12, fontweight='bold')
    plt.suptitle('Grad-CAM: Error Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{args.output_dir}/figures/gradcam/05_gradcam_errors.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("[OK] Saved: 05_gradcam_errors.png")

    # Cleanup
    gradcam.remove_hooks()

    print(f"\n{'=' * 60}")
    print("GRAD-CAM ANALYSIS COMPLETE!")
    print(f"   Cancer center ratio: {avg_ratio_cancer:.2f}")
    print(f"   Non-Cancer center ratio: {avg_ratio_non_cancer:.2f}")
    print(f"   Counterfactual avg drop: {avg_change:.4f}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Grad-CAM analysis', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
