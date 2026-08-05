"""
Histopathologic Cancer Detection — Evaluation Script
Author: Hakim DJAALAL

Usage:
    python evaluate.py --model-path models/best_model.pth --data-path /path/to/data --tta
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    accuracy_score, f1_score, roc_auc_score, brier_score_loss
)
from sklearn.calibration import calibration_curve
from sklearn.manifold import TSNE

from config import seed_everything, setup_dirs
from model import CancerClassifier
from datasets import build_dataloaders, TTADataset, get_tta_transforms


def get_args_parser():
    parser = argparse.ArgumentParser('Cancer Detection evaluation', add_help=False)
    parser.add_argument('--model-path', required=True, type=str, help='Path to model checkpoint')
    parser.add_argument('--data-path', required=True, type=str, help='Path to dataset root')
    parser.add_argument('--output-dir', default='outputs', type=str)
    parser.add_argument('--batch-size', default=64, type=int)
    parser.add_argument('--num-workers', default=4, type=int)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--tta', action='store_true', help='Enable Test Time Augmentation')
    parser.add_argument('--tsne-samples', default=5000, type=int, help='Number of samples for t-SNE')
    return parser


def run_predictions(model, val_loader, device):
    """Run predictions with feature extraction via hooks."""
    all_preds, all_labels, all_probs = [], [], []
    features_list = []

    def hook_fn(module, input, output):
        features_list.append(input[0].detach().cpu().numpy())

    handle = model.head.register_forward_hook(hook_fn)

    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Predicting"):
            images = images.to(device)
            with torch.cuda.amp.autocast():
                outputs = model(images).squeeze(1)
            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    handle.remove()
    all_features = np.concatenate(features_list)

    return np.array(all_probs), np.array(all_preds), np.array(all_labels), all_features


def run_tta(model, val_df, train_dir, device, batch_size=32, num_workers=4):
    """Run Test Time Augmentation."""
    tta_transforms = get_tta_transforms()
    tta_dataset = TTADataset(val_df, train_dir, tta_transforms)
    tta_loader = torch.utils.data.DataLoader(
        tta_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    tta_probs, tta_labels = [], []

    model.eval()
    with torch.no_grad():
        for images_batch, labels in tqdm(tta_loader, desc="TTA Inference"):
            batch_size_cur, n_tta = images_batch.shape[:2]
            batch_probs = []
            for tta_idx in range(n_tta):
                imgs = images_batch[:, tta_idx].to(device)
                with torch.cuda.amp.autocast():
                    outputs = model(imgs).squeeze(1)
                probs = torch.sigmoid(outputs).cpu().numpy()
                batch_probs.append(probs)
            avg_probs = np.mean(batch_probs, axis=0)
            tta_probs.extend(avg_probs)
            tta_labels.extend(labels.numpy())

    return np.array(tta_probs), np.array(tta_labels)


def plot_confusion_matrix(labels, preds, accuracy, output_dir):
    cm = confusion_matrix(labels, preds)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Non-Cancer', 'Cancer'], yticklabels=['Non-Cancer', 'Cancer'],
                annot_kws={'size': 16, 'weight': 'bold'})
    axes[0].set_xlabel('Predicted', fontsize=12)
    axes[0].set_ylabel('Actual', fontsize=12)
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')

    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Blues', ax=axes[1],
                xticklabels=['Non-Cancer', 'Cancer'], yticklabels=['Non-Cancer', 'Cancer'],
                annot_kws={'size': 14, 'weight': 'bold'})
    axes[1].set_xlabel('Predicted', fontsize=12)
    axes[1].set_ylabel('Actual', fontsize=12)
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')

    plt.suptitle(f'Confusion Matrix | Accuracy: {accuracy:.4f}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/figures/evaluation/01_confusion_matrix.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("[OK] Saved: 01_confusion_matrix.png")


def plot_roc_curve(labels, probs, output_dir):
    fpr, tpr, thresholds_roc = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)

    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_threshold = thresholds_roc[best_idx]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc:.4f})')
    axes[0].plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random')
    axes[0].scatter(fpr[best_idx], tpr[best_idx], color='green', s=100, zorder=5,
                    label=f'Optimal (thresh={best_threshold:.3f})')
    axes[0].fill_between(fpr, tpr, alpha=0.3)
    axes[0].set_xlabel('False Positive Rate', fontsize=12)
    axes[0].set_ylabel('True Positive Rate', fontsize=12)
    axes[0].set_title('ROC Curve', fontsize=14, fontweight='bold')
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(fpr, tpr, 'b-', linewidth=2)
    axes[1].set_xlim([0, 0.05])
    axes[1].set_ylim([0.95, 1.0])
    axes[1].set_xlabel('FPR', fontsize=12)
    axes[1].set_ylabel('TPR', fontsize=12)
    axes[1].set_title('ROC Curve (Zoomed)', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f'ROC Analysis | AUC = {roc_auc:.4f}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/figures/evaluation/02_roc_curve.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("[OK] Saved: 02_roc_curve.png")


def plot_pr_curve(labels, probs, output_dir):
    precision, recall, _ = precision_recall_curve(labels, probs)
    ap_score = average_precision_score(labels, probs)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, 'b-', linewidth=2, label=f'PR Curve (AP = {ap_score:.4f})')
    ax.fill_between(recall, precision, alpha=0.3)
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/figures/evaluation/03_precision_recall_curve.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("[OK] Saved: 03_precision_recall_curve.png")


def plot_calibration(labels, probs, brier, output_dir):
    prob_true, prob_pred = calibration_curve(labels, probs, n_bins=10, strategy='uniform')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
    axes[0].plot(prob_pred, prob_true, 'b-o', linewidth=2, markersize=8, label=f'Model (Brier={brier:.4f})')
    axes[0].fill_between(prob_pred, prob_true, prob_pred, alpha=0.3)
    axes[0].set_xlabel('Mean Predicted Probability', fontsize=12)
    axes[0].set_ylabel('Fraction of Positives', fontsize=12)
    axes[0].set_title('Calibration Curve', fontsize=14, fontweight='bold')
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(probs[labels == 0], bins=50, alpha=0.6, label='Non-Cancer', color='#2ecc71')
    axes[1].hist(probs[labels == 1], bins=50, alpha=0.6, label='Cancer', color='#e74c3c')
    axes[1].set_xlabel('Predicted Probability', fontsize=12)
    axes[1].set_ylabel('Count', fontsize=12)
    axes[1].set_title('Prediction Distribution', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f'Model Calibration | Brier Score: {brier:.4f}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/figures/evaluation/04_calibration_curve.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("[OK] Saved: 04_calibration_curve.png")


def plot_tsne(features, labels, probs, n_samples, output_dir):
    indices = np.random.choice(len(features), min(n_samples, len(features)), replace=False)
    features_sample = features[indices]
    labels_sample = labels[indices]
    probs_sample = probs[indices]

    print(f"   Running t-SNE on {len(features_sample):,} samples...")

    # 2D
    tsne_2d = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    features_2d = tsne_2d.fit_transform(features_sample)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].scatter(features_2d[labels_sample == 0, 0], features_2d[labels_sample == 0, 1],
                    c='#2ecc71', alpha=0.5, s=10, label='Non-Cancer')
    axes[0].scatter(features_2d[labels_sample == 1, 0], features_2d[labels_sample == 1, 1],
                    c='#e74c3c', alpha=0.5, s=10, label='Cancer')
    axes[0].set_xlabel('t-SNE 1', fontsize=12)
    axes[0].set_ylabel('t-SNE 2', fontsize=12)
    axes[0].set_title('t-SNE 2D - By True Class', fontsize=14, fontweight='bold')
    axes[0].legend()

    scatter = axes[1].scatter(features_2d[:, 0], features_2d[:, 1],
                              c=probs_sample, cmap='RdYlGn_r', alpha=0.6, s=10)
    axes[1].set_xlabel('t-SNE 1', fontsize=12)
    axes[1].set_ylabel('t-SNE 2', fontsize=12)
    axes[1].set_title('t-SNE 2D - By Confidence', fontsize=14, fontweight='bold')
    plt.colorbar(scatter, ax=axes[1], label='P(Cancer)')

    plt.suptitle('Feature Space Visualization (t-SNE 2D)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    os.makedirs(f'{output_dir}/figures_v2/embeddings', exist_ok=True)
    plt.savefig(f'{output_dir}/figures_v2/embeddings/01_tsne_2d.png', dpi=300,
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("[OK] Saved: 05_tsne_2d.png")

    # 3D interactive
    try:
        import plotly.express as px

        tsne_3d = TSNE(n_components=3, random_state=42, perplexity=30, n_iter=1000)
        features_3d = tsne_3d.fit_transform(features_sample)

        df_tsne = pd.DataFrame({
            'x': features_3d[:, 0], 'y': features_3d[:, 1], 'z': features_3d[:, 2],
            'label': ['Cancer' if l == 1 else 'Non-Cancer' for l in labels_sample],
            'probability': probs_sample
        })

        fig_3d = px.scatter_3d(
            df_tsne, x='x', y='y', z='z', color='label',
            color_discrete_map={'Non-Cancer': '#2ecc71', 'Cancer': '#e74c3c'},
            opacity=0.6, title='t-SNE 3D Feature Space'
        )
        fig_3d.update_traces(marker=dict(size=3))
        fig_3d.write_html(f'{output_dir}/figures/evaluation/06_tsne_3d.html')
        print("[OK] Saved: 06_tsne_3d.html")
    except ImportError:
        print("[SKIP] plotly not installed, skipping 3D t-SNE")


def main(args):
    seed_everything(args.seed)
    setup_dirs(args.output_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Data
    train_dir = os.path.join(args.data_path, 'train')
    labels_path = os.path.join(args.data_path, 'train_labels.csv')
    df = pd.read_csv(labels_path)
    _, val_df = train_test_split(df, test_size=0.2, random_state=args.seed, stratify=df['label'])

    _, val_loader, _, val_dataset = build_dataloaders(
        val_df, val_df, train_dir,  # train_df unused in eval
        batch_size=args.batch_size, num_workers=args.num_workers
    )

    # Model
    model = CancerClassifier(pretrained=False)
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    best_epoch = checkpoint.get('epoch', 'N/A')
    print(f"[OK] Loaded model: epoch {best_epoch}")

    # Predictions with feature extraction
    print("\n[1/7] Running predictions...")
    all_probs, all_preds, all_labels, all_features = run_predictions(model, val_loader, device)

    # TTA
    if args.tta:
        print("\n[2/7] Running TTA...")
        tta_probs, tta_labels = run_tta(model, val_df, train_dir, device)
        tta_preds = (tta_probs > 0.5).astype(int)

        auc_standard = roc_auc_score(all_labels, all_probs)
        auc_tta = roc_auc_score(tta_labels, tta_probs)
        print(f"   Standard AUC: {auc_standard:.4f} -> TTA AUC: {auc_tta:.4f}")

        final_probs, final_preds, final_labels = tta_probs, tta_preds, tta_labels
    else:
        final_probs, final_preds, final_labels = all_probs, all_preds, all_labels

    # Metrics
    print("\n[3/7] Computing metrics...")
    accuracy = accuracy_score(final_labels, final_preds)
    f1 = f1_score(final_labels, final_preds)
    auc_score = roc_auc_score(final_labels, final_probs)
    brier = brier_score_loss(final_labels, final_probs)

    cm = confusion_matrix(final_labels, final_preds)
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    print(f"\n{'=' * 50}")
    print(f"   Accuracy:     {accuracy:.4f}")
    print(f"   F1-Score:     {f1:.4f}")
    print(f"   AUC-ROC:      {auc_score:.4f}")
    print(f"   Brier Score:  {brier:.4f}")
    print(f"   Sensitivity:  {sensitivity:.4f}")
    print(f"   Specificity:  {specificity:.4f}")
    print(f"{'=' * 50}")

    # Plots
    print("\n[4/7] Confusion Matrix...")
    plot_confusion_matrix(final_labels, final_preds, accuracy, args.output_dir)

    print("[5/7] ROC Curve...")
    plot_roc_curve(final_labels, final_probs, args.output_dir)

    print("[5/7] PR Curve...")
    plot_pr_curve(final_labels, final_probs, args.output_dir)

    print("[6/7] Calibration...")
    plot_calibration(final_labels, final_probs, brier, args.output_dir)

    print("[7/7] t-SNE...")
    plot_tsne(all_features, all_labels, all_probs, args.tsne_samples, args.output_dir)

    print(f"\n{'=' * 50}")
    print("EVALUATION COMPLETE!")
    print(f"{'=' * 50}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Cancer Detection evaluation', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
