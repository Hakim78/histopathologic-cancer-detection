"""
Histopathologic Cancer Detection — Training Script
Author: Hakim DJAALAL

Usage:
    python main.py --data-path /path/to/data --epochs 50 --batch-size 64
    python main.py --data-path /path/to/data --resume models/best_model.pth --eval
"""

import argparse
import time
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from config import seed_everything, setup_dirs
from model import CancerClassifier, FocalLoss
from datasets import build_dataloaders
from engine import train_one_epoch, validate
from utils import plot_training_curves, plot_generalization_gap


def get_args_parser():
    parser = argparse.ArgumentParser('Cancer Detection training script', add_help=False)

    # Data
    parser.add_argument('--data-path', required=True, type=str, help='Path to dataset root')
    parser.add_argument('--output-dir', default='outputs', type=str, help='Output directory')

    # Model
    parser.add_argument('--model-name', default='convnext_tiny', type=str, help='timm backbone name')
    parser.add_argument('--dropout', default=0.3, type=float, help='Dropout rate')

    # Training
    parser.add_argument('--batch-size', default=64, type=int)
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--lr', default=1e-4, type=float, help='Learning rate')
    parser.add_argument('--weight-decay', default=1e-5, type=float)
    parser.add_argument('--patience', default=10, type=int, help='Early stopping patience')
    parser.add_argument('--num-workers', default=4, type=int)
    parser.add_argument('--seed', default=42, type=int)

    # Resume
    parser.add_argument('--resume', default='', type=str, help='Path to checkpoint')
    parser.add_argument('--start-epoch', default=1, type=int)
    parser.add_argument('--eval', action='store_true', help='Evaluation only')

    # HuggingFace
    parser.add_argument('--hf-repo', default='', type=str, help='HuggingFace repo id')
    parser.add_argument('--hf-token', default='', type=str, help='HuggingFace token')

    return parser


def main(args):
    seed_everything(args.seed)
    setup_dirs(args.output_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[OK] Device: {device}")

    # Data
    train_dir = os.path.join(args.data_path, 'train')
    labels_path = os.path.join(args.data_path, 'train_labels.csv')

    df = pd.read_csv(labels_path)
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=args.seed, stratify=df['label'])

    print(f"[OK] Train: {len(train_df):,} | Val: {len(val_df):,}")

    train_loader, val_loader, _, _ = build_dataloaders(
        train_df, val_df, train_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    # Model
    model = CancerClassifier(model_name=args.model_name, pretrained=True, dropout=args.dropout)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[OK] Model: {args.model_name} | Params: {total_params:,}")

    # Loss, Optimizer, Scheduler
    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))

    T_MAX = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_MAX, eta_min=1e-7)
    scaler = torch.cuda.amp.GradScaler()

    # History
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'train_auc': [], 'val_auc': [],
        'lr': []
    }

    best_auc = 0.0
    best_acc = 0.0
    best_epoch = 0
    start_epoch = args.start_epoch

    # Resume
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"[OK] Loaded checkpoint: {args.resume}")

        if not args.eval:
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'history' in checkpoint:
                history = checkpoint['history']
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch'] + 1
            best_auc = checkpoint.get('val_auc', 0)
            best_acc = checkpoint.get('val_acc', 0)

            # Advance scheduler
            for _ in range((start_epoch - 1) * len(train_loader)):
                scheduler.step()
            print(f"[OK] Resuming from epoch {start_epoch}, LR: {scheduler.get_last_lr()[0]:.2e}")

    # Eval only
    if args.eval:
        val_loss, val_acc, val_auc, _, _ = validate(model, val_loader, criterion, device)
        print(f"[EVAL] Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | AUC: {val_auc:.4f}")
        return

    # HuggingFace setup
    repo_id = None
    hf_upload = None
    if args.hf_repo and args.hf_token:
        try:
            from huggingface_hub import HfApi, login, create_repo, upload_file
            login(token=args.hf_token)
            api = HfApi()
            username = api.whoami(token=args.hf_token)['name']
            repo_id = f"{username}/{args.hf_repo}" if '/' not in args.hf_repo else args.hf_repo
            create_repo(repo_id=repo_id, token=args.hf_token, private=False, exist_ok=True)
            hf_upload = upload_file
            print(f"[OK] HuggingFace: https://huggingface.co/{repo_id}")
        except Exception as e:
            print(f"[WARNING] HuggingFace setup failed: {e}")

    # Training loop
    patience_counter = 0
    best_model_path = os.path.join(args.output_dir, 'models', 'best_model.pth')
    start_time = time.time()

    print(f"\n{'=' * 60}")
    print(f"TRAINING START: Epoch {start_epoch} -> {args.epochs}")
    print(f"{'=' * 60}\n")

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        train_loss, train_acc, train_auc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device, epoch, args.epochs
        )

        val_loss, val_acc, val_auc, _, _ = validate(model, val_loader, criterion, device)

        current_lr = scheduler.get_last_lr()[0]

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_auc'].append(train_auc)
        history['val_auc'].append(val_auc)
        history['lr'].append(current_lr)

        epoch_time = time.time() - epoch_start
        elapsed = time.time() - start_time
        eta = (elapsed / (epoch - start_epoch + 1)) * (args.epochs - epoch) / 60

        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch:02d}/{args.epochs} | Time: {epoch_time:.0f}s | ETA: {eta:.0f}min")
        print(f"  TRAIN | Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | AUC: {train_auc:.4f}")
        print(f"  VAL   | Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | AUC: {val_auc:.4f}")
        print(f"  LR: {current_lr:.2e}")

        if val_auc > best_auc:
            best_auc = val_auc
            best_acc = val_acc
            best_epoch = epoch
            patience_counter = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_auc': val_auc,
                'val_acc': val_acc,
                'val_loss': val_loss,
                'history': history,
            }, best_model_path)

            print(f"\n  >>> NEW BEST! AUC: {val_auc:.4f} | Acc: {val_acc:.4f}")

            if repo_id and hf_upload:
                try:
                    hf_upload(
                        path_or_fileobj=best_model_path,
                        path_in_repo=f"models/best_model_epoch{epoch:02d}_auc{val_auc:.4f}.pth",
                        repo_id=repo_id,
                        token=args.hf_token
                    )
                    print(f"  >>> Uploaded to HuggingFace!")
                except Exception as e:
                    print(f"  [HF Error] {e}")
        else:
            patience_counter += 1
            print(f"\n  No improvement. Patience: {patience_counter}/{args.patience}")

            if patience_counter >= args.patience:
                print(f"\n{'=' * 60}")
                print(f"EARLY STOPPING at epoch {epoch}")
                print(f"{'=' * 60}")
                break

    total_time = time.time() - start_time

    print(f"\n{'=' * 60}")
    print(f"TRAINING COMPLETE!")
    print(f"  Total time: {total_time / 60:.1f} min")
    print(f"  Best epoch: {best_epoch} | AUC: {best_auc:.4f} | Acc: {best_acc:.4f}")
    print(f"{'=' * 60}")

    # Plot curves
    plot_training_curves(history, best_epoch, best_auc, best_acc, args.output_dir)
    plot_generalization_gap(history, args.output_dir)

    # Save history
    history_path = os.path.join(args.output_dir, 'logs', 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"[OK] History saved: {history_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Cancer Detection training', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
