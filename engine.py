"""
Histopathologic Cancer Detection — Train and Eval Engine
Author: Hakim DJAALAL
"""

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, epoch, total_epochs):
    """Train for one epoch with AMP."""
    model.train()

    running_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(loader, desc=f'Epoch {epoch:02d}/{total_epochs} [TRAIN]')

    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        # Mixed Precision Forward
        with torch.cuda.amp.autocast():
            outputs = model(images).squeeze(1)
            loss = criterion(outputs, labels)

        # Backward
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        # Metrics
        running_loss += loss.item() * images.size(0)
        probs = torch.sigmoid(outputs).detach().cpu().numpy()
        all_preds.extend(probs)
        all_labels.extend(labels.cpu().numpy())

        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.2e}'
        })

    # Epoch metrics
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, (np.array(all_preds) > 0.5).astype(int))
    epoch_auc = roc_auc_score(all_labels, all_preds)

    return epoch_loss, epoch_acc, epoch_auc


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Validate the model with AMP."""
    model.eval()

    running_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(loader, desc='Validation')

    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            outputs = model(images).squeeze(1)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        probs = torch.sigmoid(outputs).cpu().numpy()
        all_preds.extend(probs)
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, (np.array(all_preds) > 0.5).astype(int))
    epoch_auc = roc_auc_score(all_labels, all_preds)

    return epoch_loss, epoch_acc, epoch_auc, np.array(all_preds), np.array(all_labels)
