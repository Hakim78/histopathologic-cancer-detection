"""
Histopathologic Cancer Detection — Model Architecture
Author: Hakim DJAALAL

Architecture: ConvNeXt-Tiny + Residual Head (AUC 0.9983)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from huggingface_hub import hf_hub_download

model_urls = {
    "cancer_classifier": {
        "repo_id": "hakim78/Cancer_pathos",
        "filename": "models/best_model_epoch50_auc0.9980.pth",
    },
}


class FocalLoss(nn.Module):
    """
    Focal Loss for imbalanced classification.
    Paper: https://arxiv.org/abs/1708.02002
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        if targets.dim() == 1:
            targets = targets.unsqueeze(1)
        if inputs.dim() == 1:
            inputs = inputs.unsqueeze(1)

        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class ResidualHead(nn.Module):
    """Classification head with residual connection."""
    def __init__(self, in_features, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()
        self.shortcut = nn.Linear(in_features, hidden_dim)

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.fc1(x)
        out = self.bn1(out)
        out = self.gelu(out)
        out = self.dropout(out)

        out = self.fc2(out)
        out = self.bn2(out)
        out = out + identity  # Residual connection
        out = self.gelu(out)
        out = self.dropout(out)

        return self.fc_out(out)


class CancerClassifier(nn.Module):
    """
    ConvNeXt-Tiny with Residual Head.
    - Backbone: ConvNeXt-Tiny (pretrained on ImageNet)
    - Head: Custom with residual connection
    """
    def __init__(self, model_name='convnext_tiny', pretrained=True, dropout=0.3):
        super().__init__()

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=dropout
        )

        self.num_features = self.backbone.num_features
        self.head = ResidualHead(self.num_features, hidden_dim=256, dropout=dropout)

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)


def build_model(pretrained_weights=False, model_name='convnext_tiny', dropout=0.3, device='cpu'):
    """
    Factory function to build CancerClassifier.

    Args:
        pretrained_weights: If True, download and load trained weights from HuggingFace.
        model_name: timm model name for the backbone.
        dropout: Dropout rate.
        device: Device to load model onto.

    Returns:
        CancerClassifier model.
    """
    # If loading our trained weights, don't load ImageNet pretrained
    backbone_pretrained = not pretrained_weights
    model = CancerClassifier(model_name=model_name, pretrained=backbone_pretrained, dropout=dropout)

    if pretrained_weights:
        info = model_urls["cancer_classifier"]
        ckpt_path = hf_hub_download(repo_id=info["repo_id"], filename=info["filename"])
        state = torch.load(ckpt_path, map_location=device, weights_only=False)

        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
        elif isinstance(state, dict) and "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        else:
            model.load_state_dict(state)

        print(f"[OK] Loaded pretrained weights from {info['repo_id']}")

    model.to(device)
    return model
