"""
Multiple Instance Learning (MIL) for Slide-Level Predictions
============================================================

This module implements Attention-Based MIL (ABMIL) for aggregating patch-level
embeddings into slide-level predictions.

Architecture:
    Patches → Feature Extractor → [emb₁, emb₂, ..., embₙ] → Attention MIL → P(cancer)

References:
    - Ilse et al. "Attention-based Deep Multiple Instance Learning" (ICML 2018)
    - Lu et al. "Data Efficient and Weakly Supervised Computational Pathology" (Nature BME 2021)

Author: Hakim DJAALAL
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any
import numpy as np


class GatedAttention(nn.Module):
    """
    Gated Attention mechanism for MIL.

    Uses both tanh and sigmoid gates to compute attention weights,
    which has been shown to be more expressive than simple attention.

    From: Ilse et al., ICML 2018
    """
    def __init__(self, embed_dim: int = 768, hidden_dim: int = 256, dropout: float = 0.25):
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
            x: Patch embeddings [N_patches, embed_dim]

        Returns:
            attention_weights: [N_patches, 1] - normalized attention scores
            gated_features: [N_patches, hidden_dim] - gated representations
        """
        # Gated attention
        V = self.attention_V(x)  # [N, hidden_dim]
        U = self.attention_U(x)  # [N, hidden_dim]
        gated = V * U  # Element-wise gating
        gated = self.dropout(gated)

        # Attention scores
        scores = self.attention_w(gated)  # [N, 1]
        attention_weights = F.softmax(scores, dim=0)  # Normalize across patches

        return attention_weights, gated


class ABMIL(nn.Module):
    """
    Attention-Based Multiple Instance Learning (ABMIL).

    Aggregates a bag of patch embeddings into a single slide-level prediction
    using learned attention weights.

    Key insight: Not all patches are equally informative. Attention allows
    the model to focus on diagnostically relevant regions.
    """
    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 256,
        n_classes: int = 1,
        dropout: float = 0.25,
        use_gated_attention: bool = True
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.n_classes = n_classes

        # Feature transformation
        self.feature_extractor = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Attention mechanism
        if use_gated_attention:
            self.attention = GatedAttention(hidden_dim, hidden_dim // 2, dropout)
        else:
            self.attention = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(hidden_dim // 2, 1)
            )

        self.use_gated_attention = use_gated_attention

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
            bag: Patch embeddings [N_patches, embed_dim]
            return_attention: Whether to return attention weights for visualization

        Returns:
            Dictionary containing:
                - logits: [1, n_classes] or [n_classes] slide-level logits
                - attention: [N_patches] attention weights (if return_attention=True)
        """
        # Transform features
        h = self.feature_extractor(bag)  # [N, hidden_dim]

        # Compute attention
        if self.use_gated_attention:
            attention_weights, _ = self.attention(h)  # [N, 1]
        else:
            attention_scores = self.attention(h)  # [N, 1]
            attention_weights = F.softmax(attention_scores, dim=0)

        # Aggregate: weighted sum of patch features
        slide_embedding = torch.sum(attention_weights * h, dim=0)  # [hidden_dim]

        # Classify
        logits = self.classifier(slide_embedding)  # [n_classes]

        output = {"logits": logits}
        if return_attention:
            output["attention"] = attention_weights.squeeze(-1)  # [N_patches]

        return output

    def forward_batch(
        self,
        bags: list,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for a batch of bags (slides).

        Since bags have variable sizes, we process them one by one.

        Args:
            bags: List of tensors, each [N_i, embed_dim]
            return_attention: Whether to return attention weights

        Returns:
            Dictionary containing:
                - logits: [batch_size, n_classes]
                - attention: List of [N_i] attention weights (if return_attention=True)
        """
        outputs = [self.forward(bag, return_attention) for bag in bags]

        logits = torch.stack([o["logits"] for o in outputs])

        result = {"logits": logits}
        if return_attention:
            result["attention"] = [o["attention"] for o in outputs]

        return result


class TransMIL(nn.Module):
    """
    Transformer-based Multiple Instance Learning.

    Uses self-attention among patches before aggregation, allowing
    patches to communicate and share context.

    Reference: Shao et al. "TransMIL: Transformer based MIL" (NeurIPS 2021)
    """
    def __init__(
        self,
        embed_dim: int = 768,
        n_heads: int = 8,
        n_layers: int = 2,
        n_classes: int = 1,
        dropout: float = 0.1,
        max_patches: int = 10000
    ):
        super().__init__()

        self.embed_dim = embed_dim

        # Positional encoding (learnable)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_patches, embed_dim) * 0.02)

        # CLS token for aggregation
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Layer norm
        self.norm = nn.LayerNorm(embed_dim)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, n_classes)
        )

    def forward(
        self,
        bag: torch.Tensor,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            bag: [N_patches, embed_dim]
        """
        N = bag.shape[0]

        # Add batch dimension
        x = bag.unsqueeze(0)  # [1, N, embed_dim]

        # Add positional encoding
        x = x + self.pos_embedding[:, :N, :]

        # Prepend CLS token
        cls_token = self.cls_token.expand(1, -1, -1)
        x = torch.cat([cls_token, x], dim=1)  # [1, N+1, embed_dim]

        # Transformer
        x = self.transformer(x)
        x = self.norm(x)

        # Use CLS token for classification
        cls_output = x[:, 0]  # [1, embed_dim]
        logits = self.classifier(cls_output).squeeze(0)  # [n_classes]

        output = {"logits": logits}

        # For attention visualization, use last layer attention to CLS
        # (simplified - in practice you'd extract actual attention weights)
        if return_attention:
            # Approximate attention by computing similarity to CLS
            with torch.no_grad():
                patch_features = x[:, 1:, :].squeeze(0)  # [N, embed_dim]
                cls_feature = x[:, 0, :].squeeze(0)  # [embed_dim]
                attention = F.cosine_similarity(patch_features, cls_feature.unsqueeze(0), dim=1)
                attention = F.softmax(attention, dim=0)
            output["attention"] = attention

        return output


class CLAM_SB(nn.Module):
    """
    Clustering-constrained Attention Multiple Instance Learning (Single Branch).

    Adds instance-level clustering to encourage the model to learn
    distinct morphological patterns.

    Reference: Lu et al. "CLAM" (Nature Biomedical Engineering 2021)
    """
    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 256,
        n_classes: int = 1,
        dropout: float = 0.25,
        k_sample: int = 8,  # Number of instances to sample for instance-level loss
    ):
        super().__init__()

        self.k_sample = k_sample
        self.n_classes = n_classes

        # Feature transformation
        self.feature_extractor = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Attention network
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

        # Instance-level classifier (for auxiliary loss)
        self.instance_classifier = nn.Linear(hidden_dim, 2)  # positive/negative

        # Bag-level classifier
        self.bag_classifier = nn.Linear(hidden_dim, n_classes)

    def forward(
        self,
        bag: torch.Tensor,
        label: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            bag: [N_patches, embed_dim]
            label: Slide-level label (needed for instance-level sampling during training)
        """
        # Transform features
        h = self.feature_extractor(bag)  # [N, hidden_dim]

        # Attention
        attention_scores = self.attention(h)  # [N, 1]
        attention_weights = F.softmax(attention_scores, dim=0)

        # Aggregate
        slide_embedding = torch.sum(attention_weights * h, dim=0)  # [hidden_dim]

        # Bag-level prediction
        logits = self.bag_classifier(slide_embedding)

        output = {"logits": logits}

        # Instance-level predictions (for clustering loss during training)
        if label is not None and self.training:
            instance_logits = self.instance_classifier(h)  # [N, 2]

            # Sample top-k and bottom-k attention instances
            attention_flat = attention_scores.squeeze(-1)
            _, top_indices = torch.topk(attention_flat, min(self.k_sample, len(attention_flat)))
            _, bottom_indices = torch.topk(-attention_flat, min(self.k_sample, len(attention_flat)))

            output["instance_logits"] = instance_logits
            output["top_indices"] = top_indices
            output["bottom_indices"] = bottom_indices

        if return_attention:
            output["attention"] = attention_weights.squeeze(-1)

        return output


def build_mil_model(
    model_type: str = "abmil",
    embed_dim: int = 768,
    n_classes: int = 1,
    **kwargs
) -> nn.Module:
    """
    Factory function to build MIL models.

    Args:
        model_type: One of "abmil", "transmil", "clam"
        embed_dim: Input embedding dimension (depends on feature extractor)
        n_classes: Number of output classes (1 for binary)
        **kwargs: Additional model-specific arguments

    Returns:
        MIL model instance
    """
    models = {
        "abmil": ABMIL,
        "transmil": TransMIL,
        "clam": CLAM_SB,
    }

    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(models.keys())}")

    return models[model_type](embed_dim=embed_dim, n_classes=n_classes, **kwargs)


# ============================================================================
# Utility functions for inference
# ============================================================================

def predict_slide(
    model: nn.Module,
    embeddings: torch.Tensor,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Run inference on a single slide.

    Args:
        model: Trained MIL model
        embeddings: Pre-extracted patch embeddings [N_patches, embed_dim]
        device: Device to run inference on

    Returns:
        Dictionary with prediction, probability, and attention heatmap
    """
    model.eval()
    model.to(device)
    embeddings = embeddings.to(device)

    with torch.no_grad():
        output = model(embeddings, return_attention=True)

        logits = output["logits"]
        prob = torch.sigmoid(logits).item() if logits.dim() == 0 else torch.sigmoid(logits).squeeze().item()
        attention = output["attention"].cpu().numpy()

    return {
        "probability": prob,
        "prediction": "Cancer" if prob > 0.5 else "Non-Cancer",
        "confidence": prob if prob > 0.5 else 1 - prob,
        "attention_weights": attention,
        "n_patches": len(embeddings),
        "top_attention_indices": np.argsort(attention)[-10:][::-1].tolist(),  # Top 10
    }


if __name__ == "__main__":
    # Quick test
    print("Testing MIL models...")

    # Simulate a bag of patch embeddings
    n_patches = 1000
    embed_dim = 768
    bag = torch.randn(n_patches, embed_dim)

    # Test ABMIL
    print("\n1. ABMIL:")
    model = build_mil_model("abmil", embed_dim=embed_dim)
    output = model(bag, return_attention=True)
    print(f"   Logits shape: {output['logits'].shape}")
    print(f"   Attention shape: {output['attention'].shape}")
    print(f"   Prediction: {torch.sigmoid(output['logits']).item():.4f}")

    # Test TransMIL
    print("\n2. TransMIL:")
    model = build_mil_model("transmil", embed_dim=embed_dim)
    output = model(bag, return_attention=True)
    print(f"   Logits shape: {output['logits'].shape}")
    print(f"   Attention shape: {output['attention'].shape}")

    # Test CLAM
    print("\n3. CLAM_SB:")
    model = build_mil_model("clam", embed_dim=embed_dim)
    output = model(bag, return_attention=True)
    print(f"   Logits shape: {output['logits'].shape}")

    print("\n[OK] All models working!")
