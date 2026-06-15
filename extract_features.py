"""
Feature Extraction for MIL Pipeline
====================================

Extracts patch embeddings using the ConvNeXt backbone for downstream MIL training.

Pipeline:
    1. Load trained ConvNeXt model (without classification head)
    2. Process patches through backbone → 768-dim embeddings
    3. Save embeddings per slide for MIL training

Usage:
    python extract_features.py --data_dir ./data --output_dir ./features --batch_size 64

Author: Hakim DJAALAL
"""

import os
import argparse
import h5py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List
import timm
from huggingface_hub import hf_hub_download

from model import CancerClassifier, build_model


class PatchDataset(Dataset):
    """Dataset for loading patches from a slide/folder."""

    def __init__(
        self,
        patch_dir: str,
        transform: Optional[transforms.Compose] = None,
        extensions: Tuple[str, ...] = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
    ):
        self.patch_dir = Path(patch_dir)
        self.transform = transform or self._default_transform()

        # Find all patch images
        self.patch_paths = []
        for ext in extensions:
            self.patch_paths.extend(list(self.patch_dir.glob(f'*{ext}')))
            self.patch_paths.extend(list(self.patch_dir.glob(f'*{ext.upper()}')))

        self.patch_paths = sorted(self.patch_paths)

    def _default_transform(self) -> transforms.Compose:
        """ImageNet normalization for ConvNeXt."""
        return transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    def __len__(self) -> int:
        return len(self.patch_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        path = self.patch_paths[idx]
        img = Image.open(path).convert('RGB')
        tensor = self.transform(img)
        return tensor, str(path.name)


class FeatureExtractor:
    """
    Extracts features using pre-trained ConvNeXt backbone.

    The backbone outputs 768-dimensional feature vectors that capture
    morphological patterns learned during patch-level training.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        use_pretrained: bool = True,
        device: str = 'cuda'
    ):
        self.device = device

        # Load model
        if model_path:
            # Load from local checkpoint
            self.model = self._load_from_checkpoint(model_path)
        elif use_pretrained:
            # Load from HuggingFace
            self.model = self._load_from_huggingface()
        else:
            # Use ImageNet pretrained ConvNeXt
            self.model = timm.create_model('convnext_tiny', pretrained=True, num_classes=0)

        self.model.to(device)
        self.model.eval()

        # Get feature dimension
        self.embed_dim = self._get_embed_dim()
        print(f"[FeatureExtractor] Loaded model with embed_dim={self.embed_dim}")

    def _load_from_checkpoint(self, path: str) -> nn.Module:
        """Load model from local checkpoint."""
        model = CancerClassifier()

        state = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
        elif isinstance(state, dict) and "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        else:
            model.load_state_dict(state)

        # Return only the backbone (without classification head)
        return model.backbone

    def _load_from_huggingface(self) -> nn.Module:
        """Load pretrained model from HuggingFace."""
        ckpt_path = hf_hub_download(
            repo_id="hakim78/Cancer_pathos",
            filename="models/best_model_epoch50_auc0.9980.pth",
        )

        model = CancerClassifier()
        state = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
        elif isinstance(state, dict) and "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        else:
            model.load_state_dict(state)

        print("[OK] Loaded pretrained weights from hakim78/Cancer_pathos")
        return model.backbone

    def _get_embed_dim(self) -> int:
        """Determine embedding dimension by running a dummy forward pass."""
        with torch.no_grad():
            dummy = torch.randn(1, 3, 96, 96).to(self.device)
            out = self.model(dummy)
            return out.shape[-1]

    @torch.no_grad()
    def extract(
        self,
        dataloader: DataLoader,
        show_progress: bool = True
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Extract features from all patches in dataloader.

        Args:
            dataloader: DataLoader yielding (images, patch_names)
            show_progress: Whether to show progress bar

        Returns:
            features: [N_patches, embed_dim] numpy array
            patch_names: List of patch filenames
        """
        features_list = []
        names_list = []

        iterator = tqdm(dataloader, desc="Extracting features") if show_progress else dataloader

        for images, names in iterator:
            images = images.to(self.device)
            feats = self.model(images)  # [batch, embed_dim]
            features_list.append(feats.cpu().numpy())
            names_list.extend(names)

        features = np.concatenate(features_list, axis=0)
        return features, names_list


def extract_slide_features(
    slide_dir: str,
    output_path: str,
    extractor: FeatureExtractor,
    batch_size: int = 64,
    num_workers: int = 4
) -> dict:
    """
    Extract and save features for a single slide.

    Args:
        slide_dir: Directory containing patch images
        output_path: Path to save .h5 file
        extractor: FeatureExtractor instance
        batch_size: Batch size for extraction
        num_workers: DataLoader workers

    Returns:
        Dictionary with extraction statistics
    """
    dataset = PatchDataset(slide_dir)

    if len(dataset) == 0:
        print(f"[WARN] No patches found in {slide_dir}")
        return {"n_patches": 0, "status": "empty"}

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    features, patch_names = extractor.extract(dataloader)

    # Save to HDF5
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with h5py.File(output_path, 'w') as f:
        f.create_dataset('features', data=features, compression='gzip')
        f.create_dataset('patch_names', data=np.array(patch_names, dtype='S'))
        f.attrs['n_patches'] = len(features)
        f.attrs['embed_dim'] = features.shape[1]
        f.attrs['source_dir'] = str(slide_dir)

    return {
        "n_patches": len(features),
        "embed_dim": features.shape[1],
        "output_path": output_path,
        "status": "success"
    }


def process_dataset(
    data_dir: str,
    output_dir: str,
    batch_size: int = 64,
    num_workers: int = 4,
    model_path: Optional[str] = None,
    device: str = 'cuda'
):
    """
    Process entire dataset organized as data_dir/slide_id/patches/*.png

    Args:
        data_dir: Root directory containing slide folders
        output_dir: Directory to save .h5 feature files
        batch_size: Batch size for extraction
        num_workers: DataLoader workers
        model_path: Optional path to local model checkpoint
        device: Device for inference
    """
    # Initialize extractor
    extractor = FeatureExtractor(
        model_path=model_path,
        use_pretrained=(model_path is None),
        device=device
    )

    # Find all slide directories
    data_path = Path(data_dir)
    slide_dirs = [d for d in data_path.iterdir() if d.is_dir()]

    print(f"\nFound {len(slide_dirs)} slides to process")

    # Process each slide
    results = []
    for slide_dir in tqdm(slide_dirs, desc="Processing slides"):
        slide_id = slide_dir.name
        output_path = os.path.join(output_dir, f"{slide_id}.h5")

        if os.path.exists(output_path):
            print(f"[SKIP] {slide_id} already processed")
            continue

        result = extract_slide_features(
            str(slide_dir),
            output_path,
            extractor,
            batch_size,
            num_workers
        )
        result["slide_id"] = slide_id
        results.append(result)

    # Summary
    successful = sum(1 for r in results if r.get("status") == "success")
    total_patches = sum(r.get("n_patches", 0) for r in results)

    print(f"\n{'='*50}")
    print(f"Extraction complete!")
    print(f"  Slides processed: {successful}/{len(slide_dirs)}")
    print(f"  Total patches: {total_patches:,}")
    print(f"  Output directory: {output_dir}")
    print(f"{'='*50}")


def load_features(h5_path: str) -> Tuple[torch.Tensor, List[str]]:
    """
    Load pre-extracted features from HDF5 file.

    Args:
        h5_path: Path to .h5 file

    Returns:
        features: [N_patches, embed_dim] tensor
        patch_names: List of patch filenames
    """
    with h5py.File(h5_path, 'r') as f:
        features = torch.from_numpy(f['features'][:])
        patch_names = [name.decode() for name in f['patch_names'][:]]
    return features, patch_names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract patch features for MIL")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing slide folders with patches")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save .h5 feature files")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for extraction")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of DataLoader workers")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to local model checkpoint (uses HuggingFace if not provided)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for inference")

    args = parser.parse_args()

    process_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        model_path=args.model_path,
        device=args.device
    )
