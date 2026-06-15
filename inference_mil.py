"""
MIL Inference with Attention Heatmaps and Structured Reports
=============================================================

Runs slide-level inference and generates:
1. Probability predictions
2. Attention heatmaps (PNG)
3. Structured JSON/PDF reports
4. Top suspicious regions for pathologist review

Usage:
    python inference_mil.py --features_path ./features/slide001.h5 --model_path ./checkpoints/best_model.pth

Author: Hakim DJAALAL
"""

import os
import json
import argparse
import h5py
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, asdict

from mil_model import build_mil_model, predict_slide


@dataclass
class SlideReport:
    """Structured report for a single slide analysis."""
    # Metadata
    slide_id: str
    analysis_timestamp: str
    model_version: str
    disclaimer: str

    # Prediction
    prediction: str
    probability: float
    confidence: float

    # Statistics
    n_patches: int
    n_suspicious_regions: int

    # Attention analysis
    top_attention_indices: List[int]
    mean_attention: float
    max_attention: float
    attention_std: float

    # Quality metrics
    coverage_score: float  # % of slide analyzed

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class MILInference:
    """
    Inference engine for slide-level predictions with attention visualization.
    """

    DISCLAIMER = (
        "RESEARCH USE ONLY (RUO). This analysis is not intended for clinical diagnosis. "
        "Results should be interpreted by qualified professionals in conjunction with "
        "clinical and pathological information."
    )

    def __init__(
        self,
        model_path: str,
        model_type: str = 'abmil',
        embed_dim: int = 768,
        device: str = 'cuda'
    ):
        self.device = device
        self.model_type = model_type

        # Load model
        self.model = build_mil_model(model_type, embed_dim=embed_dim, n_classes=1)

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model_version = f"{model_type}_epoch{checkpoint.get('epoch', 'unknown')}"
        else:
            self.model.load_state_dict(checkpoint)
            self.model_version = f"{model_type}_unknown"

        self.model.to(device)
        self.model.eval()

        print(f"[MILInference] Loaded {model_type} model from {model_path}")

    def load_features(self, h5_path: str) -> Tuple[torch.Tensor, List[str], Dict[str, Any]]:
        """Load pre-extracted features from HDF5."""
        with h5py.File(h5_path, 'r') as f:
            features = torch.from_numpy(f['features'][:]).float()
            patch_names = [name.decode() if isinstance(name, bytes) else name
                          for name in f['patch_names'][:]]
            metadata = {
                'n_patches': f.attrs.get('n_patches', len(features)),
                'embed_dim': f.attrs.get('embed_dim', features.shape[1]),
                'source_dir': f.attrs.get('source_dir', 'unknown'),
            }
        return features, patch_names, metadata

    @torch.no_grad()
    def predict(
        self,
        features: torch.Tensor,
        return_attention: bool = True
    ) -> Dict[str, Any]:
        """
        Run inference on a single slide.

        Args:
            features: [N_patches, embed_dim] tensor
            return_attention: Whether to return attention weights

        Returns:
            Dictionary with prediction, probability, and attention
        """
        features = features.to(self.device)

        output = self.model(features, return_attention=return_attention)

        logits = output['logits']
        prob = torch.sigmoid(logits).item() if logits.dim() == 0 else torch.sigmoid(logits).squeeze().item()

        result = {
            'probability': prob,
            'prediction': 'Metastatic' if prob > 0.5 else 'Non-Metastatic',
            'confidence': prob if prob > 0.5 else 1 - prob,
        }

        if return_attention and 'attention' in output:
            attention = output['attention'].cpu().numpy()
            result['attention'] = attention
            result['top_indices'] = np.argsort(attention)[-10:][::-1].tolist()

        return result

    def generate_report(
        self,
        slide_id: str,
        features: torch.Tensor,
        prediction_result: Dict[str, Any]
    ) -> SlideReport:
        """Generate structured report for a slide."""
        attention = prediction_result.get('attention', np.zeros(len(features)))

        # Count suspicious regions (attention > mean + 2*std)
        threshold = np.mean(attention) + 2 * np.std(attention)
        n_suspicious = int(np.sum(attention > threshold))

        report = SlideReport(
            slide_id=slide_id,
            analysis_timestamp=datetime.now().isoformat(),
            model_version=self.model_version,
            disclaimer=self.DISCLAIMER,
            prediction=prediction_result['prediction'],
            probability=round(prediction_result['probability'], 4),
            confidence=round(prediction_result['confidence'], 4),
            n_patches=len(features),
            n_suspicious_regions=n_suspicious,
            top_attention_indices=prediction_result.get('top_indices', []),
            mean_attention=round(float(np.mean(attention)), 6),
            max_attention=round(float(np.max(attention)), 6),
            attention_std=round(float(np.std(attention)), 6),
            coverage_score=1.0,  # 100% of extracted patches analyzed
        )

        return report

    def generate_attention_heatmap(
        self,
        attention: np.ndarray,
        patch_coords: Optional[np.ndarray] = None,
        output_path: Optional[str] = None,
        slide_id: str = "Slide",
        grid_size: Optional[Tuple[int, int]] = None,
        figsize: Tuple[int, int] = (12, 10)
    ) -> plt.Figure:
        """
        Generate attention heatmap visualization.

        If patch_coords are provided, creates a spatial heatmap.
        Otherwise, creates a sorted bar plot of attention values.
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Custom colormap (blue -> yellow -> red)
        colors = ['#0077be', '#00a86b', '#ffd700', '#ff6b6b', '#dc143c']
        cmap = LinearSegmentedColormap.from_list('attention', colors)

        # Left: Attention distribution
        ax1 = axes[0]
        sorted_attention = np.sort(attention)[::-1]
        bars = ax1.bar(range(len(sorted_attention)), sorted_attention, color=cmap(sorted_attention))
        ax1.set_xlabel('Patch Rank (by attention)', fontsize=11)
        ax1.set_ylabel('Attention Weight', fontsize=11)
        ax1.set_title('Attention Distribution', fontsize=13, fontweight='bold')
        ax1.axhline(y=np.mean(attention), color='gray', linestyle='--', label=f'Mean: {np.mean(attention):.4f}')
        ax1.axhline(y=np.mean(attention) + 2*np.std(attention), color='red', linestyle='--', alpha=0.7, label='Threshold (μ+2σ)')
        ax1.legend(loc='upper right')

        # Right: Spatial heatmap or histogram
        ax2 = axes[1]

        if grid_size is not None:
            # Reshape attention to grid
            n_rows, n_cols = grid_size
            if len(attention) == n_rows * n_cols:
                attention_grid = attention.reshape(n_rows, n_cols)
                im = ax2.imshow(attention_grid, cmap=cmap, aspect='auto')
                ax2.set_title('Spatial Attention Map', fontsize=13, fontweight='bold')
                plt.colorbar(im, ax=ax2, label='Attention')
            else:
                # Fallback to histogram
                ax2.hist(attention, bins=50, color='steelblue', edgecolor='white', alpha=0.7)
                ax2.axvline(np.mean(attention), color='red', linestyle='--', label='Mean')
                ax2.set_xlabel('Attention Weight')
                ax2.set_ylabel('Count')
                ax2.set_title('Attention Histogram', fontsize=13, fontweight='bold')
                ax2.legend()
        else:
            # Histogram view
            ax2.hist(attention, bins=50, color='steelblue', edgecolor='white', alpha=0.7)
            ax2.axvline(np.mean(attention), color='red', linestyle='--', label=f'Mean: {np.mean(attention):.4f}')
            ax2.axvline(np.mean(attention) + 2*np.std(attention), color='orange', linestyle='--', label='μ+2σ')
            ax2.set_xlabel('Attention Weight', fontsize=11)
            ax2.set_ylabel('Frequency', fontsize=11)
            ax2.set_title('Attention Distribution', fontsize=13, fontweight='bold')
            ax2.legend()

        # Add summary statistics
        stats_text = (
            f"Patches: {len(attention):,}\n"
            f"Max Attn: {np.max(attention):.4f}\n"
            f"High Attn (>μ+2σ): {np.sum(attention > np.mean(attention) + 2*np.std(attention))}"
        )
        fig.text(0.02, 0.02, stats_text, fontsize=9, verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.suptitle(f'{slide_id} - Attention Analysis', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"  Heatmap saved to: {output_path}")

        return fig

    def analyze_slide(
        self,
        h5_path: str,
        output_dir: Optional[str] = None,
        save_report: bool = True,
        save_heatmap: bool = True
    ) -> SlideReport:
        """
        Complete analysis pipeline for a single slide.

        Args:
            h5_path: Path to .h5 feature file
            output_dir: Directory to save outputs
            save_report: Whether to save JSON report
            save_heatmap: Whether to save attention heatmap

        Returns:
            SlideReport object
        """
        slide_id = Path(h5_path).stem
        print(f"\n{'='*60}")
        print(f"Analyzing: {slide_id}")
        print(f"{'='*60}")

        # Load features
        features, patch_names, metadata = self.load_features(h5_path)
        print(f"  Loaded {len(features):,} patches ({metadata['embed_dim']}-dim)")

        # Predict
        result = self.predict(features, return_attention=True)
        print(f"  Prediction: {result['prediction']}")
        print(f"  Probability: {result['probability']:.4f}")
        print(f"  Confidence: {result['confidence']:.4f}")

        # Generate report
        report = self.generate_report(slide_id, features, result)

        # Save outputs
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

            if save_report:
                report_path = os.path.join(output_dir, f"{slide_id}_report.json")
                with open(report_path, 'w') as f:
                    f.write(report.to_json())
                print(f"  Report saved to: {report_path}")

            if save_heatmap and 'attention' in result:
                heatmap_path = os.path.join(output_dir, f"{slide_id}_attention.png")
                self.generate_attention_heatmap(
                    result['attention'],
                    output_path=heatmap_path,
                    slide_id=slide_id
                )
                plt.close()

        return report

    def batch_analyze(
        self,
        features_dir: str,
        output_dir: str,
        save_report: bool = True,
        save_heatmap: bool = True
    ) -> List[SlideReport]:
        """
        Analyze all slides in a directory.

        Args:
            features_dir: Directory containing .h5 feature files
            output_dir: Directory to save outputs

        Returns:
            List of SlideReport objects
        """
        features_path = Path(features_dir)
        h5_files = list(features_path.glob('*.h5'))

        print(f"\nBatch analysis: {len(h5_files)} slides")

        reports = []
        for h5_file in h5_files:
            try:
                report = self.analyze_slide(
                    str(h5_file),
                    output_dir,
                    save_report,
                    save_heatmap
                )
                reports.append(report)
            except Exception as e:
                print(f"  [ERROR] Failed to analyze {h5_file.name}: {e}")

        # Save summary CSV
        if reports:
            import pandas as pd
            summary_df = pd.DataFrame([r.to_dict() for r in reports])
            summary_path = os.path.join(output_dir, 'analysis_summary.csv')
            summary_df.to_csv(summary_path, index=False)
            print(f"\nSummary saved to: {summary_path}")

        return reports


def main():
    parser = argparse.ArgumentParser(description="MIL Inference with Reports")
    parser.add_argument("--features_path", type=str,
                        help="Path to single .h5 feature file")
    parser.add_argument("--features_dir", type=str,
                        help="Directory of .h5 files for batch analysis")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to trained MIL model checkpoint")
    parser.add_argument("--model_type", type=str, default="abmil",
                        choices=["abmil", "transmil", "clam"],
                        help="Type of MIL model")
    parser.add_argument("--output_dir", type=str, default="./analysis_results",
                        help="Directory to save outputs")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for inference")
    parser.add_argument("--no_heatmap", action="store_true",
                        help="Skip heatmap generation")

    args = parser.parse_args()

    # Initialize inference engine
    engine = MILInference(
        model_path=args.model_path,
        model_type=args.model_type,
        device=args.device
    )

    # Run analysis
    if args.features_path:
        # Single slide
        engine.analyze_slide(
            args.features_path,
            args.output_dir,
            save_heatmap=not args.no_heatmap
        )
    elif args.features_dir:
        # Batch analysis
        engine.batch_analyze(
            args.features_dir,
            args.output_dir,
            save_heatmap=not args.no_heatmap
        )
    else:
        print("Error: Provide either --features_path or --features_dir")
        return


if __name__ == "__main__":
    main()
