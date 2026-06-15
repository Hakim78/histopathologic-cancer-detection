# Usage

## Installation

First, clone the repository:
```bash
git clone https://github.com/Hakim78/histopathologic-cancer-detection
cd histopathologic-cancer-detection
```

Install required packages:
```bash
pip install -r requirements.txt
```

## Data Preparation

Download the [Histopathologic Cancer Detection](https://www.kaggle.com/c/histopathologic-cancer-detection) dataset from Kaggle.

The expected directory structure:
```
/path/to/data/
├── train/
│   ├── 00001.tif
│   ├── 00002.tif
│   └── ...
├── test/
│   ├── 00001.tif
│   └── ...
└── train_labels.csv
```

## Training

Train from scratch (50 epochs, ConvNeXt-Tiny + ResidualHead):

```bash
python main.py --data-path /path/to/data --batch-size 64 --epochs 50 --lr 1e-4
```

Or use the shell script:
```bash
bash train.sh /path/to/data
```

Train with HuggingFace upload:
```bash
python main.py --data-path /path/to/data --hf-repo Cancer_pathos --hf-token YOUR_TOKEN
```

Resume training from a checkpoint:
```bash
python main.py --data-path /path/to/data --resume outputs/models/best_model.pth --start-epoch 30
```

## Evaluation

Evaluate with TTA (Test Time Augmentation):
```bash
python evaluate.py --model-path outputs/models/best_model.pth --data-path /path/to/data --tta
```

Evaluate without TTA:
```bash
python evaluate.py --model-path outputs/models/best_model.pth --data-path /path/to/data
```

## Grad-CAM Analysis

Run full explainability analysis:
```bash
python gradcam.py --model-path outputs/models/best_model.pth --data-path /path/to/data
```

## Using Pretrained Weights

Load the trained model directly from HuggingFace:

```python
from model import build_model

model = build_model(pretrained_weights=True, device='cuda')
```
