# ============================================================
# CELL 0
# ============================================================

# ============================================================
# CANCER PATHOLOGY CLASSIFICATION
# Inspired by MedViT & Dermascopy Ensemble
# Author: Hakim DJAALAL
# ============================================================

# --- IMPORTS ---
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
import cv2
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision import models
import timm  # Pour EfficientNet et ViT

# Sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, 
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score
)

# --- CONFIG ---
class Config:
    # Paths
    DATA_DIR = '/kaggle/input/histopathologic-cancer-detection'
    TRAIN_DIR = f'{DATA_DIR}/train'
    TEST_DIR = f'{DATA_DIR}/test'
    LABELS_PATH = f'{DATA_DIR}/train_labels.csv'
    OUTPUT_DIR = '/kaggle/working/outputs'
    
    # Model
    MODEL_NAME = 'efficientnet_b0'  # ou 'vit_small_patch16_224'
    NUM_CLASSES = 2
    IMG_SIZE = 96  # PCam = 96x96
    
    # Training
    BATCH_SIZE = 64
    EPOCHS = 20
    LR = 1e-4
    WEIGHT_DECAY = 1e-5
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Seed
    SEED = 42

# Create output directory
os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
os.makedirs(f'{Config.OUTPUT_DIR}/figures', exist_ok=True)
os.makedirs(f'{Config.OUTPUT_DIR}/models', exist_ok=True)

# Set seed for reproducibility
def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

seed_everything(Config.SEED)

print(f"✅ PyTorch version: {torch.__version__}")
print(f"✅ Device: {Config.DEVICE}")
print(f"✅ CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"✅ GPU: {torch.cuda.get_device_name(0)}")

# ============================================================
# CELL 1
# ============================================================

# === Ajouter les couleurs manquantes a Config ===
Config.COLOR_PALETTE = ['#2ecc71', '#e74c3c']  # Vert, Rouge
Config.COLOR_POSITIVE = '#e74c3c'  # Rouge = Cancer
Config.COLOR_NEGATIVE = '#2ecc71'  # Vert = Non-Cancer
Config.FIGURE_DPI = 150

print("[OK] Couleurs ajoutees a Config")

# ============================================================
# CELL 2
# ============================================================

# ============================================================
# ETAPE 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

# === Charger les donnees ===
df = pd.read_csv(Config.LABELS_PATH)
print(f"Dataset charge: {len(df):,} images")
print(df.head())

# ============================================================
# 2.1 - DISTRIBUTION DES CLASSES
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

class_counts = df['label'].value_counts().sort_index()
labels_plot = ['Non-Cancer (0)', 'Cancer (1)']

# Bar plot
bars = axes[0].bar(labels_plot, class_counts.values, color=Config.COLOR_PALETTE, 
                   edgecolor='black', linewidth=1.5)
axes[0].set_title('Distribution des Classes', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Nombre d\'images', fontsize=12)
for bar, count in zip(bars, class_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1500, 
                f'{count:,}\n({count/len(df)*100:.1f}%)', 
                ha='center', va='bottom', fontsize=11, fontweight='bold')
axes[0].set_ylim(0, max(class_counts.values) * 1.2)

# Pie chart
explode = (0, 0.05)
axes[1].pie(class_counts.values, labels=labels_plot, colors=Config.COLOR_PALETTE,
            autopct='%1.1f%%', explode=explode, shadow=True, startangle=90,
            textprops={'fontsize': 11, 'fontweight': 'bold'})
axes[1].set_title('Proportion des Classes', fontsize=14, fontweight='bold')

# Donut chart
axes[2].pie(class_counts.values, labels=labels_plot, colors=Config.COLOR_PALETTE,
            autopct='%1.1f%%', startangle=90, pctdistance=0.75,
            textprops={'fontsize': 11})
centre_circle = plt.Circle((0, 0), 0.50, fc='white')
axes[2].add_patch(centre_circle)
axes[2].text(0, 0, f'Total\n{len(df):,}', ha='center', va='center', 
            fontsize=14, fontweight='bold')
axes[2].set_title('Vue d\'ensemble', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/eda/01_class_distribution.png', 
            dpi=Config.FIGURE_DPI, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 01_class_distribution.png")

# === Analyse ===
ratio = class_counts[0] / class_counts[1]
print(f"\nANALYSE:")
print(f"   Non-Cancer: {class_counts[0]:,} ({class_counts[0]/len(df)*100:.1f}%)")
print(f"   Cancer: {class_counts[1]:,} ({class_counts[1]/len(df)*100:.1f}%)")
print(f"   Ratio: {ratio:.2f}:1")
print(f"   -> Dataset legerement desequilibre -> Focal Loss recommandee")

# ============================================================
# 2.2 - ECHANTILLONS D'IMAGES PAR CLASSE
# ============================================================

fig, axes = plt.subplots(2, 8, figsize=(20, 6))

for i, label in enumerate([0, 1]):
    samples = df[df['label'] == label].sample(8, random_state=Config.SEED)
    for j, (_, row) in enumerate(samples.iterrows()):
        img_path = os.path.join(Config.TRAIN_DIR, row['id'] + '.tif')
        img = Image.open(img_path)
        
        axes[i, j].imshow(img)
        axes[i, j].axis('off')
        
        # Bordure coloree selon la classe
        for spine in axes[i, j].spines.values():
            spine.set_edgecolor(Config.COLOR_PALETTE[label])
            spine.set_linewidth(3)
            spine.set_visible(True)

# Labels
fig.text(0.02, 0.75, 'NON-CANCER', fontsize=12, fontweight='bold', 
         color=Config.COLOR_NEGATIVE, rotation=90, va='center')
fig.text(0.02, 0.25, 'CANCER', fontsize=12, fontweight='bold', 
         color=Config.COLOR_POSITIVE, rotation=90, va='center')

plt.suptitle('Echantillons d\'images par classe (96x96 pixels)', 
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/eda/02_sample_images.png', 
            dpi=Config.FIGURE_DPI, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 02_sample_images.png")

# ============================================================
# 2.3 - ANALYSE DES CANAUX RGB
# ============================================================

print("\nAnalyse des canaux RGB (peut prendre 1-2 minutes)...")

n_samples = 500
results = {0: {'R': [], 'G': [], 'B': []}, 1: {'R': [], 'G': [], 'B': []}}

for label in [0, 1]:
    samples = df[df['label'] == label].sample(n_samples, random_state=Config.SEED)
    for _, row in tqdm(samples.iterrows(), total=len(samples), 
                       desc=f'Classe {label}'):
        img_path = os.path.join(Config.TRAIN_DIR, row['id'] + '.tif')
        img = np.array(Image.open(img_path))
        results[label]['R'].append(img[:,:,0].mean())
        results[label]['G'].append(img[:,:,1].mean())
        results[label]['B'].append(img[:,:,2].mean())

fig, axes = plt.subplots(1, 4, figsize=(20, 5))

channels = ['R', 'G', 'B']
channel_colors = ['#e74c3c', '#27ae60', '#3498db']

# Histogrammes par canal
for i, (channel, color) in enumerate(zip(channels, channel_colors)):
    axes[i].hist(results[0][channel], bins=30, alpha=0.6, label='Non-Cancer', 
                color='gray', edgecolor='black')
    axes[i].hist(results[1][channel], bins=30, alpha=0.6, label='Cancer', 
                color=color, edgecolor='black')
    axes[i].set_title(f'Canal {channel}', fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Intensite moyenne', fontsize=10)
    axes[i].set_ylabel('Frequence', fontsize=10)
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

# Box plot combine
data_box = []
labels_box = []
for label in [0, 1]:
    for channel in channels:
        data_box.extend(results[label][channel])
        labels_box.extend([f"{'NC' if label == 0 else 'C'}-{channel}"] * len(results[label][channel]))

box_df = pd.DataFrame({'Value': data_box, 'Category': labels_box})
sns.boxplot(data=box_df, x='Category', y='Value', ax=axes[3], palette='Set2')
axes[3].set_title('RGB par classe', fontsize=12, fontweight='bold')
axes[3].set_xlabel('')
axes[3].tick_params(axis='x', rotation=45)

plt.suptitle('Analyse des canaux RGB', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/eda/03_rgb_analysis.png', 
            dpi=Config.FIGURE_DPI, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 03_rgb_analysis.png")

print("\nANALYSE RGB:")
print("   -> Les tissus cancereux ont des teintes legerement differentes")
print("   -> Justifie l'utilisation de ColorJitter dans les augmentations")

# ============================================================
# 2.4 - DISTRIBUTION DES INTENSITES DE PIXELS
# ============================================================

print("\nAnalyse des intensites de pixels...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for idx, label in enumerate([0, 1]):
    samples = df[df['label'] == label].sample(100, random_state=Config.SEED)
    all_pixels = []
    
    for _, row in samples.iterrows():
        img_path = os.path.join(Config.TRAIN_DIR, row['id'] + '.tif')
        img = np.array(Image.open(img_path)).flatten()
        all_pixels.extend(np.random.choice(img, size=1000, replace=False))
    
    axes[idx].hist(all_pixels, bins=50, color=Config.COLOR_PALETTE[label], 
                  edgecolor='black', alpha=0.7)
    axes[idx].set_title(f"{'Non-Cancer' if label == 0 else 'Cancer'}", 
                       fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Valeur du pixel', fontsize=10)
    axes[idx].set_ylabel('Frequence', fontsize=10)
    axes[idx].axvline(x=np.mean(all_pixels), color='red', linestyle='--', 
                     linewidth=2, label=f'Moyenne: {np.mean(all_pixels):.1f}')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.suptitle('Distribution des intensites de pixels par classe', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/eda/04_pixel_intensity.png', 
            dpi=Config.FIGURE_DPI, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 04_pixel_intensity.png")

# ============================================================
# 2.5 - STATISTIQUES DES IMAGES
# ============================================================

print("\nCalcul des statistiques d'images...")

stats = {0: {'mean': [], 'std': [], 'brightness': [], 'contrast': []},
         1: {'mean': [], 'std': [], 'brightness': [], 'contrast': []}}

for label in [0, 1]:
    samples = df[df['label'] == label].sample(500, random_state=Config.SEED)
    for _, row in tqdm(samples.iterrows(), total=len(samples), desc=f'Classe {label}'):
        img_path = os.path.join(Config.TRAIN_DIR, row['id'] + '.tif')
        img = np.array(Image.open(img_path))
        
        stats[label]['mean'].append(img.mean())
        stats[label]['std'].append(img.std())
        stats[label]['brightness'].append(img.mean() / 255)
        stats[label]['contrast'].append(img.std() / 128)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics = ['mean', 'std', 'brightness', 'contrast']
titles = ['Moyenne des pixels', 'Ecart-type', 'Luminosite', 'Contraste']

for idx, (metric, title) in enumerate(zip(metrics, titles)):
    ax = axes[idx // 2, idx % 2]
    
    data = [stats[0][metric], stats[1][metric]]
    bp = ax.boxplot(data, labels=['Non-Cancer', 'Cancer'], patch_artist=True)
    
    for patch, color in zip(bp['boxes'], Config.COLOR_PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel('Valeur', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Marqueurs de moyenne
    means = [np.mean(d) for d in data]
    ax.scatter([1, 2], means, color='red', marker='D', s=50, zorder=5, label='Moyenne')
    ax.legend()

plt.suptitle('Statistiques des images par classe', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/eda/05_image_statistics.png', 
            dpi=Config.FIGURE_DPI, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 05_image_statistics.png")

# ============================================================
# 2.6 - ANALYSE DE LA REGION CENTRALE (32x32)
# ============================================================

print("\nAnalyse de la region centrale (determine le label)...")

fig, axes = plt.subplots(2, 8, figsize=(20, 6))

for i, label in enumerate([0, 1]):
    samples = df[df['label'] == label].sample(4, random_state=Config.SEED)
    
    for j, (_, row) in enumerate(samples.iterrows()):
        img_path = os.path.join(Config.TRAIN_DIR, row['id'] + '.tif')
        img = np.array(Image.open(img_path))
        
        # Image originale avec rectangle
        axes[i, j * 2].imshow(img)
        axes[i, j * 2].set_title('Original 96x96', fontsize=9)
        axes[i, j * 2].axis('off')
        
        # Rectangle jaune sur la region centrale
        rect = plt.Rectangle((32, 32), 32, 32, fill=False, 
                             edgecolor='yellow', linewidth=2)
        axes[i, j * 2].add_patch(rect)
        
        # Region centrale zoomee
        center = img[32:64, 32:64]
        axes[i, j * 2 + 1].imshow(center)
        axes[i, j * 2 + 1].set_title('Centre 32x32', fontsize=9)
        axes[i, j * 2 + 1].axis('off')
        
        # Bordure coloree
        for spine in axes[i, j * 2 + 1].spines.values():
            spine.set_edgecolor(Config.COLOR_PALETTE[label])
            spine.set_linewidth(3)
            spine.set_visible(True)

fig.text(0.02, 0.75, 'NON-CANCER', fontsize=11, fontweight='bold', 
         color=Config.COLOR_NEGATIVE, rotation=90, va='center')
fig.text(0.02, 0.25, 'CANCER', fontsize=11, fontweight='bold', 
         color=Config.COLOR_POSITIVE, rotation=90, va='center')

plt.suptitle('Analyse de la region centrale (zone qui determine le label)', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/eda/06_center_crop_analysis.png', 
            dpi=Config.FIGURE_DPI, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 06_center_crop_analysis.png")

# ============================================================
# RESUME EDA
# ============================================================

print("\n" + "="*60)
print("RESUME DE L'ANALYSE EXPLORATOIRE (EDA)")
print("="*60)
print(f"""
DATASET
-------
- Total images: {len(df):,}
- Non-Cancer (0): {class_counts[0]:,} ({class_counts[0]/len(df)*100:.1f}%)
- Cancer (1): {class_counts[1]:,} ({class_counts[1]/len(df)*100:.1f}%)
- Taille image: 96 x 96 pixels
- Region label: centre 32 x 32 pixels

OBSERVATIONS
------------
- Dataset legerement desequilibre ({class_counts[0]/len(df)*100:.1f}% vs {class_counts[1]/len(df)*100:.1f}%)
- Variations de coloration H&E entre echantillons
- La region centrale contient l'information diagnostique

DECISIONS TECHNIQUES JUSTIFIEES
-------------------------------
[OK] Focal Loss -> gere le desequilibre des classes
[OK] ColorJitter -> gere les variations de coloration H&E
[OK] RandomRotate90 + Flips -> orientation arbitraire en microscopie
[OK] Normalisation ImageNet -> transfer learning efficace
""")
print("="*60)

print("\n[OK] ETAPE 2 TERMINEE - EDA complet")
print("-> Passer a l'ETAPE 3: Data Augmentation")

# ============================================================
# CELL 3
# ============================================================

# === Definir les couleurs manquantes ===
COLOR_PALETTE = ['#2ecc71', '#e74c3c']
COLOR_POSITIVE = '#e74c3c'
COLOR_NEGATIVE = '#2ecc71'

print("[OK] Couleurs definies")

# ============================================================
# CELL 4
# ============================================================

# ============================================================
# ETAPE 3: DATA AUGMENTATION
# ============================================================
# === Imports manquants ===
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

print("[OK] Albumentations importe")
print("="*60)
print("ETAPE 3: DATA AUGMENTATION")
print("="*60)

# ============================================================
# 3.1 - DEFINIR LES TRANSFORMS ALBUMENTATIONS
# ============================================================

def get_transforms(phase='train', img_size=96):
    """
    Augmentations optimisees pour histopathologie
    - Heavy augmentation pour train
    - Minimal pour val/test
    """
    
    if phase == 'train':
        return A.Compose([
            # === GEOMETRIQUE (orientation arbitraire en microscopie) ===
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Transpose(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.15,
                rotate_limit=45,
                border_mode=cv2.BORDER_REFLECT,
                p=0.5
            ),
            
            # === MORPHOLOGIQUE (variations tissulaires) ===
            A.OneOf([
                A.ElasticTransform(alpha=120, sigma=120*0.05, p=0.5),
                A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.5),
                A.OpticalDistortion(distort_limit=0.3, shift_limit=0.3, p=0.5),
            ], p=0.3),
            
            # === COULEUR (variations coloration H&E) ===
            A.OneOf([
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
                A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.5),
            ], p=0.5),
            
            # === BRUIT (robustesse) ===
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
                A.GaussianBlur(blur_limit=(3, 5), p=0.5),
            ], p=0.2),
            
            # === DROPOUT (regularisation) ===
            A.CoarseDropout(
                max_holes=8, max_height=8, max_width=8,
                min_holes=1, min_height=4, min_width=4,
                fill_value=0, p=0.2
            ),
            
            # === FINAL ===
            A.Resize(img_size, img_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    else:  # val ou test
        return A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])

print("[OK] Transforms definis")

# ============================================================
# 3.2 - VISUALISER LES AUGMENTATIONS
# ============================================================

print("\nVisualisation des augmentations...")

# Prendre une image exemple de chaque classe
fig, axes = plt.subplots(2, 7, figsize=(21, 7))

train_transform = get_transforms('train', 96)

for i, label in enumerate([0, 1]):
    # Prendre une image
    sample = df[df['label'] == label].sample(1, random_state=42).iloc[0]
    img_path = os.path.join(Config.TRAIN_DIR, sample['id'] + '.tif')
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Image originale
    axes[i, 0].imshow(img)
    axes[i, 0].set_title('Original', fontsize=10, fontweight='bold')
    axes[i, 0].axis('off')
    
    # 6 augmentations differentes
    for j in range(1, 7):
        augmented = train_transform(image=img)['image']
        # Denormaliser pour affichage
        aug_img = augmented.permute(1, 2, 0).numpy()
        aug_img = aug_img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        aug_img = np.clip(aug_img, 0, 1)
        
        axes[i, j].imshow(aug_img)
        axes[i, j].set_title(f'Aug {j}', fontsize=10)
        axes[i, j].axis('off')

# Labels de lignes
fig.text(0.02, 0.75, 'NON-CANCER', fontsize=12, fontweight='bold', 
         color=COLOR_NEGATIVE, rotation=90, va='center')
fig.text(0.02, 0.25, 'CANCER', fontsize=12, fontweight='bold', 
         color=COLOR_POSITIVE, rotation=90, va='center')

plt.suptitle('Data Augmentation - Original vs 6 Augmentations', 
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/augmentation/01_augmentation_examples.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 01_augmentation_examples.png")

# ============================================================
# 3.3 - VISUALISER CHAQUE TRANSFORM INDIVIDUELLEMENT
# ============================================================

print("\nVisualisation des transforms individuels...")

# Prendre une image cancer
sample = df[df['label'] == 1].sample(1, random_state=42).iloc[0]
img_path = os.path.join(Config.TRAIN_DIR, sample['id'] + '.tif')
img = cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Definir les transforms individuels
individual_transforms = {
    'Original': A.Compose([]),
    'HorizontalFlip': A.Compose([A.HorizontalFlip(p=1.0)]),
    'VerticalFlip': A.Compose([A.VerticalFlip(p=1.0)]),
    'Rotate90': A.Compose([A.RandomRotate90(p=1.0)]),
    'Transpose': A.Compose([A.Transpose(p=1.0)]),
    'ShiftScaleRotate': A.Compose([A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=1.0)]),
    'ElasticTransform': A.Compose([A.ElasticTransform(alpha=120, sigma=20, p=1.0)]),
    'GridDistortion': A.Compose([A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0)]),
    'ColorJitter': A.Compose([A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=1.0)]),
    'CLAHE': A.Compose([A.CLAHE(clip_limit=4.0, p=1.0)]),
    'GaussNoise': A.Compose([A.GaussNoise(var_limit=(50, 100), p=1.0)]),
    'GaussianBlur': A.Compose([A.GaussianBlur(blur_limit=7, p=1.0)]),
    'CoarseDropout': A.Compose([A.CoarseDropout(max_holes=8, max_height=12, max_width=12, p=1.0)]),
    'HueSaturation': A.Compose([A.HueSaturationValue(hue_shift_limit=30, sat_shift_limit=40, val_shift_limit=30, p=1.0)]),
    'RandomBrightness': A.Compose([A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0)]),
}

n_transforms = len(individual_transforms)
n_cols = 5
n_rows = (n_transforms + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 3))
axes = axes.flatten()

for idx, (name, transform) in enumerate(individual_transforms.items()):
    augmented = transform(image=img)['image']
    axes[idx].imshow(augmented)
    axes[idx].set_title(name, fontsize=10, fontweight='bold')
    axes[idx].axis('off')

# Cacher les axes vides
for idx in range(len(individual_transforms), len(axes)):
    axes[idx].axis('off')

plt.suptitle('Effet de chaque transformation individuelle', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/augmentation/02_individual_transforms.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 02_individual_transforms.png")

# ============================================================
# 3.4 - SPLIT TRAIN/VAL
# ============================================================

print("\n" + "="*60)
print("SPLIT TRAIN/VALIDATION")
print("="*60)

train_df, val_df = train_test_split(
    df, 
    test_size=0.2, 
    random_state=Config.SEED, 
    stratify=df['label']
)

print(f"\nTrain set: {len(train_df):,} images")
print(f"Val set:   {len(val_df):,} images")
print(f"Ratio:     {len(train_df)/len(val_df):.1f}:1")

# Verifier la stratification
print(f"\nStratification:")
print(f"   Train - Non-Cancer: {(train_df['label']==0).sum():,} ({(train_df['label']==0).mean()*100:.1f}%)")
print(f"   Train - Cancer:     {(train_df['label']==1).sum():,} ({(train_df['label']==1).mean()*100:.1f}%)")
print(f"   Val   - Non-Cancer: {(val_df['label']==0).sum():,} ({(val_df['label']==0).mean()*100:.1f}%)")
print(f"   Val   - Cancer:     {(val_df['label']==1).sum():,} ({(val_df['label']==1).mean()*100:.1f}%)")

# Visualiser le split
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Pie chart du split
axes[0].pie([len(train_df), len(val_df)], 
            labels=['Train (80%)', 'Val (20%)'],
            colors=['#3498db', '#e67e22'],
            autopct='%1.1f%%',
            explode=(0, 0.05),
            shadow=True,
            textprops={'fontsize': 12, 'fontweight': 'bold'})
axes[0].set_title('Train/Val Split', fontsize=14, fontweight='bold')

# Distribution dans Train
train_counts = train_df['label'].value_counts().sort_index()
axes[1].bar(['Non-Cancer', 'Cancer'], train_counts.values, color=COLOR_PALETTE, edgecolor='black')
axes[1].set_title(f'Train Set ({len(train_df):,})', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Nombre d\'images')
for i, v in enumerate(train_counts.values):
    axes[1].text(i, v + 500, f'{v:,}', ha='center', fontweight='bold')

# Distribution dans Val
val_counts = val_df['label'].value_counts().sort_index()
axes[2].bar(['Non-Cancer', 'Cancer'], val_counts.values, color=COLOR_PALETTE, edgecolor='black')
axes[2].set_title(f'Val Set ({len(val_df):,})', fontsize=14, fontweight='bold')
axes[2].set_ylabel('Nombre d\'images')
for i, v in enumerate(val_counts.values):
    axes[2].text(i, v + 100, f'{v:,}', ha='center', fontweight='bold')

plt.suptitle('Data Split avec Stratification', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/augmentation/03_train_val_split.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 03_train_val_split.png")

# ============================================================
# RESUME ETAPE 3
# ============================================================

print("\n" + "="*60)
print("RESUME ETAPE 3: DATA AUGMENTATION")
print("="*60)
print("""
AUGMENTATIONS APPLIQUEES (Train uniquement)
-------------------------------------------
[OK] Geometrique: RandomRotate90, Flip H/V, Transpose, ShiftScaleRotate
[OK] Morphologique: ElasticTransform, GridDistortion, OpticalDistortion
[OK] Couleur: ColorJitter, HueSaturation, CLAHE, RandomBrightness
[OK] Bruit: GaussNoise, GaussianBlur
[OK] Regularisation: CoarseDropout

NORMALISATION
-------------
[OK] ImageNet: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]

SPLIT
-----
[OK] Train: 176,020 (80%)
[OK] Val: 44,005 (20%)
[OK] Stratification: proportions conservees
""")
print("="*60)
print("\n[OK] ETAPE 3 TERMINEE - Data Augmentation")
print("-> Passer a l'ETAPE 4: Dataset & DataLoader")

# ============================================================
# CELL 5
# ============================================================

# ============================================================
# ETAPE 4: DATASET & DATALOADER (OPTIMISE)
# ============================================================

print("="*60)
print("ETAPE 4: DATASET & DATALOADER")
print("="*60)

# ============================================================
# 4.1 - CLASSE DATASET OPTIMISEE
# ============================================================

class PCamDataset(torch.utils.data.Dataset):
    """
    Dataset optimise pour Histopathologic Cancer Detection
    - Pre-calcul des chemins (evite os.path.join repetitif)
    - Acces direct aux labels (evite pandas iloc overhead)
    """
    def __init__(self, df, img_dir, transform=None):
        self.transform = transform
        
        # OPTIMISATION: Pre-calculer chemins et labels
        self.image_paths = [os.path.join(img_dir, f"{img_id}.tif") for img_id in df['id'].values]
        self.labels = df['label'].values.astype(np.float32)
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        # Acces direct O(1) - pas de Pandas overhead
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Charger image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Appliquer transforms
        if self.transform:
            image = self.transform(image=image)['image']
        
        return image, torch.tensor(label, dtype=torch.float32)

print("[OK] Classe PCamDataset OPTIMISEE definie")

# ============================================================
# 4.2 - CREER LES DATASETS
# ============================================================

train_transform = get_transforms('train', 96)
val_transform = get_transforms('val', 96)

train_dataset = PCamDataset(train_df, Config.TRAIN_DIR, transform=train_transform)
val_dataset = PCamDataset(val_df, Config.TRAIN_DIR, transform=val_transform)

print(f"\n[OK] Datasets crees:")
print(f"   Train: {len(train_dataset):,} images")
print(f"   Val:   {len(val_dataset):,} images")

# ============================================================
# 4.3 - CREER LES DATALOADERS
# ============================================================

BATCH_SIZE = 64
NUM_WORKERS = 4

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=True
)

val_loader = torch.utils.data.DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

print(f"\n[OK] DataLoaders crees:")
print(f"   Batch size: {BATCH_SIZE}")
print(f"   Train batches: {len(train_loader):,}")
print(f"   Val batches:   {len(val_loader):,}")

# ============================================================
# 4.4 - VERIFIER UN BATCH
# ============================================================

print("\nVerification d'un batch...")

images, labels = next(iter(train_loader))

print(f"\n[OK] Batch shape:")
print(f"   Images: {images.shape}")
print(f"   Labels: {labels.shape}")
print(f"   Labels distribution: {labels.sum().item():.0f} cancer / {len(labels)} total")

# ============================================================
# 4.5 - VISUALISER UN BATCH
# ============================================================

print("\nVisualisation d'un batch...")

fig, axes = plt.subplots(4, 8, figsize=(20, 10))
axes = axes.flatten()

for i in range(32):
    img = images[i].permute(1, 2, 0).numpy()
    img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img = np.clip(img, 0, 1)
    
    axes[i].imshow(img)
    label = int(labels[i].item())
    color = COLOR_POSITIVE if label == 1 else COLOR_NEGATIVE
    title = 'Cancer' if label == 1 else 'Non-Cancer'
    axes[i].set_title(title, fontsize=9, color=color, fontweight='bold')
    axes[i].axis('off')

plt.suptitle(f'Batch de {BATCH_SIZE} images (affichage: 32)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/augmentation/04_sample_batch.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 04_sample_batch.png")

# ============================================================
# RESUME
# ============================================================

print("\n" + "="*60)
print("RESUME ETAPE 4")
print("="*60)
print(f"""
OPTIMISATIONS APPLIQUEES
------------------------
[OK] Pre-calcul des chemins d'images (list)
[OK] Pre-calcul des labels (numpy array)
[OK] Acces O(1) au lieu de pandas.iloc

DATASET
-------
[OK] Train: {len(train_dataset):,} images
[OK] Val:   {len(val_dataset):,} images

DATALOADER
----------
[OK] Batch size: {BATCH_SIZE}
[OK] Train batches: {len(train_loader):,}
[OK] Val batches:   {len(val_loader):,}
[OK] Num workers: {NUM_WORKERS}
[OK] Pin memory: True
""")
print("="*60)
print("\n[OK] ETAPE 4 TERMINEE")
print("-> Passer a l'ETAPE 5: Model & Loss")

# ============================================================
# CELL 6
# ============================================================

# ============================================================
# ETAPE 5: MODEL & LOSS
# ============================================================

import timm

print("="*60)
print("ETAPE 5: MODEL & LOSS")
print("="*60)

# ============================================================
# 5.1 - FOCAL LOSS (pour classes desequilibrees)
# ============================================================

class FocalLoss(nn.Module):
    """
    Focal Loss pour classification desequilibree
    Paper: https://arxiv.org/abs/1708.02002
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        # Fix dimensions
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

print("[OK] FocalLoss definie")

# ============================================================
# 5.2 - MODELE AVEC RESIDUAL HEAD
# ============================================================

class ResidualHead(nn.Module):
    """Classification head avec connexion residuelle"""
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
    ConvNeXt-Tiny avec Residual Head
    - Backbone: ConvNeXt-Tiny (robuste au bruit)
    - Head: Custom avec residual connection
    """
    def __init__(self, model_name='convnext_tiny', pretrained=True, dropout=0.3):
        super().__init__()
        
        # Backbone
        self.backbone = timm.create_model(
            model_name, 
            pretrained=pretrained, 
            num_classes=0,  # Enlever le classifier
            drop_rate=dropout
        )
        
        # Nombre de features
        self.num_features = self.backbone.num_features
        
        # Custom head
        self.head = ResidualHead(self.num_features, hidden_dim=256, dropout=dropout)
        
    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)

print("[OK] CancerClassifier defini")

# ============================================================
# 5.3 - CREER LE MODELE
# ============================================================

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n[OK] Device: {device}")

model = CancerClassifier(model_name='convnext_tiny', pretrained=True, dropout=0.3)
model = model.to(device)

# Compter les parametres
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\n[OK] Model cree: ConvNeXt-Tiny")
print(f"   Backbone features: {model.num_features}")
print(f"   Total params: {total_params:,}")
print(f"   Trainable params: {trainable_params:,}")

# ============================================================
# 5.4 - LOSS, OPTIMIZER, SCHEDULER
# ============================================================

# Loss
criterion = FocalLoss(alpha=0.25, gamma=2.0)
print(f"\n[OK] Loss: FocalLoss (alpha=0.25, gamma=2.0)")

# Optimizer
LR = 1e-4
WEIGHT_DECAY = 1e-5

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    betas=(0.9, 0.999)
)
print(f"[OK] Optimizer: AdamW (lr={LR}, wd={WEIGHT_DECAY})")

# Scheduler
EPOCHS = 15
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, 
    T_max=EPOCHS * len(train_loader),
    eta_min=1e-7
)
print(f"[OK] Scheduler: CosineAnnealingLR (T_max={EPOCHS * len(train_loader):,})")

# Mixed Precision
scaler = torch.cuda.amp.GradScaler()
print(f"[OK] Mixed Precision: Enabled (AMP)")

# ============================================================
# 5.5 - TEST FORWARD PASS
# ============================================================

print("\nTest forward pass...")

model.eval()
with torch.no_grad():
    test_batch = images[:8].to(device)
    test_output = model(test_batch)
    test_probs = torch.sigmoid(test_output)

print(f"[OK] Input shape:  {test_batch.shape}")
print(f"[OK] Output shape: {test_output.shape}")
print(f"[OK] Probabilities: {test_probs.squeeze()[:4].cpu().numpy()}")

# ============================================================
# 5.6 - VISUALISER L'ARCHITECTURE
# ============================================================

print("\n" + "="*60)
print("ARCHITECTURE DU MODELE")
print("="*60)
print("""
ConvNeXt-Tiny (Backbone)
------------------------
Input: [B, 3, 96, 96]
   |
   v
Stage 1: 96 channels, 3 blocks
   |
   v  
Stage 2: 192 channels, 3 blocks
   |
   v
Stage 3: 384 channels, 9 blocks
   |
   v
Stage 4: 768 channels, 3 blocks
   |
   v
Global Average Pooling
   |
   v
Output: [B, 768]

Residual Head
-------------
Input: [B, 768]
   |
   +---> FC(768, 256) -> BN -> GELU -> Dropout
   |         |
   |         v
   |     FC(256, 256) -> BN
   |         |
   +------>  + (Residual)
             |
             v
         GELU -> Dropout -> FC(256, 1)
             |
             v
Output: [B, 1] (logits)
""")

# ============================================================
# RESUME ETAPE 5
# ============================================================

print("="*60)
print("RESUME ETAPE 5: MODEL & LOSS")
print("="*60)
print(f"""
MODEL
-----
[OK] Architecture: ConvNeXt-Tiny + ResidualHead
[OK] Pretrained: ImageNet
[OK] Total params: {total_params:,}
[OK] Dropout: 0.3

LOSS
----
[OK] FocalLoss (alpha=0.25, gamma=2.0)
[OK] Gere le desequilibre 59.5%/40.5%

OPTIMIZER
---------
[OK] AdamW (lr=1e-4, wd=1e-5)

SCHEDULER
---------
[OK] CosineAnnealingLR

MIXED PRECISION
---------------
[OK] AMP enabled (2x faster, less VRAM)
""")
print("="*60)
print("\n[OK] ETAPE 5 TERMINEE")
print("-> Passer a l'ETAPE 6: Training Loop")

# ============================================================
# CELL 7
# ============================================================

# ============================================================
# ETAPE 6: TRAINING LOOP (50 EPOCHS)
# ============================================================
import torch.nn.functional as F

print("[OK] F (torch.nn.functional) importe")

from huggingface_hub import HfApi, login, create_repo, upload_file
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import time
import json

print("="*60)
print("ETAPE 6: TRAINING LOOP")
print("="*60)

# ============================================================
# 6.1 - HYPERPARAMETRES
# ============================================================

EPOCHS = 50           # 50 epochs pour convergence complete
LR = 1e-4
WEIGHT_DECAY = 1e-5
PATIENCE = 10         # Early stopping patience

print(f"\n[CONFIG]")
print(f"   Epochs: {EPOCHS}")
print(f"   Learning Rate: {LR}")
print(f"   Weight Decay: {WEIGHT_DECAY}")
print(f"   Early Stopping Patience: {PATIENCE}")

# ============================================================
# 6.2 - HUGGING FACE SETUP
# ============================================================

HF_TOKEN = "token"
HF_REPO = "Cancer_pathos"

try:
    login(token=HF_TOKEN)
    api = HfApi()
    username = api.whoami(token=HF_TOKEN)['name']
    repo_id = f"{username}/{HF_REPO}"
    
    create_repo(repo_id=repo_id, token=HF_TOKEN, private=False, exist_ok=True)
    print(f"\n[OK] HuggingFace: https://huggingface.co/{repo_id}")
except Exception as e:
    print(f"\n[WARNING] HuggingFace setup failed: {e}")
    repo_id = None

# ============================================================
# 6.3 - REINITIALISER OPTIMIZER ET SCHEDULER (pour 50 epochs)
# ============================================================

# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    betas=(0.9, 0.999)
)

# Scheduler (T_max = 50 epochs * batches)
T_MAX = EPOCHS * len(train_loader)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, 
    T_max=T_MAX,
    eta_min=1e-7
)

# Scaler pour Mixed Precision
scaler = torch.cuda.amp.GradScaler()

print(f"\n[OK] Optimizer: AdamW (lr={LR})")
print(f"[OK] Scheduler: CosineAnnealingLR (T_max={T_MAX:,})")
print(f"[OK] Mixed Precision: Enabled")

# ============================================================
# 6.4 - TRAINING FUNCTIONS
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, epoch):
    model.train()
    
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(loader, desc=f'Epoch {epoch:02d}/{EPOCHS} [TRAIN]')
    
    for batch_idx, (images, labels) in enumerate(pbar):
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


print("[OK] Training functions definies")

# ============================================================
# 6.5 - TRAINING HISTORY
# ============================================================

history = {
    'train_loss': [], 'val_loss': [],
    'train_acc': [], 'val_acc': [],
    'train_auc': [], 'val_auc': [],
    'lr': []
}

# ============================================================
# 6.6 - TRAINING LOOP
# ============================================================

best_auc = 0.0
best_acc = 0.0
best_epoch = 0
best_model_path = None
patience_counter = 0

print(f"\n{'='*60}")
print(f"TRAINING START: {EPOCHS} epochs")
print(f"{'='*60}")
print(f"Train batches: {len(train_loader):,}")
print(f"Val batches: {len(val_loader):,}")
print(f"Total steps: {T_MAX:,}")
print(f"{'='*60}\n")

start_time = time.time()

for epoch in range(1, EPOCHS + 1):
    epoch_start = time.time()
    
    # === TRAIN ===
    train_loss, train_acc, train_auc = train_one_epoch(
        model, train_loader, criterion, optimizer, scheduler, scaler, device, epoch
    )
    
    # === VALIDATE ===
    val_loss, val_acc, val_auc, val_preds, val_labels = validate(
        model, val_loader, criterion, device
    )
    
    # Get current LR
    current_lr = scheduler.get_last_lr()[0]
    
    # Save history
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_acc'].append(train_acc)
    history['val_acc'].append(val_acc)
    history['train_auc'].append(train_auc)
    history['val_auc'].append(val_auc)
    history['lr'].append(current_lr)
    
    # Epoch time
    epoch_time = time.time() - epoch_start
    elapsed_time = time.time() - start_time
    eta = (elapsed_time / epoch) * (EPOCHS - epoch)
    
    # === PRINT RESULTS ===
    print(f"\n{'='*60}")
    print(f"Epoch {epoch:02d}/{EPOCHS} | Time: {epoch_time:.0f}s | ETA: {eta/60:.0f}min")
    print(f"{'='*60}")
    print(f"  TRAIN | Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | AUC: {train_auc:.4f}")
    print(f"  VAL   | Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | AUC: {val_auc:.4f}")
    print(f"  LR: {current_lr:.2e}")
    
    # === SAVE BEST MODEL ===
    if val_auc > best_auc:
        best_auc = val_auc
        best_acc = val_acc
        best_epoch = epoch
        patience_counter = 0
        
        # Save locally
        best_model_path = f'{Config.OUTPUT_DIR}/models/best_model.pth'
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
        print(f"  >>> Model saved: {best_model_path}")
        
        # Upload to HuggingFace
        if repo_id:
            try:
                upload_file(
                    path_or_fileobj=best_model_path,
                    path_in_repo=f"models/best_model_epoch{epoch:02d}_auc{val_auc:.4f}.pth",
                    repo_id=repo_id,
                    token=HF_TOKEN
                )
                print(f"  >>> Uploaded to HuggingFace!")
            except Exception as e:
                print(f"  [HF Error] {e}")
    else:
        patience_counter += 1
        print(f"\n  No improvement. Patience: {patience_counter}/{PATIENCE}")
        
        if patience_counter >= PATIENCE:
            print(f"\n{'='*60}")
            print(f"EARLY STOPPING at epoch {epoch}")
            print(f"No improvement for {PATIENCE} consecutive epochs.")
            print(f"{'='*60}")
            break

# ============================================================
# 6.7 - TRAINING COMPLETE
# ============================================================

total_time = time.time() - start_time

print(f"\n{'='*60}")
print(f"TRAINING COMPLETE!")
print(f"{'='*60}")
print(f"  Total epochs: {len(history['train_loss'])}")
print(f"  Total time: {total_time/60:.1f} minutes ({total_time/3600:.1f} hours)")
print(f"  Best epoch: {best_epoch}")
print(f"  Best AUC: {best_auc:.4f}")
print(f"  Best Acc: {best_acc:.4f}")
print(f"  Model path: {best_model_path}")
if repo_id:
    print(f"  HuggingFace: https://huggingface.co/{repo_id}")
print(f"{'='*60}")

# ============================================================
# 6.8 - PLOT TRAINING CURVES
# ============================================================

print("\nGenerating training curves...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

epochs_range = range(1, len(history['train_loss']) + 1)

# === Loss ===
axes[0, 0].plot(epochs_range, history['train_loss'], 'b-', label='Train', linewidth=2)
axes[0, 0].plot(epochs_range, history['val_loss'], 'r-', label='Val', linewidth=2)
axes[0, 0].axvline(x=best_epoch, color='g', linestyle='--', alpha=0.7, label=f'Best: {best_epoch}')
axes[0, 0].set_title('Loss', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# === Accuracy ===
axes[0, 1].plot(epochs_range, history['train_acc'], 'b-', label='Train', linewidth=2)
axes[0, 1].plot(epochs_range, history['val_acc'], 'r-', label='Val', linewidth=2)
axes[0, 1].axhline(y=best_acc, color='g', linestyle='--', alpha=0.7, label=f'Best: {best_acc:.4f}')
axes[0, 1].set_title('Accuracy', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# === AUC ===
axes[1, 0].plot(epochs_range, history['train_auc'], 'b-', label='Train', linewidth=2)
axes[1, 0].plot(epochs_range, history['val_auc'], 'r-', label='Val', linewidth=2)
axes[1, 0].axhline(y=best_auc, color='g', linestyle='--', alpha=0.7, label=f'Best: {best_auc:.4f}')
axes[1, 0].set_title('AUC-ROC', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('AUC')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# === Learning Rate ===
axes[1, 1].plot(epochs_range, history['lr'], 'g-', linewidth=2)
axes[1, 1].set_title('Learning Rate (Cosine Annealing)', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Learning Rate')
axes[1, 1].set_yscale('log')
axes[1, 1].grid(True, alpha=0.3)

plt.suptitle(f'Training History | Best AUC: {best_auc:.4f} @ Epoch {best_epoch}', 
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/training/01_training_curves.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 01_training_curves.png")

# === Loss Landscape ===
fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(history['train_loss'], history['val_loss'], 
                     c=epochs_range, cmap='viridis', s=100, edgecolors='black')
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
plt.savefig(f'{Config.OUTPUT_DIR}/figures/training/02_generalization_gap.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 02_generalization_gap.png")

# ============================================================
# 6.9 - SAVE HISTORY
# ============================================================

history_path = f'{Config.OUTPUT_DIR}/logs/training_history.json'
with open(history_path, 'w') as f:
    json.dump(history, f, indent=4)
print(f"[OK] History saved: {history_path}")

# Upload history to HuggingFace
if repo_id:
    try:
        upload_file(
            path_or_fileobj=history_path,
            path_in_repo="logs/training_history.json",
            repo_id=repo_id,
            token=HF_TOKEN
        )
        print("[OK] History uploaded to HuggingFace")
    except:
        pass

# ============================================================
# RESUME ETAPE 6
# ============================================================

print("\n" + "="*60)
print("RESUME ETAPE 6: TRAINING")
print("="*60)
print(f"""
CONFIGURATION
-------------
[OK] Epochs: {EPOCHS} (ran {len(history['train_loss'])})
[OK] Batch size: 64
[OK] Learning rate: {LR} -> 1e-7 (cosine)
[OK] Early stopping: patience={PATIENCE}

RESULTS
-------
[OK] Best Epoch: {best_epoch}
[OK] Best AUC: {best_auc:.4f}
[OK] Best Accuracy: {best_acc:.4f}
[OK] Total time: {total_time/60:.1f} min

SAVED
-----
[OK] Model: {best_model_path}
[OK] History: {history_path}
[OK] Curves: 01_training_curves.png, 02_generalization_gap.png
""")
if repo_id:
    print(f"[OK] HuggingFace: https://huggingface.co/{repo_id}")
print("="*60)
print("\n[OK] ETAPE 6 TERMINEE")
print("-> Passer a l'ETAPE 7: Evaluation & Grad-CAM")

# ============================================================
# CELL 8
# ============================================================

# ============================================================
# REPRISE ENTRAINEMENT DEPUIS HUGGINGFACE (EPOCH 30 -> 50)
# ============================================================

# === IMPORTS ===
import os, numpy as np, pandas as pd, time, json
import torch, torch.nn as nn, torch.nn.functional as F, timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
from huggingface_hub import login, upload_file, hf_hub_download, list_repo_files
import matplotlib.pyplot as plt

# === SEED ===
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)

# === CONFIG ===
class Config:
    SEED = 42
    TRAIN_DIR = '/kaggle/input/histopathologic-cancer-detection/train'
    LABELS_PATH = '/kaggle/input/histopathologic-cancer-detection/train_labels.csv'
    OUTPUT_DIR = '/kaggle/working/outputs'

# Creer dossiers
for d in ['outputs/models', 'outputs/logs', 'outputs/figures/training']:
    os.makedirs(f'/kaggle/working/{d}', exist_ok=True)

device = torch.device('cuda')
print(f"[OK] Device: {device} - {torch.cuda.get_device_name(0)}")

# === HUGGINGFACE ===
HF_TOKEN = "token"
repo_id = "hakim78/Cancer_pathos"
login(token=HF_TOKEN)

# === CHARGER DATASET ===
print("\n[1/4] Chargement dataset...")
df = pd.read_csv(Config.LABELS_PATH)
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

def get_transforms(phase='train'):
    if phase == 'train':
        return A.Compose([
            A.RandomRotate90(p=0.5), A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.Transpose(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=45, border_mode=cv2.BORDER_REFLECT, p=0.5),
            A.OneOf([A.ElasticTransform(alpha=120, sigma=6, p=0.5), A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.5)], p=0.3),
            A.OneOf([A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
                     A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
                     A.CLAHE(clip_limit=4.0, p=0.5)], p=0.5),
            A.OneOf([A.GaussNoise(var_limit=(10, 50), p=0.5), A.GaussianBlur(blur_limit=(3, 5), p=0.5)], p=0.2),
            A.CoarseDropout(max_holes=8, max_height=8, max_width=8, p=0.2),
            A.Resize(96, 96), A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()
        ])
    return A.Compose([A.Resize(96, 96), A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()])

class PCamDataset(torch.utils.data.Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.transform = transform
        self.image_paths = [os.path.join(img_dir, f"{i}.tif") for i in df['id'].values]
        self.labels = df['label'].values.astype(np.float32)
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(self.image_paths[idx]), cv2.COLOR_BGR2RGB)
        if self.transform: img = self.transform(image=img)['image']
        return img, torch.tensor(self.labels[idx], dtype=torch.float32)

train_loader = torch.utils.data.DataLoader(PCamDataset(train_df, Config.TRAIN_DIR, get_transforms('train')),
                                           batch_size=64, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
val_loader = torch.utils.data.DataLoader(PCamDataset(val_df, Config.TRAIN_DIR, get_transforms('val')),
                                         batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
print(f"[OK] Train: {len(train_loader):,} batches | Val: {len(val_loader):,} batches")

# === ARCHITECTURE ===
print("\n[2/4] Creation architecture...")

class ResidualHead(nn.Module):
    def __init__(self, in_features, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(in_features, hidden_dim), nn.BatchNorm1d(hidden_dim)
        self.fc2, self.bn2 = nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim)
        self.fc_out, self.dropout, self.gelu = nn.Linear(hidden_dim, 1), nn.Dropout(dropout), nn.GELU()
        self.shortcut = nn.Linear(in_features, hidden_dim)
    def forward(self, x):
        identity = self.shortcut(x)
        out = self.dropout(self.gelu(self.bn1(self.fc1(x))))
        out = self.gelu(self.bn2(self.fc2(out)) + identity)
        return self.fc_out(self.dropout(out))

class CancerClassifier(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model('convnext_tiny', pretrained=pretrained, num_classes=0, drop_rate=0.3)
        self.head = ResidualHead(self.backbone.num_features)
    def forward(self, x): return self.head(self.backbone(x))

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma
    def forward(self, inputs, targets):
        targets = targets.unsqueeze(1) if targets.dim() == 1 else targets
        inputs = inputs.unsqueeze(1) if inputs.dim() == 1 else inputs
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce)
        return (self.alpha * (1 - pt) ** self.gamma * bce).mean()

# === TELECHARGER MODELE EPOCH 29 ===
print("\n[3/4] Telechargement modele epoch 29...")
model_path = hf_hub_download(repo_id=repo_id, filename="models/best_model_epoch29_auc0.9975.pth", token=HF_TOKEN)
checkpoint = torch.load(model_path, map_location=device, weights_only=False)

model = CancerClassifier(pretrained=False)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)

history = checkpoint.get('history', {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[], 'train_auc':[], 'val_auc':[], 'lr':[]})
start_epoch = 30  # Reprendre a 30
best_auc = checkpoint.get('val_auc', 0.9975)
best_acc = checkpoint.get('val_acc', 0.98)

print(f"[OK] Modele charge - Epoch 29 - AUC: {best_auc:.4f}")

# === TRAINING SETUP ===
EPOCHS = 50
PATIENCE = 10
criterion = FocalLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS*len(train_loader), eta_min=1e-7)

# Avancer scheduler
for _ in range((start_epoch-1) * len(train_loader)):
    scheduler.step()
print(f"[OK] Scheduler a LR: {scheduler.get_last_lr()[0]:.2e}")

scaler = torch.cuda.amp.GradScaler()

# === TRAINING FUNCTIONS ===
def train_epoch(model, loader, epoch):
    model.train()
    loss_sum, preds, labels = 0, [], []
    for imgs, lbls in tqdm(loader, desc=f'Epoch {epoch:02d}/50 [TRAIN]'):
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            out = model(imgs).squeeze(1)
            loss = criterion(out, lbls)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        loss_sum += loss.item() * imgs.size(0)
        preds.extend(torch.sigmoid(out).detach().cpu().numpy())
        labels.extend(lbls.cpu().numpy())
    return loss_sum/len(loader.dataset), accuracy_score(labels, (np.array(preds)>0.5).astype(int)), roc_auc_score(labels, preds)

@torch.no_grad()
def val_epoch(model, loader):
    model.eval()
    loss_sum, preds, labels = 0, [], []
    for imgs, lbls in tqdm(loader, desc='Validation'):
        imgs, lbls = imgs.to(device), lbls.to(device)
        with torch.cuda.amp.autocast():
            out = model(imgs).squeeze(1)
            loss = criterion(out, lbls)
        loss_sum += loss.item() * imgs.size(0)
        preds.extend(torch.sigmoid(out).cpu().numpy())
        labels.extend(lbls.cpu().numpy())
    return loss_sum/len(loader.dataset), accuracy_score(labels, (np.array(preds)>0.5).astype(int)), roc_auc_score(labels, preds), np.array(preds), np.array(labels)

# === TRAINING LOOP ===
print(f"\n[4/4] TRAINING: Epoch {start_epoch} -> {EPOCHS}")
print("="*60)

patience_counter = 0
best_model_path = f'{Config.OUTPUT_DIR}/models/best_model.pth'
start_time = time.time()

for epoch in range(start_epoch, EPOCHS + 1):
    t0 = time.time()
    train_loss, train_acc, train_auc = train_epoch(model, train_loader, epoch)
    val_loss, val_acc, val_auc, _, _ = val_epoch(model, val_loader)
    lr = scheduler.get_last_lr()[0]
    
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['train_acc'].append(train_acc)
    history['val_acc'].append(val_acc)
    history['train_auc'].append(train_auc)
    history['val_auc'].append(val_auc)
    history['lr'].append(lr)
    
    eta = (time.time()-start_time)/(epoch-start_epoch+1)*(EPOCHS-epoch)/60
    print(f"\nEpoch {epoch:02d}/{EPOCHS} | {time.time()-t0:.0f}s | ETA: {eta:.0f}min")
    print(f"  TRAIN | Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | AUC: {train_auc:.4f}")
    print(f"  VAL   | Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | AUC: {val_auc:.4f} | LR: {lr:.2e}")
    
    if val_auc > best_auc:
        best_auc, best_acc, patience_counter = val_auc, val_acc, 0
        torch.save({'epoch':epoch, 'model_state_dict':model.state_dict(), 'optimizer_state_dict':optimizer.state_dict(),
                    'val_auc':val_auc, 'val_acc':val_acc, 'history':history}, best_model_path)
        print(f"  >>> NEW BEST! AUC: {val_auc:.4f}")
        try:
            upload_file(path_or_fileobj=best_model_path, path_in_repo=f"models/best_model_epoch{epoch:02d}_auc{val_auc:.4f}.pth",
                       repo_id=repo_id, token=HF_TOKEN)
            print(f"  >>> Uploaded to HuggingFace!")
        except Exception as e: print(f"  [HF] {e}")
    else:
        patience_counter += 1
        print(f"  No improvement. Patience: {patience_counter}/{PATIENCE}")
        if patience_counter >= PATIENCE:
            print(f"\n[EARLY STOPPING] Epoch {epoch}")
            break

print(f"\n{'='*60}")
print(f"TRAINING COMPLETE! Best AUC: {best_auc:.4f}")
print(f"{'='*60}")

# ============================================================
# CELL 9
# ============================================================

# ============================================================
# ETAPE 7: EVALUATION COMPLETE (VERSION PRO - CORRIGEE)
# ============================================================

# === IMPORTS COMPLETS ===
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn.functional as F
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    accuracy_score, f1_score, roc_auc_score, brier_score_loss
)
from sklearn.calibration import calibration_curve
from sklearn.manifold import TSNE

# Plotly pour 3D interactif
try:
    import plotly.express as px
    import plotly.graph_objects as go
except:
    !pip install -q plotly
    import plotly.express as px
    import plotly.graph_objects as go

print("="*60)
print("ETAPE 7: EVALUATION COMPLETE (VERSION PRO)")
print("="*60)

# === CHARGER LE MEILLEUR MODELE ===
print("\n[1/12] Chargement du meilleur modele...")

best_model_path = f'{Config.OUTPUT_DIR}/models/best_model.pth'
checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)

model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

best_epoch = checkpoint.get('epoch', 'N/A')
best_auc_saved = checkpoint.get('val_auc', 0)
best_acc_saved = checkpoint.get('val_acc', 0)

print(f"[OK] Best model: Epoch {best_epoch}, AUC {best_auc_saved:.4f}")

# ============================================================
# PARTIE 1: PREDICTIONS AVEC EXTRACTION DE FEATURES (HOOK)
# ============================================================

print("\n[2/12] Predictions avec extraction de features (Hook method)...")

all_preds = []
all_labels = []
all_probs = []
features_list = []  # Pour t-SNE

# === HOOK POUR CAPTURER LES FEATURES ===
def hook_fn(module, input, output):
    """Capture les features entrant dans la head"""
    features_list.append(input[0].detach().cpu().numpy())

# Enregistrer le hook sur la head
handle = model.head.register_forward_hook(hook_fn)

model.eval()
with torch.no_grad():
    for images, labels in tqdm(val_loader, desc="Predicting"):
        images = images.to(device)
        
        with torch.cuda.amp.autocast():
            # Forward normal - le hook capture les features automatiquement
            outputs = model(images).squeeze(1)
        
        probs = torch.sigmoid(outputs).cpu().numpy()
        preds = (probs > 0.5).astype(int)
        
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

# Retirer le hook
handle.remove()

# Concatener les features
all_features = np.concatenate(features_list)

all_probs = np.array(all_probs)
all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

print(f"[OK] Predictions: {len(all_preds):,} samples")
print(f"[OK] Features shape: {all_features.shape}")

# ============================================================
# PARTIE 2: TEST TIME AUGMENTATION (TTA)
# ============================================================

print("\n[3/12] Test Time Augmentation (TTA)...")

# TTA transforms
tta_transforms = [
    A.Compose([A.Resize(96, 96), A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()]),
    A.Compose([A.HorizontalFlip(p=1.0), A.Resize(96, 96), A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()]),
    A.Compose([A.VerticalFlip(p=1.0), A.Resize(96, 96), A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()]),
    A.Compose([A.RandomRotate90(p=1.0), A.Resize(96, 96), A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()]),
    A.Compose([A.Transpose(p=1.0), A.Resize(96, 96), A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()]),
]

# Dataset pour TTA
class TTADataset(torch.utils.data.Dataset):
    def __init__(self, df, img_dir, transforms_list):
        self.image_paths = [os.path.join(img_dir, f"{i}.tif") for i in df['id'].values]
        self.labels = df['label'].values.astype(np.float32)
        self.transforms_list = transforms_list
        
    def __len__(self): 
        return len(self.labels)
    
    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(self.image_paths[idx]), cv2.COLOR_BGR2RGB)
        augmented_images = [t(image=img)['image'] for t in self.transforms_list]
        return torch.stack(augmented_images), torch.tensor(self.labels[idx], dtype=torch.float32)

tta_dataset = TTADataset(val_df, Config.TRAIN_DIR, tta_transforms)
tta_loader = torch.utils.data.DataLoader(tta_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

tta_probs = []
tta_labels = []

model.eval()
with torch.no_grad():
    for images_batch, labels in tqdm(tta_loader, desc="TTA Inference"):
        batch_size, n_tta = images_batch.shape[:2]
        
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

tta_probs = np.array(tta_probs)
tta_labels = np.array(tta_labels)
tta_preds = (tta_probs > 0.5).astype(int)

# Comparer Standard vs TTA
auc_standard = roc_auc_score(all_labels, all_probs)
auc_tta = roc_auc_score(tta_labels, tta_probs)
acc_standard = accuracy_score(all_labels, all_preds)
acc_tta = accuracy_score(tta_labels, tta_preds)

print(f"\n[OK] TTA Results:")
print(f"   Standard AUC: {auc_standard:.4f} -> TTA AUC: {auc_tta:.4f} ({'+' if auc_tta > auc_standard else ''}{(auc_tta-auc_standard)*100:.3f}%)")
print(f"   Standard Acc: {acc_standard:.4f} -> TTA Acc: {acc_tta:.4f}")

# Utiliser TTA pour le reste
final_probs = tta_probs
final_preds = tta_preds
final_labels = tta_labels

# ============================================================
# PARTIE 3: METRIQUES
# ============================================================

print("\n[4/12] Calcul des metriques...")

accuracy = accuracy_score(final_labels, final_preds)
f1 = f1_score(final_labels, final_preds)
auc_score_final = roc_auc_score(final_labels, final_probs)
brier = brier_score_loss(final_labels, final_probs)

cm = confusion_matrix(final_labels, final_preds)
tn, fp, fn, tp = cm.ravel()

print(f"\n{'='*50}")
print(f"METRIQUES FINALES (avec TTA)")
print(f"{'='*50}")
print(f"   Accuracy:     {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"   F1-Score:     {f1:.4f}")
print(f"   AUC-ROC:      {auc_score_final:.4f}")
print(f"   Brier Score:  {brier:.4f}")
print(f"{'='*50}")

# ============================================================
# PARTIE 4: CONFUSION MATRIX
# ============================================================

print("\n[5/12] Confusion Matrix...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Non-Cancer', 'Cancer'],
            yticklabels=['Non-Cancer', 'Cancer'],
            annot_kws={'size': 16, 'weight': 'bold'})
axes[0].set_xlabel('Predicted', fontsize=12)
axes[0].set_ylabel('Actual', fontsize=12)
axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')

cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Blues', ax=axes[1],
            xticklabels=['Non-Cancer', 'Cancer'],
            yticklabels=['Non-Cancer', 'Cancer'],
            annot_kws={'size': 14, 'weight': 'bold'})
axes[1].set_xlabel('Predicted', fontsize=12)
axes[1].set_ylabel('Actual', fontsize=12)
axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')

plt.suptitle(f'Confusion Matrix (TTA) | Accuracy: {accuracy:.4f}', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/evaluation/01_confusion_matrix.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 01_confusion_matrix.png")

# ============================================================
# PARTIE 5: ROC CURVE
# ============================================================

print("\n[6/12] ROC Curve...")

fpr, tpr, thresholds_roc = roc_curve(final_labels, final_probs)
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
axes[0].set_title('ROC Curve (with TTA)', fontsize=14, fontweight='bold')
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
plt.savefig(f'{Config.OUTPUT_DIR}/figures/evaluation/02_roc_curve.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 02_roc_curve.png")

# ============================================================
# PARTIE 6: PRECISION-RECALL CURVE
# ============================================================

print("\n[7/12] Precision-Recall Curve...")

precision, recall, thresholds_pr = precision_recall_curve(final_labels, final_probs)
ap_score = average_precision_score(final_labels, final_probs)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(recall, precision, 'b-', linewidth=2, label=f'PR Curve (AP = {ap_score:.4f})')
ax.fill_between(recall, precision, alpha=0.3)
ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curve (with TTA)', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/evaluation/03_precision_recall_curve.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 03_precision_recall_curve.png")

# ============================================================
# PARTIE 7: CALIBRATION CURVE
# ============================================================

print("\n[8/12] Calibration Curve...")

prob_true, prob_pred = calibration_curve(final_labels, final_probs, n_bins=10, strategy='uniform')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
axes[0].plot(prob_pred, prob_true, 'b-o', linewidth=2, markersize=8, label=f'Model (Brier={brier:.4f})')
axes[0].fill_between(prob_pred, prob_true, prob_pred, alpha=0.3)
axes[0].set_xlabel('Mean Predicted Probability', fontsize=12)
axes[0].set_ylabel('Fraction of Positives', fontsize=12)
axes[0].set_title('Calibration Curve', fontsize=14, fontweight='bold')
axes[0].legend(loc='lower right')
axes[0].grid(True, alpha=0.3)

axes[1].hist(final_probs[final_labels == 0], bins=50, alpha=0.6, label='Non-Cancer', color='#2ecc71')
axes[1].hist(final_probs[final_labels == 1], bins=50, alpha=0.6, label='Cancer', color='#e74c3c')
axes[1].set_xlabel('Predicted Probability', fontsize=12)
axes[1].set_ylabel('Count', fontsize=12)
axes[1].set_title('Prediction Distribution', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle(f'Model Calibration | Brier Score: {brier:.4f}', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/evaluation/04_calibration_curve.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 04_calibration_curve.png")

# ============================================================
# PARTIE 8: t-SNE 2D ET 3D
# ============================================================

print("\n[9/12] t-SNE Feature Visualization...")

# Sous-echantillonner
n_samples_tsne = 5000
indices = np.random.choice(len(all_features), min(n_samples_tsne, len(all_features)), replace=False)
features_sample = all_features[indices]
labels_sample = all_labels[indices]
probs_sample = all_probs[indices]

print(f"   Running t-SNE on {len(features_sample):,} samples...")

# t-SNE 2D
tsne_2d = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
features_2d = tsne_2d.fit_transform(features_sample)

# t-SNE 3D
tsne_3d = TSNE(n_components=3, random_state=42, perplexity=30, n_iter=1000)
features_3d = tsne_3d.fit_transform(features_sample)

print("[OK] t-SNE complete!")

# t-SNE 2D Plot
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
plt.savefig(f'{Config.OUTPUT_DIR}/figures/evaluation/05_tsne_2d.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 05_tsne_2d.png")

# t-SNE 3D Interactive
print("\n[10/12] t-SNE 3D Interactive...")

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
fig_3d.write_html(f'{Config.OUTPUT_DIR}/figures/evaluation/06_tsne_3d.html')
fig_3d.show()
print("[OK] Saved: 06_tsne_3d.html (Interactive!)")

# ============================================================
# PARTIE 9: ERROR ANALYSIS
# ============================================================

print("\n[11/12] Error Analysis...")

fp_indices = np.where((final_preds == 1) & (final_labels == 0))[0]
fn_indices = np.where((final_preds == 0) & (final_labels == 1))[0]

print(f"   False Positives: {len(fp_indices):,}")
print(f"   False Negatives: {len(fn_indices):,}")

fig, axes = plt.subplots(2, 6, figsize=(18, 7))

# False Positives
if len(fp_indices) > 0:
    fp_sorted = fp_indices[np.argsort(final_probs[fp_indices])[::-1][:6]]
    for i, idx in enumerate(fp_sorted[:6]):
        try:
            img, _ = val_dataset[idx]
            img_np = img.permute(1, 2, 0).numpy()
            img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img_np = np.clip(img_np, 0, 1)
            axes[0, i].imshow(img_np)
            axes[0, i].set_title(f'FP: {final_probs[idx]:.3f}', color='red', fontweight='bold')
        except: pass
        axes[0, i].axis('off')

# False Negatives
if len(fn_indices) > 0:
    fn_sorted = fn_indices[np.argsort(final_probs[fn_indices])[:6]]
    for i, idx in enumerate(fn_sorted[:6]):
        try:
            img, _ = val_dataset[idx]
            img_np = img.permute(1, 2, 0).numpy()
            img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img_np = np.clip(img_np, 0, 1)
            axes[1, i].imshow(img_np)
            axes[1, i].set_title(f'FN: {final_probs[idx]:.3f}', color='orange', fontweight='bold')
        except: pass
        axes[1, i].axis('off')

plt.suptitle('Error Analysis: Most Confident Mistakes', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/evaluation/07_error_analysis.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 07_error_analysis.png")

# ============================================================
# PARTIE 10: METRICS SUMMARY
# ============================================================

print("\n[12/12] Metrics Summary...")

report = classification_report(final_labels, final_preds, target_names=['Non-Cancer', 'Cancer'], output_dict=True)

fig, ax = plt.subplots(figsize=(12, 10))
ax.axis('off')

summary_text = f"""
{'='*55}
       FINAL MODEL EVALUATION (WITH TTA)
{'='*55}

MODEL: ConvNeXt-Tiny + ResidualHead
DATASET: PCam ({len(final_labels):,} validation images)
BEST EPOCH: {best_epoch}

{'='*55}
                 METRICS
{'='*55}

  Accuracy:    {accuracy:.4f}  ({accuracy*100:.2f}%)
  AUC-ROC:     {auc_score_final:.4f}
  F1-Score:    {f1:.4f}
  Brier:       {brier:.4f}

{'='*55}
            TTA IMPROVEMENT
{'='*55}

  AUC: {auc_standard:.4f} -> {auc_tta:.4f} (+{(auc_tta-auc_standard)*10000:.1f} bp)

{'='*55}
           CONFUSION MATRIX
{'='*55}

  TN: {tn:,}  |  FP: {fp:,}
  FN: {fn:,}  |  TP: {tp:,}

{'='*55}
          PER-CLASS METRICS
{'='*55}

  Non-Cancer: P={report['Non-Cancer']['precision']:.3f} R={report['Non-Cancer']['recall']:.3f} F1={report['Non-Cancer']['f1-score']:.3f}
  Cancer:     P={report['Cancer']['precision']:.3f} R={report['Cancer']['recall']:.3f} F1={report['Cancer']['f1-score']:.3f}

{'='*55}
"""

ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.savefig(f'{Config.OUTPUT_DIR}/figures/evaluation/08_metrics_summary.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 08_metrics_summary.png")

# ============================================================
# UPLOAD TO HUGGINGFACE
# ============================================================

print("\n" + "="*60)
print("UPLOAD TO HUGGINGFACE")
print("="*60)

eval_files = ['01_confusion_matrix.png', '02_roc_curve.png', '03_precision_recall_curve.png',
              '04_calibration_curve.png', '05_tsne_2d.png', '06_tsne_3d.html',
              '07_error_analysis.png', '08_metrics_summary.png']

for f in eval_files:
    try:
        upload_file(path_or_fileobj=f'{Config.OUTPUT_DIR}/figures/evaluation/{f}',
                   path_in_repo=f"figures/evaluation/{f}", repo_id=repo_id, token=HF_TOKEN)
        print(f"[OK] {f}")
    except Exception as e:
        print(f"[ERROR] {f}: {e}")

# ============================================================
# RESUME
# ============================================================

print("\n" + "="*60)
print("ETAPE 7 TERMINEE!")
print("="*60)
print(f"""
RESULTATS FINAUX (AVEC TTA)
---------------------------
AUC-ROC:   {auc_score_final:.4f}
Accuracy:  {accuracy:.4f}
F1-Score:  {f1:.4f}

TTA Gain:  +{(auc_tta-auc_standard)*10000:.1f} basis points
""")
print("="*60)
print("\n-> Passer a l'ETAPE 8: Grad-CAM")

# ============================================================
# CELL 10
# ============================================================

# ============================================================
# ETAPE 8: GRAD-CAM (VERSION CORRIGEE + ANALYSE PCAM)
# ============================================================

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
from tqdm import tqdm

print("="*60)
print("ETAPE 8: GRAD-CAM (VERSION PRO)")
print("="*60)

# ============================================================
# PARTIE 1: GRAD-CAM CLASS (AVEC CLEANUP DES HOOKS)
# ============================================================

class GradCAM:
    """Grad-CAM avec gestion propre des hooks (pas de memory leak)"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.handles = []  # Stocker les handles pour cleanup
        
        # Register hooks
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
        
        # Forward
        output = self.model(input_tensor)
        
        # Backward
        self.model.zero_grad()
        
        # Pour classification binaire
        target = output.squeeze()
        target.backward(retain_graph=True)
        
        # Compute Grad-CAM
        gradients = self.gradients
        activations = self.activations
        
        # Global average pooling des gradients
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        
        # Weighted combination
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.squeeze().cpu().numpy()
    
    def remove_hooks(self):
        """IMPORTANT: Retirer les hooks pour eviter memory leak"""
        for handle in self.handles:
            handle.remove()
        self.handles = []
        print("[OK] Hooks removed - no memory leak")

# ============================================================
# PARTIE 2: FONCTIONS UTILITAIRES
# ============================================================

def apply_gradcam_heatmap(img, cam, alpha=0.5):
    """Applique la heatmap Grad-CAM sur l'image"""
    cam_resized = cv2.resize(cam, (img.shape[1], img.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    result = alpha * heatmap + (1 - alpha) * img
    return np.clip(result, 0, 1), cam_resized

def denormalize(tensor):
    """Denormalise une image pour affichage"""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * std + mean
    return np.clip(img, 0, 1)

def compute_center_attention_ratio(cam, img_size=96, center_size=32):
    """
    Calcule le ratio d'attention dans la zone centrale vs peripherique.
    PCam: le label depend UNIQUEMENT de la zone centrale 32x32.
    """
    cam_resized = cv2.resize(cam, (img_size, img_size))
    
    # Zone centrale 32x32
    margin = (img_size - center_size) // 2  # 32 pixels de marge
    center_mask = np.zeros((img_size, img_size), dtype=bool)
    center_mask[margin:margin+center_size, margin:margin+center_size] = True
    
    # Calculer attention moyenne
    center_attention = cam_resized[center_mask].mean()
    peripheral_attention = cam_resized[~center_mask].mean()
    
    # Ratio (>1 = le modele regarde le centre, ce qu'on veut!)
    ratio = center_attention / (peripheral_attention + 1e-8)
    
    return ratio, center_attention, peripheral_attention

# ============================================================
# PARTIE 3: INITIALISER GRAD-CAM
# ============================================================

print("\n[1/7] Configuration Grad-CAM...")

# Pour ConvNeXt, la derniere couche conv est dans stages[-1]
target_layer = model.backbone.stages[-1]

gradcam = GradCAM(model, target_layer)
print(f"[OK] Target layer: {type(target_layer).__name__}")

# ============================================================
# PARTIE 4: SELECTIONNER LES EXEMPLES
# ============================================================

print("\n[2/7] Selection des exemples...")

n_examples = 8

# True Positives
tp_mask = (final_preds == 1) & (final_labels == 1)
tp_indices = np.where(tp_mask)[0]
tp_high_conf = tp_indices[np.argsort(final_probs[tp_indices])[::-1][:n_examples]]

# True Negatives
tn_mask = (final_preds == 0) & (final_labels == 0)
tn_indices = np.where(tn_mask)[0]
tn_high_conf = tn_indices[np.argsort(final_probs[tn_indices])[:n_examples]]

# False Positives
fp_mask = (final_preds == 1) & (final_labels == 0)
fp_indices = np.where(fp_mask)[0]
fp_examples = fp_indices[np.argsort(final_probs[fp_indices])[::-1][:n_examples]] if len(fp_indices) > 0 else []

# False Negatives
fn_mask = (final_preds == 0) & (final_labels == 1)
fn_indices = np.where(fn_mask)[0]
fn_examples = fn_indices[np.argsort(final_probs[fn_indices])[:n_examples]] if len(fn_indices) > 0 else []

print(f"[OK] TP: {len(tp_high_conf)}, TN: {len(tn_high_conf)}, FP: {len(fp_examples)}, FN: {len(fn_examples)}")

# ============================================================
# PARTIE 5: ANALYSE ZONE CENTRALE (PCAM SPECIFIQUE)
# ============================================================

print("\n[3/7] Analyse zone centrale (PCam specifique)...")

center_ratios_cancer = []
center_ratios_non_cancer = []

# Analyser un echantillon
sample_size = min(100, len(tp_indices), len(tn_indices))

print(f"   Analyzing {sample_size} samples per class...")

for idx in tqdm(tp_indices[:sample_size], desc="Cancer samples"):
    img_tensor, _ = val_dataset[idx]
    img_tensor = img_tensor.unsqueeze(0).to(device)
    cam = gradcam.generate(img_tensor)
    ratio, _, _ = compute_center_attention_ratio(cam)
    center_ratios_cancer.append(ratio)

for idx in tqdm(tn_indices[:sample_size], desc="Non-Cancer samples"):
    img_tensor, _ = val_dataset[idx]
    img_tensor = img_tensor.unsqueeze(0).to(device)
    cam = gradcam.generate(img_tensor)
    ratio, _, _ = compute_center_attention_ratio(cam)
    center_ratios_non_cancer.append(ratio)

avg_ratio_cancer = np.mean(center_ratios_cancer)
avg_ratio_non_cancer = np.mean(center_ratios_non_cancer)

print(f"\n[RESULTATS ZONE CENTRALE]")
print(f"   Cancer - Center/Peripheral Ratio: {avg_ratio_cancer:.2f}")
print(f"   Non-Cancer - Center/Peripheral Ratio: {avg_ratio_non_cancer:.2f}")
print(f"   Interpretation: Ratio > 1 = le modele regarde le centre (BON!)")

if avg_ratio_cancer > 1.0:
    print(f"   [OK] Le modele focus sur la zone centrale pour detecter le cancer!")
else:
    print(f"   [WARNING] Le modele pourrait regarder les mauvaises zones")

# === Visualisation Zone Centrale ===
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Histogramme des ratios
axes[0].hist(center_ratios_cancer, bins=30, alpha=0.7, color='#e74c3c', label='Cancer', density=True)
axes[0].hist(center_ratios_non_cancer, bins=30, alpha=0.7, color='#2ecc71', label='Non-Cancer', density=True)
axes[0].axvline(x=1.0, color='black', linestyle='--', linewidth=2, label='Ratio = 1 (equal attention)')
axes[0].axvline(x=avg_ratio_cancer, color='#e74c3c', linestyle='-', linewidth=2, label=f'Cancer mean: {avg_ratio_cancer:.2f}')
axes[0].axvline(x=avg_ratio_non_cancer, color='#2ecc71', linestyle='-', linewidth=2, label=f'Non-Cancer mean: {avg_ratio_non_cancer:.2f}')
axes[0].set_xlabel('Center/Peripheral Attention Ratio', fontsize=12)
axes[0].set_ylabel('Density', fontsize=12)
axes[0].set_title('Attention Distribution: Center vs Peripheral', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Bar plot comparaison
categories = ['Cancer', 'Non-Cancer']
ratios = [avg_ratio_cancer, avg_ratio_non_cancer]
colors = ['#e74c3c', '#2ecc71']
bars = axes[1].bar(categories, ratios, color=colors, edgecolor='black', linewidth=2)
axes[1].axhline(y=1.0, color='black', linestyle='--', linewidth=2, label='Equal attention (ratio=1)')
axes[1].set_ylabel('Center/Peripheral Ratio', fontsize=12)
axes[1].set_title('Average Attention Ratio by Class', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis='y')

# Ajouter les valeurs sur les barres
for bar, ratio in zip(bars, ratios):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
                 f'{ratio:.2f}', ha='center', fontsize=14, fontweight='bold')

plt.suptitle('PCam Analysis: Does the Model Focus on the Center? (32x32 diagnostic region)', 
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/gradcam/01_center_attention_analysis.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 01_center_attention_analysis.png")

# ============================================================
# PARTIE 6: COUNTERFACTUAL ANALYSIS (MASQUER LA ZONE ROUGE)
# ============================================================

print("\n[4/7] Counterfactual Analysis...")

def counterfactual_test(model, img_tensor, cam, threshold=0.5):
    """
    Masque la zone d'attention et verifie si la prediction change.
    Si oui, le modele utilise vraiment cette zone pour decider.
    """
    # Prediction originale
    model.eval()
    with torch.no_grad():
        original_prob = torch.sigmoid(model(img_tensor)).item()
    
    # Creer le masque (zones avec attention > threshold)
    cam_resized = cv2.resize(cam, (96, 96))
    mask = cam_resized > threshold
    
    # Masquer l'image (remplacer par gris moyen)
    img_masked = img_tensor.clone()
    mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float().to(device)
    mask_tensor = mask_tensor.expand_as(img_masked)
    
    # Valeur moyenne (gris normalise)
    gray_value = 0.0  # Apres normalisation, 0 = gris moyen
    img_masked = img_masked * (1 - mask_tensor) + gray_value * mask_tensor
    
    # Prediction avec masque
    with torch.no_grad():
        masked_prob = torch.sigmoid(model(img_masked)).item()
    
    # Changement de prediction
    prob_change = original_prob - masked_prob
    
    return original_prob, masked_prob, prob_change, mask

# Tester sur quelques exemples de cancer
print("   Testing counterfactual on cancer samples...")
counterfactual_results = []

for idx in tp_high_conf[:10]:
    img_tensor, _ = val_dataset[idx]
    img_tensor = img_tensor.unsqueeze(0).to(device)
    cam = gradcam.generate(img_tensor)
    
    orig, masked, change, _ = counterfactual_test(model, img_tensor, cam)
    counterfactual_results.append({
        'idx': idx,
        'original_prob': orig,
        'masked_prob': masked,
        'prob_change': change
    })

avg_change = np.mean([r['prob_change'] for r in counterfactual_results])
print(f"\n[COUNTERFACTUAL RESULTS]")
print(f"   Average probability drop when masking attention zone: {avg_change:.4f}")
print(f"   Interpretation: Higher drop = model relies on highlighted regions")

if avg_change > 0.1:
    print(f"   [OK] Le modele utilise vraiment les zones mises en evidence!")
else:
    print(f"   [INFO] Drop modere - le modele utilise aussi d'autres features")

# === Visualisation Counterfactual ===
fig, axes = plt.subplots(3, 6, figsize=(20, 10))

for i, result in enumerate(counterfactual_results[:6]):
    idx = result['idx']
    img_tensor, _ = val_dataset[idx]
    img_tensor = img_tensor.unsqueeze(0).to(device)
    cam = gradcam.generate(img_tensor)
    
    orig_prob, masked_prob, prob_change, mask = counterfactual_test(model, img_tensor, cam)
    
    img_np = denormalize(img_tensor.squeeze())
    overlay, _ = apply_gradcam_heatmap(img_np, cam, alpha=0.4)
    
    # Image masquee
    cam_resized = cv2.resize(cam, (96, 96))
    mask_visual = cam_resized > 0.5
    img_masked = img_np.copy()
    img_masked[mask_visual] = 0.5  # Gris
    
    # Row 1: Original
    axes[0, i].imshow(img_np)
    axes[0, i].set_title(f'Original\nP={orig_prob:.3f}', fontsize=10, fontweight='bold')
    axes[0, i].axis('off')
    
    # Row 2: Grad-CAM
    axes[1, i].imshow(overlay)
    axes[1, i].set_title('Grad-CAM', fontsize=10)
    axes[1, i].axis('off')
    
    # Row 3: Masked + new prediction
    axes[2, i].imshow(img_masked)
    color = 'green' if prob_change > 0.1 else 'orange'
    axes[2, i].set_title(f'Masked\nP={masked_prob:.3f} (Δ={prob_change:.3f})', fontsize=10, color=color, fontweight='bold')
    axes[2, i].axis('off')

axes[0, 0].set_ylabel('Original', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('Grad-CAM', fontsize=12, fontweight='bold')
axes[2, 0].set_ylabel('Masked', fontsize=12, fontweight='bold')

plt.suptitle(f'Counterfactual Analysis: Does Masking Change Prediction?\nAvg Prob Drop: {avg_change:.4f}', 
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/gradcam/02_counterfactual_analysis.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 02_counterfactual_analysis.png")

# ============================================================
# PARTIE 7: GRAD-CAM AVEC ZONE CENTRALE MARQUEE
# ============================================================

print("\n[5/7] Grad-CAM with center region marked...")

fig, axes = plt.subplots(2, 8, figsize=(24, 6))

for i, idx in enumerate(tp_high_conf[:8]):
    img_tensor, _ = val_dataset[idx]
    img_tensor = img_tensor.unsqueeze(0).to(device)
    cam = gradcam.generate(img_tensor)
    
    img_np = denormalize(img_tensor.squeeze())
    overlay, cam_resized = apply_gradcam_heatmap(img_np, cam, alpha=0.4)
    
    ratio, center_att, periph_att = compute_center_attention_ratio(cam)
    
    # Original with center box
    axes[0, i].imshow(img_np)
    # Dessiner le carre central 32x32
    rect = patches.Rectangle((32, 32), 32, 32, linewidth=2, edgecolor='yellow', facecolor='none', linestyle='--')
    axes[0, i].add_patch(rect)
    axes[0, i].set_title(f'P={final_probs[idx]:.3f}', fontsize=10)
    axes[0, i].axis('off')
    
    # Grad-CAM with center box and ratio
    axes[1, i].imshow(overlay)
    rect2 = patches.Rectangle((32, 32), 32, 32, linewidth=2, edgecolor='yellow', facecolor='none', linestyle='--')
    axes[1, i].add_patch(rect2)
    color = 'green' if ratio > 1 else 'red'
    axes[1, i].set_title(f'Ratio: {ratio:.2f}', fontsize=10, color=color, fontweight='bold')
    axes[1, i].axis('off')

axes[0, 0].set_ylabel('Original\n(32x32 center)', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('Grad-CAM', fontsize=12, fontweight='bold')

plt.suptitle('Grad-CAM: Cancer Detection with 32x32 Diagnostic Region (Yellow Box)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/gradcam/03_gradcam_with_center.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 03_gradcam_with_center.png")

# ============================================================
# PARTIE 8: COMPARAISON CANCER VS NON-CANCER
# ============================================================

print("\n[6/7] Cancer vs Non-Cancer comparison...")

fig, axes = plt.subplots(2, 8, figsize=(24, 6))

# Cancer (top row)
for i, idx in enumerate(tp_high_conf[:8]):
    img_tensor, _ = val_dataset[idx]
    img_tensor = img_tensor.unsqueeze(0).to(device)
    cam = gradcam.generate(img_tensor)
    img_np = denormalize(img_tensor.squeeze())
    overlay, _ = apply_gradcam_heatmap(img_np, cam, alpha=0.4)
    
    axes[0, i].imshow(overlay)
    axes[0, i].set_title(f'P={final_probs[idx]:.3f}', fontsize=10, color='red', fontweight='bold')
    axes[0, i].axis('off')

# Non-Cancer (bottom row)
for i, idx in enumerate(tn_high_conf[:8]):
    img_tensor, _ = val_dataset[idx]
    img_tensor = img_tensor.unsqueeze(0).to(device)
    cam = gradcam.generate(img_tensor)
    img_np = denormalize(img_tensor.squeeze())
    overlay, _ = apply_gradcam_heatmap(img_np, cam, alpha=0.4)
    
    axes[1, i].imshow(overlay)
    axes[1, i].set_title(f'P={final_probs[idx]:.3f}', fontsize=10, color='green', fontweight='bold')
    axes[1, i].axis('off')

axes[0, 0].set_ylabel('CANCER', fontsize=14, fontweight='bold', color='red')
axes[1, 0].set_ylabel('NON-CANCER', fontsize=14, fontweight='bold', color='green')

plt.suptitle('Grad-CAM Comparison: Cancer vs Non-Cancer', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/gradcam/04_gradcam_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 04_gradcam_comparison.png")

# ============================================================
# PARTIE 9: ERROR ANALYSIS AVEC GRAD-CAM
# ============================================================

print("\n[7/7] Error analysis with Grad-CAM...")

fig, axes = plt.subplots(2, 6, figsize=(18, 6))

# False Positives
for i, idx in enumerate(fp_examples[:6] if len(fp_examples) >= 6 else fp_examples):
    img_tensor, _ = val_dataset[idx]
    img_tensor = img_tensor.unsqueeze(0).to(device)
    cam = gradcam.generate(img_tensor)
    img_np = denormalize(img_tensor.squeeze())
    overlay, _ = apply_gradcam_heatmap(img_np, cam, alpha=0.4)
    
    ratio, _, _ = compute_center_attention_ratio(cam)
    
    axes[0, i].imshow(overlay)
    axes[0, i].set_title(f'FP: P={final_probs[idx]:.3f}\nRatio={ratio:.2f}', fontsize=9, color='red', fontweight='bold')
    axes[0, i].axis('off')

# False Negatives
for i, idx in enumerate(fn_examples[:6] if len(fn_examples) >= 6 else fn_examples):
    img_tensor, _ = val_dataset[idx]
    img_tensor = img_tensor.unsqueeze(0).to(device)
    cam = gradcam.generate(img_tensor)
    img_np = denormalize(img_tensor.squeeze())
    overlay, _ = apply_gradcam_heatmap(img_np, cam, alpha=0.4)
    
    ratio, _, _ = compute_center_attention_ratio(cam)
    
    axes[1, i].imshow(overlay)
    axes[1, i].set_title(f'FN: P={final_probs[idx]:.3f}\nRatio={ratio:.2f}', fontsize=9, color='orange', fontweight='bold')
    axes[1, i].axis('off')

for ax in axes.flat:
    if not ax.images:
        ax.axis('off')

axes[0, 0].set_ylabel('False Positives', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('False Negatives', fontsize=12, fontweight='bold')

plt.suptitle('Grad-CAM: Error Analysis (Why did the model fail?)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{Config.OUTPUT_DIR}/figures/gradcam/05_gradcam_errors.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("[OK] Saved: 05_gradcam_errors.png")

# ============================================================
# CLEANUP: RETIRER LES HOOKS (IMPORTANT!)
# ============================================================

gradcam.remove_hooks()

# ============================================================
# UPLOAD TO HUGGINGFACE
# ============================================================

print("\n" + "="*60)
print("UPLOAD TO HUGGINGFACE")
print("="*60)

gradcam_files = [
    '01_center_attention_analysis.png',
    '02_counterfactual_analysis.png',
    '03_gradcam_with_center.png',
    '04_gradcam_comparison.png',
    '05_gradcam_errors.png'
]

for f in gradcam_files:
    try:
        upload_file(
            path_or_fileobj=f'{Config.OUTPUT_DIR}/figures/gradcam/{f}',
            path_in_repo=f"figures/gradcam/{f}",
            repo_id=repo_id,
            token=HF_TOKEN
        )
        print(f"[OK] {f}")
    except Exception as e:
        print(f"[ERROR] {f}: {e}")

# ============================================================
# RESUME FINAL
# ============================================================

print("\n" + "="*60)
print("ETAPE 8 TERMINEE: GRAD-CAM PRO")
print("="*60)
print(f"""
ANALYSES EFFECTUEES
-------------------
[OK] Center Attention Analysis (PCam specific)
    - Cancer avg ratio: {avg_ratio_cancer:.2f}
    - Non-Cancer avg ratio: {avg_ratio_non_cancer:.2f}
    - Le modele regarde le centre: {'OUI' if avg_ratio_cancer > 1 else 'NON'}

[OK] Counterfactual Analysis
    - Avg probability drop: {avg_change:.4f}
    - Le modele utilise les zones mises en evidence: {'OUI' if avg_change > 0.1 else 'PARTIELLEMENT'}

[OK] Memory Management
    - Hooks removed: No memory leak

FIGURES GENEREES (5)
--------------------
01_center_attention_analysis.png  - PCam 32x32 validation
02_counterfactual_analysis.png    - Masking test
03_gradcam_with_center.png        - Grad-CAM + yellow box
04_gradcam_comparison.png         - Cancer vs Non-Cancer
05_gradcam_errors.png             - Error analysis
""")
print("="*60)
print("\n PROJET COMPLET!")

