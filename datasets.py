"""
Histopathologic Cancer Detection — Datasets & Transforms
Author: Hakim DJAALAL
"""

import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_transforms(phase='train', img_size=96):
    """
    Augmentations optimized for histopathology.
    - Heavy augmentation for train
    - Minimal for val/test
    """
    if phase == 'train':
        return A.Compose([
            # Geometric (arbitrary orientation in microscopy)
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

            # Morphological (tissue variations)
            A.OneOf([
                A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=0.5),
                A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.5),
                A.OpticalDistortion(distort_limit=0.3, shift_limit=0.3, p=0.5),
            ], p=0.3),

            # Color (H&E staining variations)
            A.OneOf([
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
                A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.5),
            ], p=0.5),

            # Noise (robustness)
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
                A.GaussianBlur(blur_limit=(3, 5), p=0.5),
            ], p=0.2),

            # Dropout (regularization)
            A.CoarseDropout(
                max_holes=8, max_height=8, max_width=8,
                min_holes=1, min_height=4, min_width=4,
                fill_value=0, p=0.2
            ),

            # Final
            A.Resize(img_size, img_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])

    else:  # val or test
        return A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])


def get_tta_transforms(img_size=96):
    """TTA transforms: original + 4 geometric augmentations."""
    normalize = [
        A.Resize(img_size, img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ]
    return [
        A.Compose(normalize),
        A.Compose([A.HorizontalFlip(p=1.0)] + normalize),
        A.Compose([A.VerticalFlip(p=1.0)] + normalize),
        A.Compose([A.RandomRotate90(p=1.0)] + normalize),
        A.Compose([A.Transpose(p=1.0)] + normalize),
    ]


class PCamDataset(Dataset):
    """
    Optimized dataset for Histopathologic Cancer Detection.
    - Pre-computed paths (avoids os.path.join overhead)
    - Direct label access (avoids pandas iloc overhead)
    """
    def __init__(self, df, img_dir, transform=None):
        self.transform = transform
        self.image_paths = [os.path.join(img_dir, f"{img_id}.tif") for img_id in df['id'].values]
        self.labels = df['label'].values.astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)['image']

        return image, torch.tensor(label, dtype=torch.float32)


class TTADataset(Dataset):
    """Dataset that returns multiple TTA-augmented versions of each image."""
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


def build_dataloaders(train_df, val_df, train_dir, batch_size=64, num_workers=4, img_size=96):
    """Build train and validation DataLoaders."""
    train_dataset = PCamDataset(train_df, train_dir, transform=get_transforms('train', img_size))
    val_dataset = PCamDataset(val_df, train_dir, transform=get_transforms('val', img_size))

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, train_dataset, val_dataset
