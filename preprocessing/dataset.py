"""
PyTorch Dataset for Handwriting Personality Detection
=====================================================
Custom Dataset class that loads handwriting images and OCEAN scores
with on-the-fly augmentation support.
"""

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional, Tuple

from preprocessing.image_processor import (
    preprocess_handwriting,
    get_train_transforms,
    get_val_transforms
)


class HandwritingDataset(Dataset):
    """
    PyTorch Dataset for handwriting personality detection.
    
    Each sample contains:
    - image: preprocessed handwriting image (3, 224, 224)
    - regression_target: OCEAN scores normalized to [0, 1] (5,)
    - classification_target: H/M/L labels as integers (5,) where 0=Low, 1=Medium, 2=High
    """
    
    TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
    LEVEL_MAP = {'Low': 0, 'Medium': 1, 'High': 2}
    
    def __init__(
        self,
        csv_path: str,
        data_root: str,
        transform=None,
        is_training: bool = True,
        indices: Optional[list] = None,
        augmentation_factor: int = 1,
    ):
        """
        Args:
            csv_path: Path to dataset.csv
            data_root: Root directory of the project (parent of 'data/')
            transform: Albumentations transform pipeline
            is_training: Whether this is training data
            indices: Optional list of indices to use (for K-fold)
            augmentation_factor: Number of augmented copies per image (training only)
        """
        self.data_root = Path(data_root)
        self.is_training = is_training
        self.augmentation_factor = augmentation_factor if is_training else 1
        
        # Load dataset
        self.df = pd.read_csv(csv_path)
        
        # Filter by indices if provided (for K-fold splits)
        if indices is not None:
            self.df = self.df.iloc[indices].reset_index(drop=True)
        
        # Set transforms
        if transform is not None:
            self.transform = transform
        else:
            self.transform = get_train_transforms() if is_training else get_val_transforms()
        
        print(f"  {'Train' if is_training else 'Val'} dataset: {len(self.df)} samples "
              f"× {self.augmentation_factor} = {len(self)} effective samples")
    
    def __len__(self) -> int:
        return len(self.df) * self.augmentation_factor
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Map augmented index back to original
        real_idx = idx % len(self.df)
        row = self.df.iloc[real_idx]
        
        # Load and preprocess image
        image_path = self.data_root / row['handwriting_path']
        image = self._load_image(image_path)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        # Regression targets: OCEAN scores normalized to [0, 1]
        regression_target = torch.tensor(
            [row[trait] / 100.0 for trait in self.TRAITS],
            dtype=torch.float32
        )
        
        # Classification targets: H/M/L as integers
        classification_target = torch.tensor(
            [self.LEVEL_MAP.get(row[f'{trait}_level'], 1) for trait in self.TRAITS],
            dtype=torch.long
        )
        
        return image, regression_target, classification_target
    
    def _load_image(self, image_path: Path) -> np.ndarray:
        """Load and preprocess a handwriting image."""
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Adaptive binarization
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 15, 10
        )
        
        # Resize with padding to 224x224
        h, w = binary.shape[:2]
        scale = 224 / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized = cv2.resize(binary, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        canvas = np.full((224, 224), 255, dtype=np.uint8)
        y_off = (224 - new_h) // 2
        x_off = (224 - new_w) // 2
        canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
        
        # Convert to RGB (3 channels for EfficientNet)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
        
        return rgb


def create_dataloaders(
    csv_path: str,
    data_root: str,
    train_indices: list,
    val_indices: list,
    batch_size: int = 16,
    augmentation_factor: int = 6,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders for a single fold."""
    
    train_dataset = HandwritingDataset(
        csv_path=csv_path,
        data_root=data_root,
        is_training=True,
        indices=train_indices,
        augmentation_factor=augmentation_factor,
    )
    
    val_dataset = HandwritingDataset(
        csv_path=csv_path,
        data_root=data_root,
        is_training=False,
        indices=val_indices,
        augmentation_factor=1,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader
