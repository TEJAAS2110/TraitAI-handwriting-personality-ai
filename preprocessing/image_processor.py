"""
Image Preprocessing Pipeline
=============================
Handles resizing, grayscale conversion, binarization, deskewing,
and graphologically-aware augmentation for handwriting images.
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


def preprocess_handwriting(image_path: str, target_size: int = 224) -> np.ndarray:
    """
    Complete preprocessing pipeline for a single handwriting image.
    
    Steps:
    1. Load image
    2. Convert to grayscale
    3. Apply adaptive binarization
    4. Deskew (correct rotation)
    5. Resize to target_size x target_size
    6. Normalize to [0, 1]
    """
    # Load image
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply adaptive thresholding (binarization)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 10
    )
    
    # Deskew
    binary = deskew_image(binary)
    
    # Resize to target size maintaining aspect ratio with padding
    binary = resize_with_padding(binary, target_size)
    
    # Convert back to 3 channels for EfficientNet (expects RGB)
    rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    
    # Normalize to [0, 1]
    rgb = rgb.astype(np.float32) / 255.0
    
    return rgb


def deskew_image(img: np.ndarray) -> np.ndarray:
    """Correct rotation/skew in handwriting image using Hough transform."""
    # Find edges
    edges = cv2.Canny(img, 50, 150, apertureSize=3)
    
    # Detect lines using Hough transform
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=80,
        minLineLength=100, maxLineGap=10
    )
    
    if lines is None or len(lines) == 0:
        return img
    
    # Calculate average angle
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
        if abs(angle) < 45:  # Only consider near-horizontal lines
            angles.append(angle)
    
    if not angles:
        return img
    
    median_angle = np.median(angles)
    
    # Only correct if angle is significant but not too large
    if abs(median_angle) < 0.5 or abs(median_angle) > 15:
        return img
    
    # Rotate to correct skew
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(
        img, rotation_matrix, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255
    )
    
    return rotated


def resize_with_padding(img: np.ndarray, target_size: int) -> np.ndarray:
    """Resize image maintaining aspect ratio with white padding."""
    h, w = img.shape[:2]
    
    # Calculate scaling factor
    scale = target_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    # Resize
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Create white canvas and center the image
    canvas = np.full((target_size, target_size), 255, dtype=np.uint8)
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    
    return canvas


def get_train_transforms(target_size: int = 224) -> A.Compose:
    """
    Graphologically-aware augmentation transforms for training.
    
    IMPORTANT: We avoid heavy geometric transforms that would destroy
    personality-correlated handwriting features:
    - Letter slant → correlated with extraversion
    - Pressure → correlated with neuroticism  
    - Spacing → correlated with openness
    - Size → correlated with self-esteem
    
    We use MILD augmentations that simulate natural variation.
    """
    return A.Compose([
        # Mild rotation (preserving slant information)
        A.Rotate(limit=5, border_mode=cv2.BORDER_CONSTANT, value=255, p=0.5),
        
        # Elastic deformation (simulates natural writing variation)
        A.ElasticTransform(
            alpha=20, sigma=5, border_mode=cv2.BORDER_CONSTANT, value=255, p=0.3
        ),
        
        # Slight perspective change (simulates different camera angles)
        A.Perspective(scale=(0.02, 0.05), pad_mode=cv2.BORDER_CONSTANT, pad_val=255, p=0.3),
        
        # Brightness/contrast jitter (different paper/ink/lighting)
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        
        # Gaussian noise (scan artifacts)
        A.GaussNoise(var_limit=(5.0, 25.0), p=0.3),
        
        # Slight blur (simulates different scan quality)
        A.GaussianBlur(blur_limit=(1, 3), p=0.2),
        
        # Random erasing (simulates smudges/occlusions)
        A.CoarseDropout(
            max_holes=3, max_height=15, max_width=15,
            min_holes=1, min_height=5, min_width=5,
            fill_value=255, p=0.2
        ),
        
        # Normalize for EfficientNet (ImageNet stats)
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        
        ToTensorV2(),
    ])


def get_val_transforms(target_size: int = 224) -> A.Compose:
    """Validation/test transforms - only normalization, no augmentation."""
    return A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def preprocess_dataset(input_dir: str, output_dir: str, target_size: int = 224):
    """Preprocess all images in a directory."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    image_files = list(input_path.glob("*.jpg")) + list(input_path.glob("*.png")) + \
                  list(input_path.glob("*.jpeg")) + list(input_path.glob("*.webp"))
    
    print(f"Processing {len(image_files)} images...")
    
    for img_file in image_files:
        try:
            processed = preprocess_handwriting(str(img_file), target_size)
            
            # Save as numpy array for fast loading
            output_file = output_path / f"{img_file.stem}.npy"
            np.save(str(output_file), processed)
            
            # Also save as image for visual inspection
            img_output = output_path / f"{img_file.stem}.jpg"
            cv2.imwrite(str(img_output), (processed * 255).astype(np.uint8))
            
        except Exception as e:
            print(f"  ✗ Failed to process {img_file.name}: {e}")
    
    print(f"  ✓ Processed images saved to {output_path}")
