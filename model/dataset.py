"""
CAHT - Dataset Module

Loads the Intel Image Classification dataset from Kaggle.
Applies strong augmentation during training to improve generalisation.

Expected folder layout (standard ImageFolder structure):
    data/
      seg_train/
        buildings/ forest/ glacier/ mountain/ sea/ street/
      seg_test/
        buildings/ forest/ glacier/ mountain/ sea/ street/
      seg_pred/    ← unlabelled prediction images (optional)
"""

import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from typing import Tuple

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
CLASSES     = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
NUM_CLASSES = len(CLASSES)

# ImageNet statistics (good starting point for natural scene datasets)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
IMG_SIZE      = 224


# ─────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────
def get_train_transforms() -> transforms.Compose:
    """
    Aggressive augmentation pipeline for training.
    Choices are motivated by the Intel scene dataset characteristics:
    - RandomHorizontalFlip: scenes are horizontally symmetric
    - ColorJitter: handles varied lighting/weather conditions
    - RandomGrayscale: helps the model focus on texture over colour
    - RandomErasing: simulates occlusion
    """
    return transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),  # slightly larger
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3,
                               saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
    ])


def get_val_transforms() -> transforms.Compose:
    """
    Deterministic transforms for validation / test.
    No augmentation — only resize and normalise.
    """
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ─────────────────────────────────────────────
# Dataset builder
# ─────────────────────────────────────────────
def get_datasets(data_root: str) -> Tuple[datasets.ImageFolder, datasets.ImageFolder]:
    """
    Returns (train_dataset, val_dataset) as ImageFolder objects.

    Args:
        data_root: Path to the root data directory containing
                   'seg_train' and 'seg_test' subdirectories.
    """
    root = Path(data_root)
    train_dir = root / "seg_train" / "seg_train"
    val_dir   = root / "seg_test"  / "seg_test"

    # Fall back to flat structure if nested not found
    if not train_dir.exists():
        train_dir = root / "seg_train"
    if not val_dir.exists():
        val_dir   = root / "seg_test"

    train_ds = datasets.ImageFolder(str(train_dir), transform=get_train_transforms())
    val_ds   = datasets.ImageFolder(str(val_dir),   transform=get_val_transforms())

    return train_ds, val_ds


def make_weighted_sampler(dataset: datasets.ImageFolder) -> WeightedRandomSampler:
    """
    Creates a WeightedRandomSampler to handle class imbalance.
    Oversamples under-represented classes so each epoch sees
    a balanced distribution.
    """
    class_counts = torch.zeros(len(dataset.classes))
    for _, label in dataset.samples:
        class_counts[label] += 1

    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = [class_weights[label] for _, label in dataset.samples]

    return WeightedRandomSampler(
        weights     = sample_weights,
        num_samples = len(dataset),
        replacement = True,
    )


# ─────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────
def get_dataloaders(
    data_root:   str,
    batch_size:  int  = 32,
    num_workers: int  = 4,
    pin_memory:  bool = True,
    use_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader).

    Args:
        data_root  : Path containing seg_train and seg_test dirs.
        batch_size : Samples per batch (32 or 64 recommended).
        num_workers: Parallel data-loading workers (set to 0 on Windows).
        pin_memory : Faster GPU transfers if True.
        use_sampler: Use weighted sampler for class balance.
    """
    train_ds, val_ds = get_datasets(data_root)

    sampler = make_weighted_sampler(train_ds) if use_sampler else None

    train_loader = DataLoader(
        train_ds,
        batch_size  = batch_size,
        shuffle     = (sampler is None),
        sampler     = sampler,
        num_workers = num_workers,
        pin_memory  = pin_memory,
        drop_last   = True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = pin_memory,
    )

    print(f"[Dataset] Train: {len(train_ds):,} | Val: {len(val_ds):,}")
    print(f"[Dataset] Classes: {train_ds.classes}")

    return train_loader, val_loader