"""
DataLoader Factory Functions
"""

from torch.utils.data import DataLoader, Dataset
from typing import Tuple

from .dataset import TinySegmentationDataset, OxfordPetDataset


def get_dataloaders(
    dataset_type: str = 'tiny',
    batch_size: int = 16,
    img_size: int = 224,
    num_workers: int = 4,
    train_samples: int = 500,
    val_samples: int = 100,
    pin_memory: bool = True,
    **kwargs
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders.
    
    Args:
        dataset_type: 'tiny' or 'oxford_pet'
        batch_size: Batch size
        img_size: Image size
        num_workers: Data loading workers
        train_samples: Training samples (for tiny)
        val_samples: Validation samples (for tiny)
    
    Returns:
        (train_loader, val_loader)
    """
    if dataset_type == 'tiny':
        train_dataset = TinySegmentationDataset(
            num_samples=train_samples, img_size=img_size, seed=42, **kwargs
        )
        val_dataset = TinySegmentationDataset(
            num_samples=val_samples, img_size=img_size, seed=123, **kwargs
        )
    elif dataset_type == 'oxford_pet':
        train_dataset = OxfordPetDataset(split='train', img_size=img_size, **kwargs)
        val_dataset = OxfordPetDataset(split='val', img_size=img_size, **kwargs)
    else:
        raise ValueError(f"Unknown dataset: {dataset_type}")
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    
    return train_loader, val_loader


def get_dataset(dataset_type: str = 'tiny', split: str = 'train', **kwargs) -> Dataset:
    """Get a single dataset instance."""
    if dataset_type == 'tiny':
        seed = 42 if split == 'train' else 123
        return TinySegmentationDataset(seed=seed, **kwargs)
    elif dataset_type == 'oxford_pet':
        return OxfordPetDataset(split=split, **kwargs)
    else:
        raise ValueError(f"Unknown dataset: {dataset_type}")
