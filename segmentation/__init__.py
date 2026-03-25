"""
Segmentation: REGLA vs ViT vs iFormer

A clean implementation for comparing attention mechanisms in image segmentation.

Structure:
    segmentation/
    ├── models/          # Model architectures
    │   ├── regla.py     # REGLA (Refined Gated Linear Attention)
    │   ├── vit.py       # ViT (Vision Transformer)
    │   ├── iformer.py   # iFormer (Inception-Transformer)
    │   └── common.py    # Shared components
    │
    ├── data/            # Data loading
    │   ├── dataset.py   # Dataset classes
    │   └── dataloader.py
    │
    ├── utils/           # Utilities
    │   ├── losses.py    # Loss functions
    │   └── metrics.py   # Evaluation metrics
    │
    ├── train.py         # Training script
    ├── eval.py          # Evaluation script
    └── test.py          # Testing script

Usage:
    # Train a model
    python -m segmentation.train --model regla --epochs 30
    
    # Evaluate models
    python -m segmentation.eval --compare --models regla vit iformer
    
    # Run tests
    python -m segmentation.test
"""

from .models import (
    REGLASegmentation,
    ViTSegmentation,
    iFormerSegmentation,
    create_model
)

from .data import (
    TinySegmentationDataset,
    OxfordPetDataset,
    get_dataloaders
)

from .utils import (
    DiceLoss,
    FocalLoss,
    DiceCELoss,
    get_loss_function,
    SegmentationMetrics,
    compute_iou,
    compute_dice
)

__all__ = [
    # Models
    'REGLASegmentation',
    'ViTSegmentation',
    'iFormerSegmentation',
    'create_model',
    
    # Data
    'TinySegmentationDataset',
    'OxfordPetDataset',
    'get_dataloaders',
    
    # Utils
    'DiceLoss',
    'FocalLoss',
    'DiceCELoss',
    'get_loss_function',
    'SegmentationMetrics',
    'compute_iou',
    'compute_dice'
]

__version__ = '1.0.0'
