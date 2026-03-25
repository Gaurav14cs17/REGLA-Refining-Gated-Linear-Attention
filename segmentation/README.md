# Image Segmentation: REGLA vs ViT vs iFormer

Compare attention mechanisms for semantic segmentation.

## Models

| Model | Attention | Complexity | Description |
|-------|-----------|------------|-------------|
| **REGLA** | Refined Gated Linear | O(N) | Safe exp features + refined gating |
| **ViT** | Softmax | O(N²) | Standard transformer attention |
| **iFormer** | Inception + Softmax | O(N²) | Multi-scale conv + attention |

## Quick Start

```bash
# Run tests
python -m segmentation.test

# Train a model
python -m segmentation.train --model regla --epochs 30

# Compare all models
python -m segmentation.eval --compare --models regla vit iformer
```

## Project Structure

```
segmentation/
├── train.py          # Training script
├── eval.py           # Evaluation script
├── test.py           # Testing script
│
├── models/           # Model architectures
│   ├── regla.py      # REGLA (O(N) linear attention)
│   ├── vit.py        # ViT (O(N²) softmax attention)
│   ├── iformer.py    # iFormer (inception + attention)
│   └── common.py     # Shared components
│
├── data/             # Data loading
│   ├── dataset.py    # Dataset classes
│   └── dataloader.py # DataLoader factory
│
└── utils/            # Utilities
    ├── losses.py     # Loss functions
    └── metrics.py    # Evaluation metrics
```

## Training

```bash
# Train REGLA
python -m segmentation.train --model regla --epochs 50 --batch_size 16

# Train with custom config
python -m segmentation.train \
    --model regla \
    --embed_dim 384 \
    --depth 6 \
    --num_heads 6 \
    --epochs 50 \
    --lr 1e-4
```

## Evaluation

```bash
# Evaluate checkpoint
python -m segmentation.eval --checkpoint checkpoints/REGLA_best.pth

# Compare models
python -m segmentation.eval --compare --models regla vit iformer
```

## Python API

```python
from segmentation.models import create_model
from segmentation.data import get_dataloaders
from segmentation.utils import get_loss_function, SegmentationMetrics

# Create model
model = create_model('regla', img_size=224, num_classes=21)

# Load data
train_loader, val_loader = get_dataloaders(
    dataset_type='tiny',
    batch_size=16,
    train_samples=1000
)

# Loss and metrics
criterion = get_loss_function('dice_ce', num_classes=21)
metrics = SegmentationMetrics(num_classes=21)
```

## Datasets

### Tiny Synthetic Dataset (Default)
Geometric shapes for quick experiments:
- Background (0), Circle (1), Rectangle (2), Triangle (3)

### Oxford-IIIT Pet Dataset
Download from: https://www.robots.ox.ac.uk/~vgg/data/pets/

## REGLA Advantages

1. **Linear Complexity**: O(N) vs O(N²) for ViT
2. **Stable Training**: Bounded feature maps prevent overflow
3. **Better Gradients**: Refined gating improves gradient flow
4. **Memory Efficient**: Constant memory vs growing KV cache
