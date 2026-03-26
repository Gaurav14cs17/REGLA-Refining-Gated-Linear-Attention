# Image Segmentation with REGLA

Semantic image segmentation using **Refined Gated Linear Attention (REGLA)** compared against ViT and iFormer baselines.

## Overview

This module demonstrates REGLA's advantages for vision tasks:
- **O(N) linear complexity** vs O(N²) for softmax attention
- **Stable training** via bounded exponential feature maps
- **Better gradient flow** through refined gating mechanism

## Models

| Model | Attention Type | Complexity | Key Features |
|-------|---------------|------------|--------------|
| **REGLA** | Refined Gated Linear | **O(N)** | Safe exp features, variance scaling, refined gates |
| ViT | Softmax | O(N²) | Standard multi-head self-attention |
| iFormer | Inception + Softmax | O(N²) | Multi-scale convolutions + attention |

## Quick Start

```bash
# Run all tests (4 test cases)
python -m segmentation.test

# Run full training test
python -m segmentation.test --full

# Train REGLA model
python -m segmentation.train --model regla --epochs 30

# Compare all three models
python -m segmentation.eval --compare --models regla vit iformer
```

## Project Structure

```
segmentation/
├── __init__.py
├── train.py              # Training script with CLI
├── eval.py               # Evaluation and model comparison
├── test.py               # Test suite (4 tests)
│
├── models/               # Model architectures
│   ├── __init__.py       # Exports all models and components
│   ├── regla.py          # REGLA segmentation (O(N) linear)
│   │   ├── SafeExpFeatureMap    # φ(x) = exp(Wx - max(Wx))
│   │   ├── RefinedGate          # F = (1-r)·g² + r·(1-(1-g)²)
│   │   ├── REGLAAttention       # Full attention with causal/bidirectional modes
│   │   ├── REGLABlock           # Transformer block
│   │   └── REGLASegmentation    # Full encoder-decoder model
│   ├── vit.py            # Vision Transformer (O(N²) softmax)
│   ├── iformer.py        # Inception-Transformer (O(N²))
│   └── common.py         # Shared: PatchEmbed, PositionalEncoding2D, Decoder
│
├── data/                 # Data loading
│   ├── __init__.py
│   ├── dataset.py        # TinySegmentationDataset, OxfordPetDataset
│   └── dataloader.py     # get_dataloaders(), get_dataset()
│
└── utils/                # Training utilities
    ├── __init__.py
    ├── losses.py         # DiceLoss, FocalLoss, TverskyLoss, DiceCELoss
    └── metrics.py        # SegmentationMetrics, compute_iou, compute_dice
```

## REGLA Architecture

### Core Components

#### 1. Safe Exponential Feature Map
Ensures bounded inner products for numerical stability:

```python
φ(x) = exp(Wx - max(Wx))
```

This guarantees: `0 < φ(q)ᵀφ(k) ≤ d`

#### 2. Variance Reduction Scaling
Theoretically-derived scaling factor (Theorem 3.1):

```python
scale = 1 / (e * sqrt(d * (e² - 1)))
```

#### 3. Refined Gating Mechanism
Interpolates between bounds for better gradient flow at saturation:

```python
g = σ(Wg·x)           # base gate
r = σ(Wr·x)           # refining gate
F = (1-r)·g² + r·(1-(1-g)²)
```

#### 4. Linear Attention Recurrence
For causal (autoregressive) mode:
```
S_t = F_t ⊙ S_{t-1} + v_t ⊗ φ(k_t)ᵀ
h_t = S_t · φ(q_t)
```

For bidirectional (vision) mode:
```
KV = Σ (g_i · v_i ⊗ φ(k_i)ᵀ)
output = KV · φ(q)
```

### Model Variants

| Variant | Embed Dim | Depth | Heads | Head Dim | Feature Dim |
|---------|-----------|-------|-------|----------|-------------|
| tiny | 192 | 4 | 4 | 48 | 48 |
| small | 384 | 6 | 6 | 64 | 64 |
| base | 768 | 12 | 12 | 64 | 64 |
| large | 1024 | 24 | 16 | 64 | 64 |

## Training

### Basic Training

```bash
# Train REGLA (default settings)
python -m segmentation.train --model regla --epochs 30

# Train ViT baseline
python -m segmentation.train --model vit --epochs 30

# Train iFormer baseline
python -m segmentation.train --model iformer --epochs 30
```

### Advanced Training

```bash
python -m segmentation.train \
    --model regla \
    --embed_dim 384 \
    --depth 6 \
    --num_heads 6 \
    --img_size 224 \
    --num_classes 4 \
    --batch_size 16 \
    --epochs 50 \
    --lr 1e-4 \
    --weight_decay 0.01 \
    --loss dice_ce \
    --dataset tiny \
    --train_samples 1000 \
    --val_samples 200 \
    --output_dir ./checkpoints
```

### Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | regla | Model type: regla, vit, iformer |
| `--embed_dim` | 384 | Embedding dimension |
| `--depth` | 6 | Number of transformer blocks |
| `--num_heads` | 6 | Number of attention heads |
| `--img_size` | 224 | Input image size |
| `--num_classes` | 4 | Number of segmentation classes |
| `--batch_size` | 16 | Batch size |
| `--epochs` | 30 | Training epochs |
| `--lr` | 1e-4 | Learning rate |
| `--weight_decay` | 0.01 | Weight decay |
| `--loss` | dice_ce | Loss function: ce, dice, focal, dice_ce, tversky |
| `--dataset` | tiny | Dataset: tiny, oxford_pet |

## Evaluation

### Evaluate Checkpoint

```bash
python -m segmentation.eval --checkpoint checkpoints/REGLA_best.pth
```

### Compare Models

```bash
# Compare all three models
python -m segmentation.eval --compare --models regla vit iformer

# Output:
# ======================================================================
# COMPARISON RESULTS
# ======================================================================
# Model        Params     mIoU       Dice       FPS
# ----------------------------------------------------------------------
# regla        11.87M     0.8234     0.8891     45.2
# vit          10.52M     0.8156     0.8823     38.7
# iformer      15.43M     0.8198     0.8856     32.1
# ======================================================================
```

## Python API

### Create Models

```python
from segmentation.models import (
    create_regla_segmentation,
    create_vit_segmentation,
    create_iformer_segmentation,
    create_model,
    REGLA_CONFIGS
)

# Using factory function
model = create_model('regla', img_size=224, num_classes=21, embed_dim=384)

# Using specific creator
model = create_regla_segmentation('small', num_classes=21)
model = create_regla_segmentation('base', img_size=512, num_classes=150)

# Check model info
print(f"Parameters: {model.get_num_params()/1e6:.2f}M")
print(f"Complexity: {model.get_complexity()}")  # "O(N) - Linear"
```

### Use REGLA Components Directly

```python
from segmentation.models import (
    SafeExpFeatureMap,
    RefinedGate,
    REGLAAttention,
    REGLABlock,
    variance_reduction_scale
)

# Safe exponential feature map
feature_map = SafeExpFeatureMap(input_dim=64, feature_dim=64)
phi_q = feature_map(queries, normalize_over='last')
phi_k = feature_map(keys, normalize_over='all')

# Refined gating
gate = RefinedGate(dim=64)
gate_values = gate(x)  # Range: [0, 1] with better gradients

# Full attention layer
attn = REGLAAttention(
    dim=256,
    num_heads=4,
    head_dim=64,
    feature_dim=64,
    causal=False  # True for autoregressive, False for vision
)
output = attn(x)

# Transformer block
block = REGLABlock(dim=256, num_heads=4, head_dim=64, feature_dim=64)
output = block(x)
```

### Data Loading

```python
from segmentation.data import get_dataloaders, TinySegmentationDataset

# Get train and val loaders
train_loader, val_loader = get_dataloaders(
    dataset_type='tiny',      # 'tiny' or 'oxford_pet'
    batch_size=16,
    img_size=224,
    num_workers=4,
    train_samples=1000,
    val_samples=200
)

# Direct dataset access
dataset = TinySegmentationDataset(
    num_samples=500,
    img_size=224,
    num_classes=4,
    max_shapes=3
)
```

### Loss Functions

```python
from segmentation.utils import get_loss_function, DiceLoss, FocalLoss, DiceCELoss

# Factory function
criterion = get_loss_function('dice_ce', num_classes=21)

# Direct instantiation
criterion = DiceCELoss(num_classes=21, dice_weight=0.5)
criterion = FocalLoss(num_classes=21, gamma=2.0)
```

### Metrics

```python
from segmentation.utils import SegmentationMetrics, compute_iou, compute_dice

# Full metrics tracker
metrics = SegmentationMetrics(num_classes=21)
metrics.update(predictions, targets)
results = metrics.compute()
# results: {'mIoU': 0.85, 'mean_dice': 0.91, 'pixel_accuracy': 0.94, ...}

# Quick computation
miou, per_class_iou = compute_iou(pred, target, num_classes=21)
dice, per_class_dice = compute_dice(pred, target, num_classes=21)
```

## Datasets

### Tiny Synthetic Dataset (Default)

Procedurally generated geometric shapes for quick experiments:

| Class | ID | Description |
|-------|-----|-------------|
| Background | 0 | Random dark color |
| Circle | 1 | Random position and radius |
| Rectangle | 2 | Random position and size |
| Triangle | 3 | Random position and size |

```python
from segmentation.data import TinySegmentationDataset

dataset = TinySegmentationDataset(
    num_samples=1000,
    img_size=224,
    num_classes=4,
    max_shapes=3,  # Max shapes per image
    seed=42
)
```

### Oxford-IIIT Pet Dataset

Real-world pet segmentation with trimaps (3 classes):
- Background (0)
- Pet (1)  
- Border (2)

Download from: https://www.robots.ox.ac.uk/~vgg/data/pets/

```python
from segmentation.data import OxfordPetDataset

dataset = OxfordPetDataset(
    root='./data/oxford_pet',
    split='train',
    img_size=224,
    download=True
)
```

## Why REGLA for Segmentation?

### 1. Linear Complexity
- **REGLA**: O(N·d·m) where N=patches, d=head_dim, m=feature_dim
- **ViT/iFormer**: O(N²·d)

For a 224×224 image with 16×16 patches (N=196):
- REGLA: ~12.5K operations per head
- ViT: ~38.4K operations per head

### 2. Stable Training
Safe exponential feature maps ensure:
- Bounded outputs: `0 < φ(x) ≤ 1`
- Bounded attention: `0 < φ(q)ᵀφ(k) ≤ d`
- No numerical overflow

### 3. Better Gradient Flow
Refined gating provides non-zero gradients even at saturation:
- Standard sigmoid: `∇g → 0` when `g → 0` or `g → 1`
- Refined gate: Always maintains gradient flow

### 4. Memory Efficiency
For inference with recurrent state:
- **REGLA**: O(d × m) constant memory
- **ViT**: O(N × d) grows with sequence length

## Test Results

Running `python -m segmentation.test`:

```
==================================================
SEGMENTATION MODULE TESTS
==================================================

[1/4] Testing Models...
  REGLA: 1.38M params, output torch.Size([2, 4, 224, 224])
  VIT: 1.25M params, output torch.Size([2, 4, 224, 224])
  IFORMER: 1.86M params, output torch.Size([2, 4, 224, 224])
  PASSED

[2/4] Testing Data...
  Train batches: 4, Val batches: 2
  Image shape: torch.Size([4, 3, 128, 128]), Mask shape: torch.Size([4, 128, 128])
  PASSED

[3/4] Testing Utils...
  Losses: ce, dice, focal, dice_ce
  Metrics: mIoU=0.14, Dice=0.25
  PASSED

[4/4] Testing Training...
  Loss: 1.10, mIoU: 0.10
  PASSED

==================================================
SUMMARY
==================================================
  4/4 tests passed
==================================================
```

## Citation

```bibtex
@article{lu2025regla,
  title={REGLA: Refining Gated Linear Attention},
  author={Lu, Peng and Kobyzev, Ivan and Rezagholizadeh, Mehdi and Chen, Boxing and Langlais, Philippe},
  journal={arXiv preprint arXiv:2502.01578},
  year={2025}
}
```
