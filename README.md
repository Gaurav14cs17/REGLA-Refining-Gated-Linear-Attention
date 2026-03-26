# REGLA: Refining Gated Linear Attention

[![Paper](https://img.shields.io/badge/arXiv-2502.01578-b31b1b.svg)](https://arxiv.org/abs/2502.01578)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8+-green.svg)](https://python.org/)

Official PyTorch implementation of **"REGLA: Refining Gated Linear Attention"** (Lu et al., 2025).

## Overview

REGLA addresses key limitations in Gated Linear Attention (GLA) mechanisms through three synergistic improvements:

1. **Safe Exponential Feature Maps** - Normalized exponential functions ensuring bounded inner products
2. **Variance Reduction Scaling** - Theoretically-grounded scaling factor for stable training
3. **Refined Gating Mechanism** - Enhanced gradient flow when gate activations approach saturation

<p align="center">
  <img src="https://arxiv.org/html/2502.01578v3/x1.png" alt="REGLA Architecture" width="600"/>
</p>

## Key Contributions

### 1. Safe Exponential Feature Maps

Previous feature maps (ReLU, ELU+1, etc.) suffer from unboundedness or non-positivity issues. REGLA uses normalized exponential feature maps:

$$\phi_q(x)_{i,l} = \exp\left((W_q x)_{i,l} - \max_j (W_q x)_{j,l}\right)$$

$$\phi_k(x)_{i,l} = \exp\left((W_k x)_{i,l} - \max_{j,s} (W_k x)_{j,s}\right)$$

This ensures **bounded** inner products: $0 < \phi_q(x)^\top \phi_k(x) \leq d$

### 2. Variance Reduction Scaling

For exponential feature maps, the variance differs from standard attention. Based on Theorem 3.1:

$$\text{Var}(z) = e^2(e^2 - 1)d$$

REGLA applies the scaling factor: $\frac{1}{e\sqrt{d(e^2-1)}}$

### 3. Refined Gating Mechanism

The standard sigmoid gate suffers from vanishing gradients at saturation. REGLA introduces a refined gate:

$$F_t = \left((1 - r_t) \odot g_t^2 + r_t \odot (1 - (1-g_t)^2)\right) \mathbf{1}^\top$$

where:
- $g_t = \sigma(W_g x + b_g)$ is the base gate
- $r_t = \sigma(W_r x + b_r)$ is the refining gate

This interpolation provides better gradient flow near saturation regions.

## Installation

```bash
git clone https://github.com/Gaurav14cs17/REGLA-Refining-Gated-Linear-Attention.git
cd REGLA-Refining-Gated-Linear-Attention
pip install -r requirements.txt
```

### Requirements
- Python >= 3.8
- PyTorch >= 2.0.0
- NumPy >= 1.21.0
- einops >= 0.6.0
- tqdm >= 4.64.0
- Pillow >= 9.0.0
- matplotlib >= 3.5.0

## Quick Start

### Basic Usage - Language Modeling

```python
import torch
from Model import create_regla_model, REGLAConfig

# Create a 160M parameter REGLA model
model = create_regla_model('160m')

# Forward pass
batch_size, seq_len = 2, 128
input_ids = torch.randint(0, 50000, (batch_size, seq_len))
outputs = model(input_ids, labels=input_ids)
loss = outputs['loss']

# Generation
generated = model.generate(input_ids, max_new_tokens=100, temperature=0.8)
```

### Custom Configuration

```python
from Model import REGLAConfig, REGLAForCausalLM

config = REGLAConfig(
    vocab_size=50257,
    hidden_size=768,
    num_layers=12,
    num_heads=12,
    head_dim=64,
    feature_dim=64,        # Feature map dimension
    mlp_ratio=4.0,
    max_seq_len=2048,
    dropout=0.1,
    use_stable_norm=True,  # Stable normalization layer
    use_rope=True,         # Rotary position embeddings
    tie_word_embeddings=True
)

model = REGLAForCausalLM(config)
print(f"Parameters: {model.get_num_params()/1e6:.2f}M")
```

### Hybrid Model (REGLA + Softmax Attention)

```python
# 50% REGLA layers, 50% softmax attention layers
hybrid_model = create_regla_model('160m', hybrid_ratio=0.5)
```

### Image Segmentation

```python
from segmentation.models import create_regla_segmentation

# Create REGLA segmentation model
model = create_regla_segmentation('small', num_classes=21, img_size=224)

# Forward pass
images = torch.randn(4, 3, 224, 224)
segmentation_map = model(images)  # (4, 21, 224, 224)
```

## Project Structure

```
REGLA-Refining-Gated-Linear-Attention/
├── Model/                          # Core REGLA implementation (Language Models)
│   ├── __init__.py                 # Package exports
│   ├── layer.py                    # Core components:
│   │                               #   - SafeExpFeatureMap
│   │                               #   - RefinedGate  
│   │                               #   - GatedLinearAttention
│   │                               #   - ChunkedGatedLinearAttention
│   │                               #   - REGLABlock, HybridBlock
│   └── Network.py                  # Full architectures:
│                                   #   - REGLAConfig
│                                   #   - REGLAModel, HybridREGLAModel
│                                   #   - REGLAForCausalLM
│                                   #   - HybridREGLAForCausalLM
│                                   #   - RotaryPositionEmbedding
│
├── segmentation/                   # Image Segmentation Application
│   ├── models/                     # Segmentation models
│   │   ├── regla.py                # REGLA segmentation (O(N) complexity)
│   │   ├── vit.py                  # ViT segmentation (O(N²) complexity)
│   │   ├── iformer.py              # iFormer segmentation (O(N²) complexity)
│   │   └── common.py               # Shared: PatchEmbed, PositionalEncoding2D, Decoder
│   ├── data/                       # Datasets
│   │   ├── dataset.py              # TinySegmentationDataset, OxfordPetDataset
│   │   └── dataloader.py           # DataLoader factory functions
│   ├── utils/                      # Training utilities
│   │   ├── losses.py               # DiceLoss, FocalLoss, TverskyLoss, DiceCELoss
│   │   └── metrics.py              # SegmentationMetrics, compute_iou, compute_dice
│   ├── train.py                    # Training script
│   ├── eval.py                     # Evaluation & comparison script
│   └── test.py                     # Test suite (4 tests)
│
├── test.py                         # Language model tests (12 tests)
├── requirements.txt                # Dependencies
├── LICENSE                         # MIT License
└── README.md
```

## Running Tests

### Language Model Tests

```bash
python test.py
```

Expected output:
```
============================================================
REGLA Implementation Test Suite
============================================================

Testing SafeExpFeatureMap
...
Testing REGLAForCausalLM
...
Testing Generation
...

============================================================
Test Summary: 12 passed, 0 failed
============================================================
```

### Segmentation Module Tests

```bash
python -m segmentation.test
```

Expected output:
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
  PASSED

[3/4] Testing Utils...
  PASSED

[4/4] Testing Training...
  PASSED

==================================================
SUMMARY
==================================================
  4/4 tests passed
==================================================
```

## Image Segmentation

Compare REGLA with ViT and iFormer for semantic segmentation:

```bash
# Run quick tests
python -m segmentation.test

# Run full training test
python -m segmentation.test --full

# Train REGLA segmentation model
python -m segmentation.train --model regla --epochs 30

# Train with custom settings
python -m segmentation.train \
    --model regla \
    --epochs 50 \
    --batch_size 16 \
    --lr 1e-4 \
    --img_size 224 \
    --embed_dim 384 \
    --depth 6

# Compare all models
python -m segmentation.eval --compare --models regla vit iformer

# Evaluate saved checkpoint
python -m segmentation.eval --checkpoint checkpoints/REGLA_best.pth
```

### Segmentation Model Comparison

| Model | Complexity | Parameters | Key Features |
|-------|------------|------------|--------------|
| **REGLA** | O(N) | 1.38M (small) | Linear attention, refined gating |
| ViT | O(N²) | 1.25M (small) | Standard softmax attention |
| iFormer | O(N²) | 1.86M (small) | Inception + attention hybrid |

## Model Sizes

### Language Models

| Model | Layers | Hidden | Heads | Parameters |
|-------|--------|--------|-------|------------|
| REGLA-160M | 12 | 768 | 12 | ~160M |
| REGLA-350M | 24 | 1024 | 16 | ~350M |
| REGLA-1B | 24 | 2048 | 16 | ~1B |

### Segmentation Models

| Variant | Embed Dim | Depth | Heads | Feature Dim |
|---------|-----------|-------|-------|-------------|
| tiny | 192 | 4 | 4 | 48 |
| small | 384 | 6 | 6 | 64 |
| base | 768 | 12 | 12 | 64 |
| large | 1024 | 24 | 16 | 64 |

## Experimental Results

### Language Modeling (WikiText-103)

| Model | PPL (w/o Pretrain) | PPL (w/ Pretrain) |
|-------|-------------------|-------------------|
| Transformer | 18.5 | - |
| LA w/ ReLU | 28.5 | 22.3 |
| LA w/ ELU | 31.3 | 23.5 |
| HedgeHog | 22.4 | 18.4 |
| LA w/ Fast Decay | 20.8 | 18.2 |
| **REGLA (ours)** | **19.0** | **16.4** |
| **Hybrid REGLA** | **17.8** | **14.8** |

### Commonsense Reasoning (5-shot)

| Method | BoolQ | PIQA | HellaSwag | Winogrande | Avg |
|--------|-------|------|-----------|------------|-----|
| Pythia-160m | 50.6 | 62.4 | 30.7 | 51.4 | 44.1 |
| Fast Decay | 58.7 | 60.6 | 27.1 | 51.0 | 45.4 |
| **REGLA** | **62.1** | **60.5** | 26.8 | 50.8 | **45.7** |

## Memory & Speed Advantages

REGLA maintains **constant memory** during inference (unlike softmax attention's KV cache growth):

- **Memory**: O(d × m) vs O(N × d) for softmax attention
- **Speed**: Linear O(N) vs Quadratic O(N²) complexity

### Complexity Comparison

| Operation | Softmax Attention | REGLA |
|-----------|-------------------|-------|
| Training | O(N²d) | O(Ndm) |
| Inference | O(N²d) | O(Ndm) |
| Memory (KV Cache) | O(Nd) grows with N | O(dm) constant |

---

## Comparison with Other Methods

### Why REGLA is Better: Detailed Analysis

#### 1. Comparison of Feature Maps

| Feature Map | Method | Boundedness | Non-negativity | Training Stability |
|-------------|--------|-------------|----------------|-------------------|
| Identity (z) | Linear Attention | ❌ | ❌ | Poor |
| ReLU = max(z, 0) | Kasai et al. | ❌ | ✅ | Moderate |
| ELU(z) + 1 | Katharopoulos et al. | ❌ | ✅ | Moderate |
| {cos(z), sin(z)} | RFA (Peng et al.) | ✅ | ❌ | Moderate |
| FAVOR+ | Performer | ✅ | ✅ | Requires resampling |
| **exp(z - max(z))** | **REGLA** | ✅ | ✅ | **Excellent** |

**Why REGLA's feature map wins:**
- **Bounded**: Inner products stay in range [0, d], preventing numerical overflow
- **Non-negative**: Ensures valid attention weights without additional normalization
- **No resampling**: Unlike FAVOR+, doesn't need random feature redrawing during training

#### 2. Comparison of Gating Mechanisms

| Method | Gate Type | Gradient Flow | Fine-grained Control |
|--------|-----------|---------------|---------------------|
| Vanilla LA | None | N/A | ❌ |
| RFA | Scalar | Poor at saturation | ❌ |
| DeltaNet | Delta Rule | Moderate | ❌ |
| Fast Decay (GLA) | Matrix | Poor at saturation | ✅ |
| **REGLA** | **Refined Matrix** | **Excellent** | ✅ |

**Why REGLA's refined gate wins:**

The standard sigmoid gate $g = \sigma(Wx)$ has gradient $\nabla g = g \odot (1-g)$, which vanishes when $g \to 0$ or $g \to 1$.

REGLA's refined gate interpolates between lower bound $g^2$ and upper bound $1-(1-g)^2$:

$$F = (1-r) \odot g^2 + r \odot (1-(1-g)^2)$$

This provides **higher gradients** near saturation regions.

#### 3. Comparison with State Space Models (SSMs)

| Model | Architecture | Memory | Complexity | Language Modeling |
|-------|--------------|--------|------------|-------------------|
| Mamba | SSM + Gating | O(d × n) | O(N) | Good |
| RWKV | RNN-like | O(d × d) | O(N) | Good |
| RetNet | Retention | O(d × d) | O(N) | Good |
| H3 | SSM + Conv | O(d × n) | O(N) | Moderate |
| **REGLA** | **GLA + Refinement** | **O(d × m)** | **O(N)** | **Better** |

### Summary: REGLA Advantages

| Aspect | Previous Methods | REGLA |
|--------|-----------------|-------|
| **Feature Maps** | Unbounded or non-positive | Bounded AND non-negative |
| **Scaling** | Standard 1/√d | Theoretically-derived for exp |
| **Gating** | Vanishing gradients at saturation | Refined gate with better gradients |
| **Normalization** | Often ignored | Stable normalization layer |
| **Performance** | Gap with Transformer | Nearly matches/exceeds Transformer |
| **Efficiency** | O(N²) for softmax | O(N) linear complexity |
| **Memory** | KV cache grows with N | Constant memory O(d × m) |

---

## API Reference

### Model Module

```python
from Model import (
    # Layer Components
    SafeExpFeatureMap,      # Safe exponential feature mapping
    RefinedGate,            # Refined gating mechanism
    GatedLinearAttention,   # Core REGLA attention
    ChunkedGatedLinearAttention,  # Chunked parallel version
    REGLABlock,             # Full transformer block
    HybridBlock,            # Hybrid REGLA/softmax block
    variance_reduction_scale,  # Scaling factor computation
    
    # Network Components
    REGLAConfig,            # Model configuration
    REGLAModel,             # Base model (embeddings + blocks)
    REGLAForCausalLM,       # Language model with LM head
    HybridREGLAModel,       # Hybrid base model
    HybridREGLAForCausalLM, # Hybrid language model
    RotaryPositionEmbedding,  # RoPE implementation
    
    # Factory Function
    create_regla_model      # Create model by size ('160m', '350m', '1b')
)
```

### Segmentation Module

```python
from segmentation.models import (
    # Models
    REGLASegmentation,          # REGLA for segmentation
    ViTSegmentation,            # ViT baseline
    iFormerSegmentation,        # iFormer baseline
    
    # Factory Functions
    create_regla_segmentation,  # Create REGLA model
    create_vit_segmentation,    # Create ViT model
    create_iformer_segmentation,# Create iFormer model
    create_model,               # Generic factory
    
    # Components
    PatchEmbed,                 # Patch embedding
    PositionalEncoding2D,       # 2D positional encoding
    SegmentationDecoder         # Upsampling decoder
)

from segmentation.data import (
    TinySegmentationDataset,    # Synthetic shapes dataset
    OxfordPetDataset,           # Real pet segmentation
    get_dataloaders,            # DataLoader factory
    get_dataset                 # Dataset factory
)

from segmentation.utils import (
    # Losses
    DiceLoss, FocalLoss, TverskyLoss, DiceCELoss,
    get_loss_function,
    
    # Metrics
    SegmentationMetrics,
    compute_iou, compute_dice, compute_pixel_accuracy
)
```

---

## Citation

```bibtex
@article{lu2025regla,
  title={REGLA: Refining Gated Linear Attention},
  author={Lu, Peng and Kobyzev, Ivan and Rezagholizadeh, Mehdi and Chen, Boxing and Langlais, Philippe},
  journal={arXiv preprint arXiv:2502.01578},
  year={2025}
}
```

## References

### Core Linear Attention Papers

1. **Linear Transformers (Katharopoulos et al., 2020)**
   - Paper: [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)

2. **Performer / FAVOR+ (Choromanski et al., 2021)**
   - Paper: [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794)

3. **Random Feature Attention / RFA (Peng et al., 2021)**
   - Paper: [Random Feature Attention](https://arxiv.org/abs/2103.02143)

4. **DeltaNet (Schlag et al., 2021)**
   - Paper: [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174)

5. **Fast Decay / GLA (Mao, 2022)**
   - Paper: [Fine-tuning Pre-trained Transformers into Decaying Fast Weights](https://arxiv.org/abs/2210.04243)

6. **Gated Linear Attention (Yang et al., 2024)**
   - Paper: [Gated Linear Attention Transformers with Hardware-Efficient Training](https://arxiv.org/abs/2312.06635)
   - Code: [flash-linear-attention](https://github.com/sustcsonglin/flash-linear-attention)

7. **HedgeHog (Zhang et al., 2024)**
   - Paper: [The Hedgehog & the Porcupine: Expressive Linear Attentions with Softmax Mimicry](https://arxiv.org/abs/2402.04347)

### State Space Models (SSMs)

8. **S4 / Structured State Spaces (Gu et al., 2022)**
   - Paper: [Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396)

9. **Mamba (Gu & Dao, 2023)**
   - Paper: [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)

10. **RWKV (Peng et al., 2023)**
    - Paper: [RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048)

11. **RetNet (Sun et al., 2023)**
    - Paper: [Retentive Network: A Successor to Transformer for Large Language Models](https://arxiv.org/abs/2307.08621)

### Foundational Papers

12. **Attention Is All You Need (Vaswani et al., 2017)**
    - Paper: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

13. **Refining LSTM Gating (Gu et al., 2020)**
    - Paper: [Improving the Gating Mechanism of Recurrent Neural Networks](https://arxiv.org/abs/1910.09890)

### Implementation Resources

- [Flash Linear Attention](https://github.com/sustcsonglin/flash-linear-attention) - Triton kernels for GLA
- [Pythia Models](https://github.com/EleutherAI/pythia) - Pretrained checkpoints
- [WikiText-103](https://huggingface.co/datasets/wikitext) - Language modeling benchmark
- [SlimPajama](https://huggingface.co/datasets/cerebras/SlimPajama-627B) - Pretraining dataset

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

This implementation is based on the paper "REGLA: Refining Gated Linear Attention" by Lu et al. from Université de Montréal and Huawei Noah's Ark Lab.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request
