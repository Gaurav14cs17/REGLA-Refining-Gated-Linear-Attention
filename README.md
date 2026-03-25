# REGLA: Refining Gated Linear Attention

[![Paper](https://img.shields.io/badge/arXiv-2502.01578-b31b1b.svg)](https://arxiv.org/abs/2502.01578)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

Official PyTorch implementation of **"REGLA: Refining Gated Linear Attention"** (Lu et al., 2025).

## Overview

REGLA addresses key limitations in Gated Linear Attention (GLA) mechanisms through three synergistic improvements:

1. **Safe Exponential Feature Maps** - Normalized exponential functions ensuring bounded inner products
2. **Variance Reduction Scaling** - Theoretically-grounded scaling factor for stable training
3. **Refined Gating Mechanism** - Enhanced gradient flow when gate activations approach saturation

<p align="center">
  <img src="https://arxiv.org/html/2502.01578v3/x1.png" alt="REGLA Architecture" width="400"/>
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
git clone https://github.com/REGLA-Refining-Gated-Linear-Attention/REGLA.git
cd REGLA
pip install -r requirements.txt
```

### Requirements
- Python >= 3.8
- PyTorch >= 2.0.0
- NumPy >= 1.21.0

## Quick Start

### Basic Usage

```python
from Model import create_regla_model, REGLAConfig

# Create a 160M parameter REGLA model
model = create_regla_model('160m')

# Forward pass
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
```

### Hybrid Model (REGLA + Softmax Attention)

```python
# 50% REGLA layers, 50% softmax attention layers
hybrid_model = create_regla_model('160m', hybrid_ratio=0.5)
```

## Project Structure

```
REGLA/
├── Model/                    # Core REGLA implementation
│   ├── __init__.py           # Package exports
│   ├── layer.py              # Core components (SafeExpFeatureMap, RefinedGate, etc.)
│   └── Network.py            # Network architectures (REGLAForCausalLM, etc.)
│
├── segmentation/             # Image Segmentation (REGLA vs ViT vs iFormer)
│   ├── train.py              # Training script
│   ├── eval.py               # Evaluation script
│   ├── test.py               # Testing script
│   ├── models/               # Segmentation models
│   │   ├── regla.py          # REGLA segmentation (O(N))
│   │   ├── vit.py            # ViT segmentation (O(N²))
│   │   └── iformer.py        # iFormer segmentation
│   ├── data/                 # Dataset and dataloaders
│   └── utils/                # Losses and metrics
│
├── test.py                   # Language model tests
├── requirements.txt
└── README.md
```

## Image Segmentation

Compare REGLA with ViT and iFormer for semantic segmentation:

```bash
# Run tests
python -m segmentation.test

# Train REGLA segmentation
python -m segmentation.train --model regla --epochs 30

# Compare all models
python -m segmentation.eval --compare --models regla vit iformer
```

See [segmentation/README.md](segmentation/README.md) for details.

## Model Sizes

| Model | Layers | Hidden | Heads | Parameters |
|-------|--------|--------|-------|------------|
| REGLA-160M | 12 | 768 | 12 | ~160M |
| REGLA-350M | 24 | 1024 | 16 | ~350M |
| REGLA-1B | 24 | 2048 | 16 | ~1B |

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

| Method | Gate Type | Update Rule | Gradient Flow | Fine-grained Control |
|--------|-----------|-------------|---------------|---------------------|
| Vanilla LA | None | $S_t = S_{t-1} + v_t \phi(k_t)^\top$ | N/A | ❌ |
| RFA | Scalar | $S_t = g_t S_{t-1} + (1-g_t) v_t \phi(k_t)^\top$ | Poor at saturation | ❌ |
| DeltaNet | Delta Rule | $S_t = S_{t-1} - g_t S_{t-1} \phi'(k_t)\phi'(k_t) + g_t v_t \phi'(k_t)^\top$ | Moderate | ❌ |
| Fast Decay (GLA) | Matrix | $S_t = G_t \odot S_{t-1} + v_t \phi(k_t)^\top$ | Poor at saturation | ✅ |
| **REGLA** | **Refined Matrix** | $S_t = F_t \odot S_{t-1} + v_t \phi(k_t)^\top$ | **Excellent** | ✅ |

**Why REGLA's refined gate wins:**

The standard sigmoid gate $g = \sigma(Wx)$ has gradient $\nabla g = g \odot (1-g)$, which vanishes when $g \to 0$ or $g \to 1$.

REGLA's refined gate interpolates between lower bound $g^2$ and upper bound $1-(1-g)^2$:

$$F = (1-r) \odot g^2 + r \odot (1-(1-g)^2)$$

This provides **higher gradients** near saturation regions (see Figure 3 in paper).

#### 3. Comparison with State Space Models (SSMs)

| Model | Architecture | Memory | Complexity | Language Modeling |
|-------|--------------|--------|------------|-------------------|
| Mamba | SSM + Gating | O(d × n) | O(N) | Good |
| RWKV | RNN-like | O(d × d) | O(N) | Good |
| RetNet | Retention | O(d × d) | O(N) | Good |
| H3 | SSM + Conv | O(d × n) | O(N) | Moderate |
| **REGLA** | **GLA + Refinement** | **O(d × m)** | **O(N)** | **Better** |

**Why REGLA competes with SSMs:**
- Similar linear complexity O(N)
- Bounded constant memory during inference
- Better gradient flow through refined gating
- Can leverage existing transformer infrastructure

#### 4. Head-to-Head Performance Comparison

##### Training from Scratch (WikiText-103, PPL ↓ is better)

| Method | PPL | Gap to Transformer |
|--------|-----|-------------------|
| Transformer (Softmax) | 18.5 | - |
| Linear Attention (ReLU) | 28.5 | +10.0 |
| Linear Attention (ELU) | 31.3 | +12.8 |
| HedgeHog | 22.4 | +3.9 |
| GLA (Fast Decay) | 20.8 | +2.3 |
| **REGLA** | **19.0** | **+0.5** |
| **Hybrid REGLA** | **17.8** | **-0.7** ✨ |

**Key insight**: REGLA nearly matches Transformer performance, and Hybrid REGLA actually **surpasses** it!

##### Post-Linearization with Continual Pretraining

| Method | PPL | Improvement over baseline |
|--------|-----|--------------------------|
| LA w/ ReLU | 22.3 | - |
| LA w/ ELU | 23.5 | -1.2 |
| HedgeHog | 18.4 | +3.9 |
| GLA (Fast Decay) | 18.2 | +4.1 |
| **REGLA** | **16.4** | **+5.9** |
| **Hybrid REGLA** | **14.8** | **+7.5** |

#### 5. Why Each REGLA Component Matters (Ablation)

| Configuration | PPL |
|--------------|-----|
| REGLA w/ ReLU features | 21.5 |
| REGLA w/ ELU+1 features | 23.7 |
| REGLA w/ exp (no variance scaling) | 20.7 |
| **REGLA w/ exp + variance scaling** | **19.0** |

| Feature Dimension | PPL |
|-------------------|-----|
| 16 | 36.5 |
| 32 | 24.7 |
| 64 | 19.0 |
| 96 | 18.8 |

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

## Running Tests

```bash
python test.py
```

Expected output:
```
============================================================
Test Summary: 12 passed, 0 failed
============================================================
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

## References

### Core Linear Attention Papers

1. **Linear Transformers (Katharopoulos et al., 2020)**
   - Paper: [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)
   - Contribution: First to show linear attention as RNN, introduced ELU+1 feature map
   - Limitation: Unbounded feature maps, performance gap with softmax

2. **Performer / FAVOR+ (Choromanski et al., 2021)**
   - Paper: [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794)
   - Contribution: Random feature approximation of softmax kernel
   - Limitation: Requires random feature resampling, approximation error

3. **Random Feature Attention / RFA (Peng et al., 2021)**
   - Paper: [Random Feature Attention](https://arxiv.org/abs/2103.02143)
   - Contribution: Fourier features + scalar gating mechanism
   - Limitation: Scalar gate lacks fine-grained control

4. **DeltaNet (Schlag et al., 2021)**
   - Paper: [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174)
   - Contribution: Delta rule for memory updates, DPFP features
   - Limitation: Complex update rule, underperforms gating methods

5. **Fast Decay / GLA (Mao, 2022)**
   - Paper: [Fine-tuning Pre-trained Transformers into Decaying Fast Weights](https://arxiv.org/abs/2210.04243)
   - Contribution: Matrix-valued gates for fine-grained control
   - Limitation: Sigmoid saturation causes vanishing gradients

6. **Gated Linear Attention (Yang et al., 2024)**
   - Paper: [Gated Linear Attention Transformers with Hardware-Efficient Training](https://arxiv.org/abs/2312.06635)
   - Code: [flash-linear-attention](https://github.com/sustcsonglin/flash-linear-attention)
   - Contribution: Chunked parallel training, hardware optimization
   - Limitation: Still uses standard sigmoid gating

7. **HedgeHog (Zhang et al., 2024)**
   - Paper: [The Hedgehog & the Porcupine: Expressive Linear Attentions with Softmax Mimicry](https://arxiv.org/abs/2402.04347)
   - Contribution: Exponential features mimicking softmax properties
   - Limitation: Doesn't address gating saturation

### State Space Models (SSMs)

8. **S4 / Structured State Spaces (Gu et al., 2022)**
   - Paper: [Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396)
   - Contribution: HiPPO initialization, efficient convolution

9. **Mamba (Gu & Dao, 2023)**
   - Paper: [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)
   - Contribution: Input-dependent (selective) SSM, hardware-aware

10. **RWKV (Peng et al., 2023)**
    - Paper: [RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048)
    - Contribution: RNN-Transformer hybrid, linear complexity

11. **RetNet (Sun et al., 2023)**
    - Paper: [Retentive Network: A Successor to Transformer for Large Language Models](https://arxiv.org/abs/2307.08621)
    - Contribution: Retention mechanism with decay

### Foundational Papers

12. **Attention Is All You Need (Vaswani et al., 2017)**
    - Paper: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
    - Contribution: Original Transformer architecture

13. **LSTM (Hochreiter & Schmidhuber, 1997)**
    - Paper: [Long Short-Term Memory](https://www.bioinf.jku.at/publications/older/2604.pdf)
    - Contribution: Gating mechanisms for RNNs

14. **Refining LSTM Gating (Gu et al., 2020)**
    - Paper: [Improving the Gating Mechanism of Recurrent Neural Networks](https://arxiv.org/abs/1910.09890)
    - Contribution: Refined gating to improve gradient flow (used in REGLA)

### Evaluation & Datasets

15. **Pythia (Biderman et al., 2023)**
    - Paper: [Pythia: A Suite for Analyzing Large Language Models](https://arxiv.org/abs/2304.01373)
    - Code: [EleutherAI/pythia](https://github.com/EleutherAI/pythia)

16. **lm-evaluation-harness (Gao et al., 2023)**
    - Code: [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)

### Implementation Resources

- [Flash Linear Attention](https://github.com/sustcsonglin/flash-linear-attention) - Triton kernels for GLA
- [Pythia Models](https://github.com/EleutherAI/pythia) - Pretrained checkpoints
- [WikiText-103](https://huggingface.co/datasets/wikitext) - Language modeling benchmark
- [SlimPajama](https://huggingface.co/datasets/cerebras/SlimPajama-627B) - Pretraining dataset

## License

This project is released under the MIT License.

## Acknowledgements

This implementation is based on the paper "REGLA: Refining Gated Linear Attention" by Lu et al. from Université de Montréal and Huawei Noah's Ark Lab.
