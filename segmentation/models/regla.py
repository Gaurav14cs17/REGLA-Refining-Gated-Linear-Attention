"""
REGLA Segmentation Model

Refined Gated Linear Attention (REGLA) for semantic image segmentation.

Key Components:
    1. Safe Exponential Feature Maps - Bounded inner products via normalization
    2. Variance Reduction Scaling - Theoretically-derived scaling factor
    3. Refined Gating Mechanism - Better gradient flow near saturation

Complexity: O(N) linear attention vs O(N²) for softmax attention

Reference:
    "REGLA: Refining Gated Linear Attention" (Lu et al., 2025)
    https://arxiv.org/abs/2502.01578
"""

import math
import torch
import torch.nn as nn
from typing import Optional

from .common import PatchEmbed, PositionalEncoding2D, SegmentationDecoder


def variance_reduction_scale(feature_dim: int) -> float:
    """
    Compute variance reduction scaling for exponential feature maps.
    
    Based on Theorem 3.1: Var(z) = e²(e² - 1)d
    Scaling factor: 1 / (e * sqrt(d * (e² - 1)))
    
    Args:
        feature_dim: Dimension of feature maps
    
    Returns:
        Scaling factor for stable training
    """
    e = math.e
    return 1.0 / (e * math.sqrt(feature_dim * (e ** 2 - 1)))


class SafeExpFeatureMap(nn.Module):
    """
    Safe Exponential Feature Map for Linear Attention.
    
    Applies normalized exponential to ensure bounded inner products:
        φ(x) = exp(Wx - max(Wx))
    
    The max subtraction ensures numerical stability and bounds outputs to (0, 1].
    This guarantees: 0 < φ(q)ᵀφ(k) ≤ d
    
    Note: Variance reduction scaling is applied separately in the attention layer.
    """
    
    def __init__(self, input_dim: int, feature_dim: int):
        super().__init__()
        self.proj = nn.Linear(input_dim, feature_dim, bias=False)
        nn.init.xavier_uniform_(self.proj.weight)
    
    def forward(self, x: torch.Tensor, normalize_over: str = 'last') -> torch.Tensor:
        """
        Apply safe exponential feature map.
        
        Args:
            x: Input tensor of shape (..., input_dim)
            normalize_over: 
                'last' - max over last dim only (for query)
                'all' - max over last two dims (for key, more global normalization)
        
        Returns:
            Feature mapped tensor of shape (..., feature_dim)
        """
        proj = self.proj(x)
        
        if normalize_over == 'last':
            # Per-position max (for queries)
            proj_max = proj.max(dim=-1, keepdim=True).values
        else:
            # Global max across sequence and features (for keys)
            proj_max = proj.amax(dim=(-1, -2), keepdim=True)
        
        return torch.exp(proj - proj_max)


class RefinedGate(nn.Module):
    """
    Refined Gating Mechanism for improved gradient flow.
    
    Standard sigmoid: g = σ(Wx) suffers from vanishing gradients at saturation.
    
    Refined gate interpolates between lower and upper bounds:
        F = (1-r) * g² + r * (1-(1-g)²)
    
    where:
        g = σ(Wg·x) is the base gate
        r = σ(Wr·x) is the refining gate
    
    This provides non-zero gradients even when g → 0 or g → 1.
    """
    
    def __init__(self, dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, dim)
        self.refine_proj = nn.Linear(dim, dim)
        
        nn.init.xavier_uniform_(self.gate_proj.weight)
        nn.init.xavier_uniform_(self.refine_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)
        nn.init.zeros_(self.refine_proj.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate_proj(x))
        r = torch.sigmoid(self.refine_proj(x))
        
        lower = g ** 2
        upper = 1 - (1 - g) ** 2
        
        return (1 - r) * lower + r * upper


class REGLAAttention(nn.Module):
    """
    REGLA: Refined Gated Linear Attention.
    
    Combines:
        - Safe exponential feature maps (bounded)
        - Variance reduction scaling (stable)
        - Refined gating (better gradients)
    
    Linear attention recurrence (causal/recurrent mode):
        S_t = F_t ⊙ S_{t-1} + v_t ⊗ φ(k_t)ᵀ
        h_t = S_t · φ(q_t)
    
    For non-causal (bidirectional) mode used in segmentation:
        Uses chunked parallel computation with gated aggregation.
    
    Args:
        dim: Input dimension
        num_heads: Number of attention heads
        head_dim: Dimension per head
        feature_dim: Feature map dimension
        dropout: Dropout rate
        causal: Whether to use causal attention (for autoregressive tasks)
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        head_dim: int = 64,
        feature_dim: int = 64,
        dropout: float = 0.0,
        causal: bool = False
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.feature_dim = feature_dim
        self.inner_dim = num_heads * head_dim
        self.causal = causal
        self.scale = variance_reduction_scale(feature_dim)
        
        # QKV projections
        self.q_proj = nn.Linear(dim, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, dim, bias=False)
        
        # Safe exponential feature maps (separate for Q and K)
        self.query_map = SafeExpFeatureMap(head_dim, feature_dim)
        self.key_map = SafeExpFeatureMap(head_dim, feature_dim)
        
        # Refined gating - projects from head_dim
        self.gate_proj = nn.Linear(head_dim, head_dim)
        self.refine_proj = nn.Linear(head_dim, head_dim)
        
        # Normalization and dropout
        self.norm = nn.LayerNorm(head_dim)
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        for proj in [self.q_proj, self.k_proj, self.v_proj, self.out_proj]:
            nn.init.xavier_uniform_(proj.weight)
        nn.init.xavier_uniform_(self.gate_proj.weight)
        nn.init.xavier_uniform_(self.refine_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)
        nn.init.zeros_(self.refine_proj.bias)
    
    def _compute_refined_gate(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute refined gate values.
        
        F = (1-r) * g² + r * (1-(1-g)²)
        
        Args:
            x: Input tensor (B, H, N, D)
        Returns:
            Gate values (B, H, N, D)
        """
        g = torch.sigmoid(self.gate_proj(x))
        r = torch.sigmoid(self.refine_proj(x))
        
        lower = g ** 2
        upper = 1 - (1 - g) ** 2
        
        return (1 - r) * lower + r * upper
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        
        # Project to Q, K, V and reshape to heads: (B, H, N, D)
        q = self.q_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply safe exponential feature maps with variance reduction scaling
        phi_q = self.query_map(q, normalize_over='last') * self.scale  # (B, H, N, F)
        phi_k = self.key_map(k, normalize_over='all') * self.scale      # (B, H, N, F)
        
        # Compute refined gating values
        gates = self._compute_refined_gate(q)  # (B, H, N, D)
        
        if self.causal:
            # Recurrent mode: S_t = F_t ⊙ S_{t-1} + v_t ⊗ φ(k_t)ᵀ
            out = self._causal_linear_attention(phi_q, phi_k, v, gates)
        else:
            # Bidirectional mode: Gated linear attention for vision
            out = self._bidirectional_linear_attention(phi_q, phi_k, v, gates)
        
        # LayerNorm per head
        out = self.norm(out)
        
        # Merge heads and project
        out = out.transpose(1, 2).reshape(B, N, self.inner_dim)
        out = self.out_proj(out)
        
        return self.dropout(out)
    
    def _causal_linear_attention(
        self,
        phi_q: torch.Tensor,
        phi_k: torch.Tensor,
        v: torch.Tensor,
        gates: torch.Tensor
    ) -> torch.Tensor:
        """
        Causal linear attention with recurrent state.
        
        S_t = F_t ⊙ S_{t-1} + v_t ⊗ φ(k_t)ᵀ
        h_t = S_t · φ(q_t)
        """
        B, H, N, D = v.shape
        F = self.feature_dim
        
        # Initialize state: (B, H, D, F)
        S = torch.zeros(B, H, D, F, device=v.device, dtype=v.dtype)
        outputs = []
        
        for t in range(N):
            # Get timestep values
            v_t = v[:, :, t, :]          # (B, H, D)
            phi_k_t = phi_k[:, :, t, :]  # (B, H, F)
            phi_q_t = phi_q[:, :, t, :]  # (B, H, F)
            F_t = gates[:, :, t, :]      # (B, H, D)
            
            # Outer product: v_t ⊗ φ(k_t)ᵀ -> (B, H, D, F)
            kv_t = torch.einsum('bhd,bhf->bhdf', v_t, phi_k_t)
            
            # Recurrent update: S_t = F_t ⊙ S_{t-1} + kv_t
            S = F_t.unsqueeze(-1) * S + kv_t
            
            # Output: h_t = S_t · φ(q_t)
            h_t = torch.einsum('bhdf,bhf->bhd', S, phi_q_t)
            
            # Normalize by sum of keys for stability
            z_t = phi_k[:, :, :t+1, :].sum(dim=2)  # (B, H, F)
            z_out = torch.einsum('bhf,bhf->bh', z_t, phi_q_t)  # (B, H)
            h_t = h_t / (z_out.unsqueeze(-1) + 1e-6)
            
            outputs.append(h_t)
        
        return torch.stack(outputs, dim=2)  # (B, H, N, D)
    
    def _bidirectional_linear_attention(
        self,
        phi_q: torch.Tensor,
        phi_k: torch.Tensor,
        v: torch.Tensor,
        gates: torch.Tensor
    ) -> torch.Tensor:
        """
        Bidirectional gated linear attention for vision tasks.
        
        Uses parallel computation with gated aggregation:
        1. Compute KV = Σ (g_i · v_i ⊗ φ(k_i)ᵀ)  - gated key-value accumulation
        2. Output = KV · φ(q)                    - query-based retrieval
        
        This maintains O(N) complexity while being bidirectional.
        """
        B, H, N, D = v.shape
        
        # Apply gating to values before aggregation
        # gates: (B, H, N, D), v: (B, H, N, D)
        gated_v = gates * v  # (B, H, N, D)
        
        # Compute gated KV matrix: Σ (gated_v_i ⊗ φ(k_i)ᵀ) -> (B, H, D, F)
        kv = torch.einsum('bhnd,bhnf->bhdf', gated_v, phi_k)
        
        # Output: KV · φ(q) -> (B, H, N, D)
        out = torch.einsum('bhdf,bhnf->bhnd', kv, phi_q)
        
        # Normalize by weighted sum of keys for numerical stability
        # z = Σ g_i · φ(k_i)
        gated_phi_k = gates.mean(dim=-1, keepdim=True) * phi_k  # (B, H, N, F)
        z = gated_phi_k.sum(dim=2)  # (B, H, F)
        z_out = torch.einsum('bhf,bhnf->bhn', z, phi_q)  # (B, H, N)
        out = out / (z_out.unsqueeze(-1) + 1e-6)
        
        return out


class REGLABlock(nn.Module):
    """
    REGLA Transformer Block.
    
    Architecture:
        x → LayerNorm → REGLA Attention → + → LayerNorm → MLP → +
            └──────────────────────────────┘    └───────────────┘
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        head_dim: int = 64,
        feature_dim: int = 64,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(dim)
        self.attn = REGLAAttention(dim, num_heads, head_dim, feature_dim, dropout)
        
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class REGLASegmentation(nn.Module):
    """
    REGLA Segmentation Model.
    
    Encoder-decoder architecture using Refined Gated Linear Attention
    for efficient semantic segmentation.
    
    Architecture:
        Image → PatchEmbed → PositionalEncoding → [REGLABlock] × depth 
              → LayerNorm → Decoder → Segmentation Map
    
    Advantages over ViT:
        - O(N) vs O(N²) attention complexity
        - Constant memory during inference
        - Better gradient flow via refined gating
        - Stable training via bounded feature maps
    
    Args:
        img_size: Input image size
        patch_size: Patch size for embedding
        in_channels: Input channels (3 for RGB)
        num_classes: Number of segmentation classes
        embed_dim: Embedding dimension
        depth: Number of transformer blocks
        num_heads: Number of attention heads
        head_dim: Dimension per head
        feature_dim: Feature map dimension
        mlp_ratio: MLP expansion ratio
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 21,
        embed_dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        head_dim: int = 64,
        feature_dim: int = 64,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()
        self.model_name = "REGLA"
        
        # Encoder
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        self.pos_embed = PositionalEncoding2D(embed_dim, img_size // patch_size)
        
        self.blocks = nn.ModuleList([
            REGLABlock(embed_dim, num_heads, head_dim, feature_dim, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        
        # Decoder
        self.decoder = SegmentationDecoder(embed_dim, num_classes, img_size, patch_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input images (B, C, H, W)
        
        Returns:
            Segmentation logits (B, num_classes, H, W)
        """
        # Encode
        x = self.patch_embed(x)
        x = self.pos_embed(x)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        
        # Decode
        return self.decoder(x)
    
    def get_num_params(self) -> int:
        """Return total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def get_complexity(self) -> str:
        """Return attention complexity."""
        return "O(N) - Linear"


# Model variants
REGLA_CONFIGS = {
    'tiny': {
        'embed_dim': 192,
        'depth': 4,
        'num_heads': 4,
        'head_dim': 48,
        'feature_dim': 48
    },
    'small': {
        'embed_dim': 384,
        'depth': 6,
        'num_heads': 6,
        'head_dim': 64,
        'feature_dim': 64
    },
    'base': {
        'embed_dim': 768,
        'depth': 12,
        'num_heads': 12,
        'head_dim': 64,
        'feature_dim': 64
    },
    'large': {
        'embed_dim': 1024,
        'depth': 24,
        'num_heads': 16,
        'head_dim': 64,
        'feature_dim': 64
    }
}


def create_regla_segmentation(
    variant: str = 'small',
    img_size: int = 224,
    num_classes: int = 21,
    **kwargs
) -> REGLASegmentation:
    """
    Create REGLA segmentation model.
    
    Args:
        variant: Model size ('tiny', 'small', 'base', 'large')
        img_size: Input image size
        num_classes: Number of segmentation classes
        **kwargs: Override config values
    
    Returns:
        REGLASegmentation model
    
    Example:
        >>> model = create_regla_segmentation('small', num_classes=21)
        >>> model = create_regla_segmentation('base', img_size=512, num_classes=150)
    """
    if variant not in REGLA_CONFIGS:
        raise ValueError(f"Unknown variant: {variant}. Choose from {list(REGLA_CONFIGS.keys())}")
    
    config = REGLA_CONFIGS[variant].copy()
    config.update(img_size=img_size, num_classes=num_classes)
    config.update(kwargs)
    
    return REGLASegmentation(**config)
