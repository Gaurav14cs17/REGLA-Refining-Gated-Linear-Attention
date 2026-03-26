"""
Segmentation Models

- REGLA: Refined Gated Linear Attention (O(N) complexity)
- ViT: Vision Transformer with softmax attention (O(N²) complexity)
- iFormer: Inception-Transformer hybrid (O(N²) complexity)

Key REGLA Components:
- SafeExpFeatureMap: Bounded exponential feature mapping
- RefinedGate: Improved gating with better gradient flow
- REGLAAttention: Full attention layer with causal/bidirectional modes
- REGLABlock: Transformer block with REGLA attention
"""

from .regla import (
    REGLASegmentation,
    create_regla_segmentation,
    REGLAAttention,
    REGLABlock,
    SafeExpFeatureMap,
    RefinedGate,
    variance_reduction_scale,
    REGLA_CONFIGS
)
from .vit import ViTSegmentation, create_vit_segmentation
from .iformer import iFormerSegmentation, create_iformer_segmentation
from .common import PatchEmbed, PositionalEncoding2D, SegmentationDecoder

__all__ = [
    # REGLA components
    'REGLASegmentation',
    'create_regla_segmentation',
    'REGLAAttention',
    'REGLABlock',
    'SafeExpFeatureMap',
    'RefinedGate',
    'variance_reduction_scale',
    'REGLA_CONFIGS',
    # ViT
    'ViTSegmentation',
    'create_vit_segmentation',
    # iFormer
    'iFormerSegmentation',
    'create_iformer_segmentation',
    # Common components
    'PatchEmbed',
    'PositionalEncoding2D',
    'SegmentationDecoder',
    # Factory
    'create_model'
]


def create_model(name: str, **kwargs):
    """
    Factory function to create segmentation models.
    
    Args:
        name: Model name ('regla', 'vit', 'iformer')
        **kwargs: Model configuration
    
    Returns:
        Segmentation model
    """
    name = name.lower()
    if name == 'regla':
        return REGLASegmentation(**kwargs)
    elif name == 'vit':
        return ViTSegmentation(**kwargs)
    elif name == 'iformer':
        return iFormerSegmentation(**kwargs)
    else:
        raise ValueError(f"Unknown model: {name}. Choose from 'regla', 'vit', 'iformer'")
