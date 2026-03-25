"""
Segmentation Models

- REGLA: Refined Gated Linear Attention (O(N) complexity)
- ViT: Vision Transformer with softmax attention (O(N²) complexity)
- iFormer: Inception-Transformer hybrid (O(N²) complexity)
"""

from .regla import REGLASegmentation, create_regla_segmentation
from .vit import ViTSegmentation, create_vit_segmentation
from .iformer import iFormerSegmentation, create_iformer_segmentation
from .common import PatchEmbed, PositionalEncoding2D, SegmentationDecoder

__all__ = [
    'REGLASegmentation',
    'ViTSegmentation',
    'iFormerSegmentation',
    'create_regla_segmentation',
    'create_vit_segmentation',
    'create_iformer_segmentation',
    'PatchEmbed',
    'PositionalEncoding2D',
    'SegmentationDecoder'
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
