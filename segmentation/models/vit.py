"""
ViT Segmentation Model

Vision Transformer with standard softmax attention for segmentation.
- Quadratic O(N²) complexity
- Standard transformer architecture

Reference: "An Image is Worth 16x16 Words" (Dosovitskiy et al., 2020)
"""

import torch
import torch.nn as nn

from .common import PatchEmbed, PositionalEncoding2D, SegmentationDecoder


class ViTAttention(nn.Module):
    """Standard multi-head self-attention with softmax."""
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        dropout: float = 0.0
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        
        return self.dropout(x)


class ViTBlock(nn.Module):
    """Standard ViT transformer block."""
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = ViTAttention(dim, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViTSegmentation(nn.Module):
    """
    ViT Segmentation Model.
    
    Uses standard softmax attention with O(N²) complexity.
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
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        **kwargs
    ):
        super().__init__()
        self.model_name = "ViT"
        
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        self.pos_embed = PositionalEncoding2D(embed_dim, img_size // patch_size)
        
        self.encoder = nn.ModuleList([
            ViTBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.decoder = SegmentationDecoder(embed_dim, num_classes, img_size, patch_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = self.pos_embed(x)
        
        for block in self.encoder:
            x = block(x)
        
        x = self.norm(x)
        return self.decoder(x)
    
    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
    
    def get_complexity(self) -> str:
        """Return attention complexity."""
        return "O(N²) - Quadratic"


def create_vit_segmentation(variant: str = 'small', **kwargs):
    """Create ViT model with preset configurations."""
    configs = {
        'tiny': {'embed_dim': 192, 'depth': 4, 'num_heads': 3},
        'small': {'embed_dim': 384, 'depth': 6, 'num_heads': 6},
        'base': {'embed_dim': 768, 'depth': 12, 'num_heads': 12},
    }
    config = configs.get(variant, configs['small'])
    config.update(kwargs)
    return ViTSegmentation(**config)
