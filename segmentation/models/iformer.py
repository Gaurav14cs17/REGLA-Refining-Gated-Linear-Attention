"""
iFormer Segmentation Model

Inception-Transformer combining multi-scale convolutions with attention.
- Multi-scale local features (1x1, 3x3, 5x5 convolutions)
- Global context via self-attention
- Quadratic O(N²) complexity

Reference: Inspired by "Inception Transformer" (Si et al., 2022)
"""

import torch
import torch.nn as nn
from einops import rearrange

from .common import PatchEmbed, PositionalEncoding2D, SegmentationDecoder


class InceptionMixer(nn.Module):
    """Inception-style mixer combining multi-scale convolutions with attention."""
    
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        
        # Multi-scale convolutions
        self.conv1x1 = nn.Conv2d(dim, dim // 4, 1)
        self.conv3x3 = nn.Conv2d(dim, dim // 4, 3, padding=1)
        self.conv5x5 = nn.Conv2d(dim, dim // 4, 5, padding=2)
        self.pool_conv = nn.Sequential(
            nn.AvgPool2d(3, stride=1, padding=1),
            nn.Conv2d(dim, dim // 4, 1)
        )
        
        # Attention branch
        self.attn_dim = dim // 2
        self.attn_heads = max(1, num_heads // 2)
        self.head_dim = self.attn_dim // self.attn_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, self.attn_dim * 3)
        self.attn_proj = nn.Linear(self.attn_dim, dim // 2)
        
        # Fusion
        self.fusion = nn.Conv2d(dim + dim // 2, dim, 1)
        self.norm = nn.BatchNorm2d(dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        
        # Local features via convolutions
        x_2d = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)
        local_feat = torch.cat([
            self.conv1x1(x_2d),
            self.conv3x3(x_2d),
            self.conv5x5(x_2d),
            self.pool_conv(x_2d)
        ], dim=1)
        
        # Global features via attention
        qkv = self.qkv(x).reshape(B, N, 3, self.attn_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        global_feat = (attn @ v).transpose(1, 2).reshape(B, N, self.attn_dim)
        global_feat = self.attn_proj(global_feat)
        global_feat = rearrange(global_feat, 'b (h w) c -> b c h w', h=H, w=W)
        
        # Fusion
        combined = torch.cat([local_feat, global_feat], dim=1)
        out = self.fusion(combined)
        out = self.norm(out)
        out = rearrange(out, 'b c h w -> b (h w) c')
        
        return self.dropout(out)


class iFormerBlock(nn.Module):
    """iFormer block with inception mixer and MLP."""
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = InceptionMixer(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x), H, W)
        x = x + self.mlp(self.norm2(x))
        return x


class iFormerSegmentation(nn.Module):
    """
    iFormer Segmentation Model.
    
    Combines inception-style convolutions with attention.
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
        self.model_name = "iFormer"
        self.grid_size = img_size // patch_size
        
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        self.pos_embed = PositionalEncoding2D(embed_dim, img_size // patch_size)
        
        self.encoder = nn.ModuleList([
            iFormerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.decoder = SegmentationDecoder(embed_dim, num_classes, img_size, patch_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = self.pos_embed(x)
        
        H = W = self.grid_size
        for block in self.encoder:
            x = block(x, H, W)
        
        x = self.norm(x)
        return self.decoder(x)
    
    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
    
    def get_complexity(self) -> str:
        """Return attention complexity."""
        return "O(N²) - Quadratic"


def create_iformer_segmentation(variant: str = 'small', **kwargs):
    """Create iFormer model with preset configurations."""
    configs = {
        'tiny': {'embed_dim': 192, 'depth': 4, 'num_heads': 4},
        'small': {'embed_dim': 384, 'depth': 6, 'num_heads': 6},
        'base': {'embed_dim': 768, 'depth': 12, 'num_heads': 12},
    }
    config = configs.get(variant, configs['small'])
    config.update(kwargs)
    return iFormerSegmentation(**config)
