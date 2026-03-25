"""
Common Components for Segmentation Models

- PatchEmbed: Image to patch embedding
- PositionalEncoding2D: 2D sinusoidal position encoding
- SegmentationDecoder: Progressive upsampling decoder
"""

import torch
import torch.nn as nn
import math
from einops import rearrange


class PatchEmbed(nn.Module):
    """Convert image to patch embeddings."""
    
    def __init__(
        self, 
        img_size: int = 224, 
        patch_size: int = 16, 
        in_channels: int = 3, 
        embed_dim: int = 768
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.grid_size = img_size // patch_size
        
        self.proj = nn.Conv2d(
            in_channels, embed_dim, 
            kernel_size=patch_size, stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = rearrange(x, 'b c h w -> b (h w) c')
        x = self.norm(x)
        return x


class PositionalEncoding2D(nn.Module):
    """2D sinusoidal positional encoding for images."""
    
    def __init__(self, embed_dim: int, grid_size: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.grid_size = grid_size
        
        pe = self._create_2d_sincos_embedding(embed_dim, grid_size)
        self.register_buffer('pe', pe)
    
    def _create_2d_sincos_embedding(self, embed_dim: int, grid_size: int) -> torch.Tensor:
        assert embed_dim % 4 == 0
        
        h = w = grid_size
        grid_h = torch.arange(h, dtype=torch.float32)
        grid_w = torch.arange(w, dtype=torch.float32)
        grid = torch.meshgrid(grid_h, grid_w, indexing='ij')
        grid = torch.stack(grid, dim=0).reshape(2, 1, h, w)
        
        dim_t = embed_dim // 4
        omega = torch.arange(dim_t, dtype=torch.float32) / dim_t
        omega = 1. / (10000 ** omega)
        
        out_h = grid[0].reshape(-1, 1) @ omega.unsqueeze(0)
        out_w = grid[1].reshape(-1, 1) @ omega.unsqueeze(0)
        
        pe = torch.cat([
            torch.sin(out_h), torch.cos(out_h),
            torch.sin(out_w), torch.cos(out_w)
        ], dim=1)
        
        return pe.unsqueeze(0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]


class SegmentationDecoder(nn.Module):
    """Progressive upsampling decoder for segmentation."""
    
    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        img_size: int = 224,
        patch_size: int = 16
    ):
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        
        self.decode1 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim // 2, 2, stride=2),
            nn.BatchNorm2d(embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim // 2, embed_dim // 2, 3, padding=1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.ReLU(inplace=True)
        )
        
        self.decode2 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim // 2, embed_dim // 4, 2, stride=2),
            nn.BatchNorm2d(embed_dim // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim // 4, embed_dim // 4, 3, padding=1),
            nn.BatchNorm2d(embed_dim // 4),
            nn.ReLU(inplace=True)
        )
        
        self.decode3 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim // 4, embed_dim // 8, 2, stride=2),
            nn.BatchNorm2d(embed_dim // 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim // 8, embed_dim // 8, 3, padding=1),
            nn.BatchNorm2d(embed_dim // 8),
            nn.ReLU(inplace=True)
        )
        
        self.decode4 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim // 8, embed_dim // 16, 2, stride=2),
            nn.BatchNorm2d(embed_dim // 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim // 16, embed_dim // 16, 3, padding=1),
            nn.BatchNorm2d(embed_dim // 16),
            nn.ReLU(inplace=True)
        )
        
        self.head = nn.Conv2d(embed_dim // 16, num_classes, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        H = W = int(math.sqrt(N))
        
        x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)
        
        x = self.decode1(x)
        x = self.decode2(x)
        x = self.decode3(x)
        x = self.decode4(x)
        x = self.head(x)
        
        return x
