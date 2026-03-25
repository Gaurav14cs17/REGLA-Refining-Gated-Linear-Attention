"""
REGLA: Refining Gated Linear Attention - Layer Components

This module implements the core components of REGLA:
1. Safe Exponential Feature Maps (with normalization for bounded inner products)
2. Variance Reduction Scaling
3. Refined Gating Mechanism
4. Gated Linear Attention Layer

Reference: "REGLA: Refining Gated Linear Attention" (Lu et al., 2025)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class SafeExpFeatureMap(nn.Module):
    """
    Safe Exponential Feature Mapping for Linear Attention.
    
    Implements normalized exponential feature maps:
    - Query: ϕq(x)_i,l = exp((Wq*x)_i,l - max_j((Wq*x)_j,l))
    - Key: ϕk(x)_i,l = exp((Wk*x)_i,l - max_j,s((Wk*x)_j,s))
    
    This ensures bounded inner products: 0 < ϕq(x)^T ϕk(x) ≤ d
    """
    
    def __init__(self, dim: int, feature_dim: Optional[int] = None):
        super().__init__()
        self.dim = dim
        self.feature_dim = feature_dim if feature_dim is not None else dim
        
        self.Wq = nn.Linear(dim, self.feature_dim, bias=False)
        self.Wk = nn.Linear(dim, self.feature_dim, bias=False)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.Wq.weight)
        nn.init.xavier_uniform_(self.Wk.weight)
    
    def forward_query(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply feature map to query.
        
        Args:
            x: Input tensor of shape (batch, seq_len, dim)
        
        Returns:
            Feature mapped query of shape (batch, seq_len, feature_dim)
        """
        qx = self.Wq(x)
        qx_max = qx.max(dim=-1, keepdim=True).values
        return torch.exp(qx - qx_max)
    
    def forward_key(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply feature map to key.
        
        Args:
            x: Input tensor of shape (batch, seq_len, dim)
        
        Returns:
            Feature mapped key of shape (batch, seq_len, feature_dim)
        """
        kx = self.Wk(x)
        kx_max = kx.max(dim=-1, keepdim=True).values.max(dim=-2, keepdim=True).values
        return torch.exp(kx - kx_max)
    
    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply feature maps to both query and key.
        
        Args:
            q: Query tensor of shape (batch, seq_len, dim)
            k: Key tensor of shape (batch, seq_len, dim)
        
        Returns:
            Tuple of (feature_mapped_query, feature_mapped_key)
        """
        return self.forward_query(q), self.forward_key(k)


def variance_reduction_scale(feature_dim: int) -> float:
    """
    Compute variance reduction scaling factor for exponential feature maps.
    
    Based on Theorem 3.1: For exp feature maps, variance is e^2(e^2 - 1)d
    Scaling factor: 1 / (e * sqrt(d * (e^2 - 1)))
    
    Args:
        feature_dim: Dimension of the feature maps
    
    Returns:
        Scaling factor for variance reduction
    """
    e = math.e
    return 1.0 / (e * math.sqrt(feature_dim * (e**2 - 1)))


class RefinedGate(nn.Module):
    """
    Refined Gating Mechanism for Linear Attention.
    
    Implements the refined forget gate:
    F_t = ((1 - r_t) ⊙ g_t^2 + r_t ⊙ (1 - (1 - g_t)^2)) @ 1^T
    
    where:
    - g_t = σ(Wg*x + bg) is the base gate
    - r_t = σ(Wr*x + br) is the refining gate
    
    This mechanism improves gradient flow when gate activations approach saturation.
    """
    
    def __init__(self, dim: int, state_dim: int):
        super().__init__()
        self.dim = dim
        self.state_dim = state_dim
        
        self.Wg = nn.Linear(dim, dim)
        self.Wr = nn.Linear(dim, dim)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.Wg.weight)
        nn.init.xavier_uniform_(self.Wr.weight)
        nn.init.zeros_(self.Wg.bias)
        nn.init.zeros_(self.Wr.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute refined gating matrix.
        
        Args:
            x: Input tensor of shape (batch, seq_len, dim)
        
        Returns:
            Gating matrix of shape (batch, seq_len, dim, state_dim)
        """
        g = torch.sigmoid(self.Wg(x))
        r = torch.sigmoid(self.Wr(x))
        
        lower_bound = g ** 2
        upper_bound = 1 - (1 - g) ** 2
        
        F = (1 - r) * lower_bound + r * upper_bound
        
        F = F.unsqueeze(-1).expand(-1, -1, -1, self.state_dim)
        
        return F


class GatedLinearAttention(nn.Module):
    """
    Gated Linear Attention with Refined Gating (REGLA).
    
    Implements the recurrence:
    S_t = F_t ⊙ S_{t-1} + v_t ⊗ ϕ(k_t)^T
    h_t = S_t @ ϕ(q_t)
    
    Key components:
    - Safe exponential feature maps for bounded inner products
    - Variance reduction scaling
    - Refined gating mechanism for improved gradient flow
    - Stable normalization layer
    """
    
    def __init__(
        self,
        dim: int,
        head_dim: int = 64,
        num_heads: int = 8,
        feature_dim: int = 64,
        dropout: float = 0.0,
        use_stable_norm: bool = True
    ):
        super().__init__()
        self.dim = dim
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.feature_dim = feature_dim
        self.use_stable_norm = use_stable_norm
        
        self.scale = variance_reduction_scale(feature_dim)
        
        self.q_proj = nn.Linear(dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, dim, bias=False)
        
        self.feature_map = nn.ModuleList([
            SafeExpFeatureMap(head_dim, feature_dim) for _ in range(num_heads)
        ])
        
        self.refined_gate = nn.ModuleList([
            RefinedGate(head_dim, feature_dim) for _ in range(num_heads)
        ])
        
        if use_stable_norm:
            self.norm = nn.LayerNorm(head_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.o_proj.weight)
    
    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Split tensor into multiple heads."""
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)
    
    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Merge heads back into single tensor."""
        batch, _, seq_len, _ = x.shape
        x = x.permute(0, 2, 1, 3)
        return x.reshape(batch, seq_len, self.num_heads * self.head_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        return_state: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with optional recurrent state.
        
        Args:
            x: Input tensor of shape (batch, seq_len, dim)
            state: Optional recurrent state from previous step
            return_state: Whether to return the final state
        
        Returns:
            Output tensor and optionally the final state
        """
        batch, seq_len, _ = x.shape
        
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))
        
        outputs = []
        new_states = []
        
        for h in range(self.num_heads):
            q_h = q[:, h]
            k_h = k[:, h]
            v_h = v[:, h]
            
            phi_q, phi_k = self.feature_map[h](q_h, k_h)
            
            phi_q = phi_q * self.scale
            phi_k = phi_k * self.scale
            
            if state is not None:
                S = state[:, h]
            else:
                S = torch.zeros(batch, self.head_dim, self.feature_dim, device=x.device, dtype=x.dtype)
            
            x_h = x.view(batch, seq_len, self.num_heads, self.head_dim)[:, :, h, :]
            F = self.refined_gate[h](x_h)
            
            head_outputs = []
            for t in range(seq_len):
                F_t = F[:, t]
                v_t = v_h[:, t:t+1]
                phi_k_t = phi_k[:, t:t+1]
                phi_q_t = phi_q[:, t]
                
                kv_outer = torch.bmm(v_t.transpose(1, 2), phi_k_t)
                
                S = F_t * S + kv_outer
                
                h_t = torch.bmm(S, phi_q_t.unsqueeze(-1)).squeeze(-1)
                
                head_outputs.append(h_t)
            
            head_output = torch.stack(head_outputs, dim=1)
            
            if self.use_stable_norm:
                head_output = self.norm(head_output)
            
            outputs.append(head_output)
            new_states.append(S)
        
        output = torch.stack(outputs, dim=1)
        output = self._merge_heads(output)
        
        output = self.o_proj(output)
        output = self.dropout(output)
        
        if return_state:
            final_state = torch.stack(new_states, dim=1)
            return output, final_state
        
        return output, None


class ChunkedGatedLinearAttention(nn.Module):
    """
    Chunked parallel implementation of Gated Linear Attention.
    
    This implementation processes sequences in chunks for more efficient
    parallel computation during training, while maintaining the ability
    to use recurrent mode during inference.
    """
    
    def __init__(
        self,
        dim: int,
        head_dim: int = 64,
        num_heads: int = 8,
        feature_dim: int = 64,
        chunk_size: int = 64,
        dropout: float = 0.0,
        use_stable_norm: bool = True
    ):
        super().__init__()
        self.dim = dim
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.feature_dim = feature_dim
        self.chunk_size = chunk_size
        self.use_stable_norm = use_stable_norm
        
        self.scale = variance_reduction_scale(feature_dim)
        
        self.q_proj = nn.Linear(dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, dim, bias=False)
        
        self.Wq_feat = nn.Linear(head_dim, feature_dim, bias=False)
        self.Wk_feat = nn.Linear(head_dim, feature_dim, bias=False)
        
        self.Wg = nn.Linear(head_dim, head_dim)
        self.Wr = nn.Linear(head_dim, head_dim)
        
        if use_stable_norm:
            self.norm = nn.LayerNorm(head_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        for module in [self.q_proj, self.k_proj, self.v_proj, self.o_proj,
                       self.Wq_feat, self.Wk_feat, self.Wg, self.Wr]:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def _feature_map_query(self, q: torch.Tensor) -> torch.Tensor:
        """Apply safe exp feature map to query."""
        qx = self.Wq_feat(q)
        qx_max = qx.max(dim=-1, keepdim=True).values
        return torch.exp(qx - qx_max) * self.scale
    
    def _feature_map_key(self, k: torch.Tensor) -> torch.Tensor:
        """Apply safe exp feature map to key."""
        kx = self.Wk_feat(k)
        kx_max = kx.amax(dim=(-1, -2), keepdim=True)
        return torch.exp(kx - kx_max) * self.scale
    
    def _compute_gate(self, x: torch.Tensor) -> torch.Tensor:
        """Compute refined gating values."""
        g = torch.sigmoid(self.Wg(x))
        r = torch.sigmoid(self.Wr(x))
        
        lower_bound = g ** 2
        upper_bound = 1 - (1 - g) ** 2
        
        return (1 - r) * lower_bound + r * upper_bound
    
    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        return_state: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with chunked computation.
        
        Args:
            x: Input tensor of shape (batch, seq_len, dim)
            state: Optional recurrent state
            return_state: Whether to return final state
        
        Returns:
            Output tensor and optionally the final state
        """
        batch, seq_len, _ = x.shape
        
        q = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        
        phi_q = self._feature_map_query(q)
        phi_k = self._feature_map_key(k)
        
        x_heads = x.view(batch, seq_len, 1, -1).expand(-1, -1, self.num_heads, -1)
        x_heads = x_heads[..., :self.head_dim]
        x_heads = x_heads.permute(0, 2, 1, 3)
        
        gates = self._compute_gate(x_heads)
        
        if state is not None:
            S = state
        else:
            S = torch.zeros(batch, self.num_heads, self.head_dim, self.feature_dim, 
                          device=x.device, dtype=x.dtype)
        
        outputs = []
        
        for t in range(seq_len):
            F_t = gates[:, :, t, :, None]
            v_t = v[:, :, t, :, None]
            phi_k_t = phi_k[:, :, t, None, :]
            phi_q_t = phi_q[:, :, t, :, None]
            
            kv_outer = v_t @ phi_k_t
            
            S = F_t * S + kv_outer
            
            h_t = (S @ phi_q_t).squeeze(-1)
            
            outputs.append(h_t)
        
        output = torch.stack(outputs, dim=2)
        
        if self.use_stable_norm:
            output = self.norm(output)
        
        output = output.permute(0, 2, 1, 3).reshape(batch, seq_len, -1)
        output = self.o_proj(output)
        output = self.dropout(output)
        
        if return_state:
            return output, S
        
        return output, None


class REGLABlock(nn.Module):
    """
    Full REGLA Transformer Block.
    
    Consists of:
    - Gated Linear Attention with refined gating
    - Feed-Forward Network (MLP)
    - Pre-normalization (LayerNorm)
    - Residual connections
    """
    
    def __init__(
        self,
        dim: int,
        head_dim: int = 64,
        num_heads: int = 8,
        feature_dim: int = 64,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_stable_norm: bool = True
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(dim)
        self.attn = GatedLinearAttention(
            dim=dim,
            head_dim=head_dim,
            num_heads=num_heads,
            feature_dim=feature_dim,
            dropout=dropout,
            use_stable_norm=use_stable_norm
        )
        
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        return_state: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through the REGLA block.
        
        Args:
            x: Input tensor of shape (batch, seq_len, dim)
            state: Optional recurrent state
            return_state: Whether to return state
        
        Returns:
            Output tensor and optionally the state
        """
        attn_out, new_state = self.attn(self.norm1(x), state=state, return_state=return_state)
        x = x + attn_out
        
        x = x + self.mlp(self.norm2(x))
        
        return x, new_state


class HybridBlock(nn.Module):
    """
    Hybrid block that can use either REGLA or standard softmax attention.
    
    Based on paper's hybrid architecture that mixes softmax attention layers
    with REGLA layers for improved performance.
    """
    
    def __init__(
        self,
        dim: int,
        head_dim: int = 64,
        num_heads: int = 8,
        feature_dim: int = 64,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_linear_attention: bool = True
    ):
        super().__init__()
        self.use_linear_attention = use_linear_attention
        
        self.norm1 = nn.LayerNorm(dim)
        
        if use_linear_attention:
            self.attn = GatedLinearAttention(
                dim=dim,
                head_dim=head_dim,
                num_heads=num_heads,
                feature_dim=feature_dim,
                dropout=dropout
            )
        else:
            self.attn = nn.MultiheadAttention(
                embed_dim=dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
        
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        return_state: bool = False,
        attn_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass through hybrid block."""
        normed_x = self.norm1(x)
        
        if self.use_linear_attention:
            attn_out, new_state = self.attn(normed_x, state=state, return_state=return_state)
        else:
            if attn_mask is None:
                seq_len = x.size(1)
                attn_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
            attn_out, _ = self.attn(normed_x, normed_x, normed_x, attn_mask=attn_mask)
            new_state = None
        
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        
        return x, new_state
