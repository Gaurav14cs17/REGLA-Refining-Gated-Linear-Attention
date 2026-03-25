"""
REGLA: Refining Gated Linear Attention - Network Architecture

This module implements the full REGLA network architectures:
1. REGLAModel - Pure REGLA-based language model
2. HybridREGLAModel - Hybrid model mixing REGLA and softmax attention
3. REGLAForCausalLM - Language model with causal (autoregressive) support

Reference: "REGLA: Refining Gated Linear Attention" (Lu et al., 2025)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List, Dict, Any

from .layer import REGLABlock, HybridBlock, GatedLinearAttention


class RotaryPositionEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) for REGLA.
    
    Applies rotary embeddings to queries and keys for position-aware attention.
    """
    
    def __init__(self, dim: int, max_seq_len: int = 2048, base: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        
        self._build_cache(max_seq_len)
    
    def _build_cache(self, seq_len: int):
        """Build sin/cos cache for given sequence length."""
        t = torch.arange(seq_len, device=self.inv_freq.device)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        
        self.register_buffer('cos_cached', emb.cos()[None, None, :, :])
        self.register_buffer('sin_cached', emb.sin()[None, None, :, :])
    
    def forward(self, x: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin for the given sequence length."""
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
        
        return (
            self.cos_cached[:, :, :seq_len, ...],
            self.sin_cached[:, :, :seq_len, ...]
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class REGLAConfig:
    """Configuration class for REGLA models."""
    
    def __init__(
        self,
        vocab_size: int = 50257,
        hidden_size: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        head_dim: int = 64,
        feature_dim: int = 64,
        mlp_ratio: float = 4.0,
        max_seq_len: int = 2048,
        dropout: float = 0.1,
        use_stable_norm: bool = True,
        use_rope: bool = True,
        tie_word_embeddings: bool = True,
        hybrid_ratio: float = 0.0,
        **kwargs
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.feature_dim = feature_dim
        self.mlp_ratio = mlp_ratio
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.use_stable_norm = use_stable_norm
        self.use_rope = use_rope
        self.tie_word_embeddings = tie_word_embeddings
        self.hybrid_ratio = hybrid_ratio
        
        for key, value in kwargs.items():
            setattr(self, key, value)
    
    @classmethod
    def from_pythia_160m(cls) -> 'REGLAConfig':
        """Create config matching Pythia-160M architecture."""
        return cls(
            vocab_size=50304,
            hidden_size=768,
            num_layers=12,
            num_heads=12,
            head_dim=64,
            feature_dim=64,
            mlp_ratio=4.0,
            max_seq_len=2048,
            dropout=0.1
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}


class REGLAModel(nn.Module):
    """
    REGLA Base Model (decoder-only transformer with Gated Linear Attention).
    
    Architecture follows Pythia-160M with:
    - Token embeddings
    - RoPE (Rotary Position Embeddings)
    - N x REGLA blocks
    - Final layer norm
    """
    
    def __init__(self, config: REGLAConfig):
        super().__init__()
        self.config = config
        
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        
        if config.use_rope:
            self.rope = RotaryPositionEmbedding(
                config.head_dim, 
                config.max_seq_len
            )
        else:
            self.rope = None
        
        self.layers = nn.ModuleList([
            REGLABlock(
                dim=config.hidden_size,
                head_dim=config.head_dim,
                num_heads=config.num_heads,
                feature_dim=config.feature_dim,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout,
                use_stable_norm=config.use_stable_norm
            )
            for _ in range(config.num_layers)
        ])
        
        self.norm = nn.LayerNorm(config.hidden_size)
        
        self.dropout = nn.Dropout(config.dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        nn.init.normal_(self.embed_tokens.weight, std=0.02)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        states: Optional[List[torch.Tensor]] = None,
        return_states: bool = False
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        Forward pass through the REGLA model.
        
        Args:
            input_ids: Input token IDs of shape (batch, seq_len)
            states: Optional list of recurrent states for each layer
            return_states: Whether to return states
        
        Returns:
            Hidden states and optionally the layer states
        """
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = self.dropout(hidden_states)
        
        new_states = []
        
        for i, layer in enumerate(self.layers):
            state = states[i] if states is not None else None
            hidden_states, new_state = layer(hidden_states, state=state, return_state=return_states)
            if return_states:
                new_states.append(new_state)
        
        hidden_states = self.norm(hidden_states)
        
        if return_states:
            return hidden_states, new_states
        return hidden_states, None


class HybridREGLAModel(nn.Module):
    """
    Hybrid REGLA Model mixing softmax attention and REGLA layers.
    
    Based on the paper's finding that hybrid architectures can outperform
    pure REGLA or pure softmax attention models.
    """
    
    def __init__(self, config: REGLAConfig):
        super().__init__()
        self.config = config
        
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        
        num_linear_layers = int(config.num_layers * (1 - config.hybrid_ratio))
        
        self.layers = nn.ModuleList()
        for i in range(config.num_layers):
            use_linear = i < num_linear_layers or (i % 2 == 0 and config.hybrid_ratio < 1.0)
            self.layers.append(
                HybridBlock(
                    dim=config.hidden_size,
                    head_dim=config.head_dim,
                    num_heads=config.num_heads,
                    feature_dim=config.feature_dim,
                    mlp_ratio=config.mlp_ratio,
                    dropout=config.dropout,
                    use_linear_attention=use_linear
                )
            )
        
        self.norm = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.embed_tokens.weight, std=0.02)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        states: Optional[List[torch.Tensor]] = None,
        return_states: bool = False,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """Forward pass through hybrid model."""
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = self.dropout(hidden_states)
        
        new_states = []
        
        for i, layer in enumerate(self.layers):
            state = states[i] if states is not None else None
            hidden_states, new_state = layer(
                hidden_states, 
                state=state, 
                return_state=return_states,
                attn_mask=attention_mask
            )
            if return_states:
                new_states.append(new_state)
        
        hidden_states = self.norm(hidden_states)
        
        if return_states:
            return hidden_states, new_states
        return hidden_states, None


class REGLAForCausalLM(nn.Module):
    """
    REGLA Model for Causal Language Modeling.
    
    Includes:
    - REGLA base model
    - Language modeling head
    - Support for training and generation
    """
    
    def __init__(self, config: REGLAConfig):
        super().__init__()
        self.config = config
        
        self.model = REGLAModel(config)
        
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        
        self._init_weights()
    
    def _init_weights(self):
        if not self.config.tie_word_embeddings:
            nn.init.normal_(self.lm_head.weight, std=0.02)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        states: Optional[List[torch.Tensor]] = None,
        return_states: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for language modeling.
        
        Args:
            input_ids: Input token IDs (batch, seq_len)
            labels: Target token IDs for computing loss (batch, seq_len)
            states: Optional recurrent states
            return_states: Whether to return states
        
        Returns:
            Dictionary with 'logits', optionally 'loss' and 'states'
        """
        hidden_states, new_states = self.model(
            input_ids, 
            states=states, 
            return_states=return_states
        )
        
        logits = self.lm_head(hidden_states)
        
        outputs = {'logits': logits}
        
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100
            )
            outputs['loss'] = loss
        
        if return_states:
            outputs['states'] = new_states
        
        return outputs
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        do_sample: bool = True,
        eos_token_id: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate tokens autoregressively.
        
        Args:
            input_ids: Initial token IDs (batch, seq_len)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            do_sample: Whether to sample or use greedy decoding
            eos_token_id: End of sequence token ID
        
        Returns:
            Generated token IDs (batch, seq_len + max_new_tokens)
        """
        batch_size = input_ids.size(0)
        
        outputs = self.forward(input_ids, return_states=True)
        logits = outputs['logits']
        states = outputs['states']
        
        generated = input_ids.clone()
        
        for _ in range(max_new_tokens):
            next_token_logits = logits[:, -1, :] / temperature
            
            if top_k is not None:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
            
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(
                    dim=-1, index=sorted_indices, src=sorted_indices_to_remove
                )
                next_token_logits[indices_to_remove] = float('-inf')
            
            probs = F.softmax(next_token_logits, dim=-1)
            
            if do_sample:
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(probs, dim=-1, keepdim=True)
            
            generated = torch.cat([generated, next_token], dim=-1)
            
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break
            
            outputs = self.forward(next_token, states=states, return_states=True)
            logits = outputs['logits']
            states = outputs['states']
        
        return generated
    
    def get_num_params(self, non_embedding: bool = True) -> int:
        """Return the number of parameters in the model."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.model.embed_tokens.weight.numel()
        return n_params


class HybridREGLAForCausalLM(nn.Module):
    """
    Hybrid REGLA Model for Causal Language Modeling.
    
    Combines REGLA layers with standard softmax attention layers.
    """
    
    def __init__(self, config: REGLAConfig):
        super().__init__()
        self.config = config
        
        self.model = HybridREGLAModel(config)
        
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
    
    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        states: Optional[List[torch.Tensor]] = None,
        return_states: bool = False,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for language modeling."""
        hidden_states, new_states = self.model(
            input_ids,
            states=states,
            return_states=return_states,
            attention_mask=attention_mask
        )
        
        logits = self.lm_head(hidden_states)
        
        outputs = {'logits': logits}
        
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100
            )
            outputs['loss'] = loss
        
        if return_states:
            outputs['states'] = new_states
        
        return outputs


def create_regla_model(
    model_size: str = '160m',
    hybrid_ratio: float = 0.0
) -> REGLAForCausalLM:
    """
    Factory function to create REGLA models.
    
    Args:
        model_size: Model size preset ('160m', '350m', '1b')
        hybrid_ratio: Ratio of softmax attention layers (0.0 = pure REGLA)
    
    Returns:
        REGLAForCausalLM model
    """
    size_configs = {
        '160m': {
            'hidden_size': 768,
            'num_layers': 12,
            'num_heads': 12,
            'head_dim': 64,
            'feature_dim': 64
        },
        '350m': {
            'hidden_size': 1024,
            'num_layers': 24,
            'num_heads': 16,
            'head_dim': 64,
            'feature_dim': 64
        },
        '1b': {
            'hidden_size': 2048,
            'num_layers': 24,
            'num_heads': 16,
            'head_dim': 128,
            'feature_dim': 128
        }
    }
    
    if model_size not in size_configs:
        raise ValueError(f"Unknown model size: {model_size}. Choose from {list(size_configs.keys())}")
    
    config = REGLAConfig(**size_configs[model_size], hybrid_ratio=hybrid_ratio)
    
    if hybrid_ratio > 0:
        return HybridREGLAForCausalLM(config)
    else:
        return REGLAForCausalLM(config)
