"""
REGLA: Refining Gated Linear Attention

Implementation of the REGLA architecture for efficient linear attention
with refined gating mechanisms.
"""

from .layer import (
    SafeExpFeatureMap,
    RefinedGate,
    GatedLinearAttention,
    ChunkedGatedLinearAttention,
    REGLABlock,
    HybridBlock,
    variance_reduction_scale
)

from .Network import (
    REGLAConfig,
    REGLAModel,
    HybridREGLAModel,
    REGLAForCausalLM,
    HybridREGLAForCausalLM,
    create_regla_model,
    RotaryPositionEmbedding
)

__all__ = [
    # Layer components
    'SafeExpFeatureMap',
    'RefinedGate',
    'GatedLinearAttention',
    'ChunkedGatedLinearAttention',
    'REGLABlock',
    'HybridBlock',
    'variance_reduction_scale',
    # Network components
    'REGLAConfig',
    'REGLAModel',
    'HybridREGLAModel',
    'REGLAForCausalLM',
    'HybridREGLAForCausalLM',
    'create_regla_model',
    'RotaryPositionEmbedding'
]

__version__ = '0.1.0'
