"""
REGLA: Refining Gated Linear Attention - Test Suite

This module tests the REGLA implementation including:
1. Layer component tests
2. Network architecture tests
3. Forward/backward pass tests
4. Generation tests
5. Memory and efficiency benchmarks
"""

import torch
import torch.nn as nn
import time
import math
from typing import Dict, Any

from Model import (
    SafeExpFeatureMap,
    RefinedGate,
    GatedLinearAttention,
    ChunkedGatedLinearAttention,
    REGLABlock,
    HybridBlock,
    variance_reduction_scale,
    REGLAConfig,
    REGLAModel,
    REGLAForCausalLM,
    HybridREGLAForCausalLM,
    create_regla_model
)


def test_safe_exp_feature_map():
    """Test SafeExpFeatureMap for bounded outputs."""
    print("=" * 60)
    print("Testing SafeExpFeatureMap")
    print("=" * 60)
    
    batch_size = 2
    seq_len = 16
    dim = 64
    feature_dim = 64
    
    feature_map = SafeExpFeatureMap(dim, feature_dim)
    
    x = torch.randn(batch_size, seq_len, dim)
    
    phi_q = feature_map.forward_query(x)
    phi_k = feature_map.forward_key(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Query feature shape: {phi_q.shape}")
    print(f"Key feature shape: {phi_k.shape}")
    
    assert phi_q.shape == (batch_size, seq_len, feature_dim)
    assert phi_k.shape == (batch_size, seq_len, feature_dim)
    
    assert (phi_q >= 0).all(), "Query features should be non-negative"
    assert (phi_k >= 0).all(), "Key features should be non-negative"
    
    assert (phi_q <= 1).all(), "Query features should be bounded by 1 (after normalization)"
    assert (phi_k <= 1).all(), "Key features should be bounded by 1 (after normalization)"
    
    inner_product = torch.bmm(
        phi_q.view(-1, seq_len, feature_dim),
        phi_k.view(-1, seq_len, feature_dim).transpose(-1, -2)
    )
    
    print(f"Inner product range: [{inner_product.min():.4f}, {inner_product.max():.4f}]")
    assert (inner_product >= 0).all(), "Inner product should be non-negative"
    assert (inner_product <= dim).all(), "Inner product should be bounded by feature_dim"
    
    print("SafeExpFeatureMap: PASSED\n")


def test_variance_reduction_scale():
    """Test variance reduction scaling factor."""
    print("=" * 60)
    print("Testing Variance Reduction Scale")
    print("=" * 60)
    
    feature_dim = 64
    scale = variance_reduction_scale(feature_dim)
    
    e = math.e
    expected_scale = 1.0 / (e * math.sqrt(feature_dim * (e**2 - 1)))
    
    print(f"Feature dim: {feature_dim}")
    print(f"Computed scale: {scale:.6f}")
    print(f"Expected scale: {expected_scale:.6f}")
    
    assert abs(scale - expected_scale) < 1e-10, "Scale computation mismatch"
    
    print("Variance Reduction Scale: PASSED\n")


def test_refined_gate():
    """Test RefinedGate mechanism."""
    print("=" * 60)
    print("Testing RefinedGate")
    print("=" * 60)
    
    batch_size = 2
    seq_len = 16
    dim = 64
    state_dim = 64
    
    gate = RefinedGate(dim, state_dim)
    
    x = torch.randn(batch_size, seq_len, dim)
    
    F = gate(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Gate output shape: {F.shape}")
    
    assert F.shape == (batch_size, seq_len, dim, state_dim)
    
    assert (F >= 0).all(), "Gate values should be >= 0"
    assert (F <= 1).all(), "Gate values should be <= 1"
    
    print(f"Gate value range: [{F.min():.4f}, {F.max():.4f}]")
    print("RefinedGate: PASSED\n")


def test_gated_linear_attention():
    """Test GatedLinearAttention layer."""
    print("=" * 60)
    print("Testing GatedLinearAttention")
    print("=" * 60)
    
    batch_size = 2
    seq_len = 32
    dim = 128
    head_dim = 64
    num_heads = 2
    feature_dim = 64
    
    attn = GatedLinearAttention(
        dim=dim,
        head_dim=head_dim,
        num_heads=num_heads,
        feature_dim=feature_dim
    )
    
    x = torch.randn(batch_size, seq_len, dim)
    
    output, _ = attn(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    assert output.shape == (batch_size, seq_len, dim)
    
    output_with_state, state = attn(x, return_state=True)
    
    print(f"State shape: {state.shape}")
    assert state is not None
    assert state.shape == (batch_size, num_heads, head_dim, feature_dim)
    
    loss = output.sum()
    loss.backward()
    
    print("Backward pass: SUCCESS")
    print("GatedLinearAttention: PASSED\n")


def test_regla_block():
    """Test REGLABlock."""
    print("=" * 60)
    print("Testing REGLABlock")
    print("=" * 60)
    
    batch_size = 2
    seq_len = 32
    dim = 256
    
    block = REGLABlock(
        dim=dim,
        head_dim=64,
        num_heads=4,
        feature_dim=64,
        mlp_ratio=4.0
    )
    
    x = torch.randn(batch_size, seq_len, dim)
    
    output, _ = block(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    assert output.shape == (batch_size, seq_len, dim)
    
    loss = output.sum()
    loss.backward()
    
    print("Backward pass: SUCCESS")
    print("REGLABlock: PASSED\n")


def test_regla_model():
    """Test full REGLAModel."""
    print("=" * 60)
    print("Testing REGLAModel")
    print("=" * 60)
    
    config = REGLAConfig(
        vocab_size=1000,
        hidden_size=256,
        num_layers=4,
        num_heads=4,
        head_dim=64,
        feature_dim=64,
        max_seq_len=512,
        dropout=0.0
    )
    
    model = REGLAModel(config)
    
    batch_size = 2
    seq_len = 64
    
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    hidden_states, _ = model(input_ids)
    
    print(f"Input shape: {input_ids.shape}")
    print(f"Output shape: {hidden_states.shape}")
    
    assert hidden_states.shape == (batch_size, seq_len, config.hidden_size)
    
    hidden_states, states = model(input_ids, return_states=True)
    
    print(f"Number of layer states: {len(states)}")
    assert len(states) == config.num_layers
    
    print("REGLAModel: PASSED\n")


def test_regla_for_causal_lm():
    """Test REGLAForCausalLM."""
    print("=" * 60)
    print("Testing REGLAForCausalLM")
    print("=" * 60)
    
    config = REGLAConfig(
        vocab_size=1000,
        hidden_size=256,
        num_layers=4,
        num_heads=4,
        head_dim=64,
        feature_dim=64,
        max_seq_len=512,
        dropout=0.0
    )
    
    model = REGLAForCausalLM(config)
    
    num_params = model.get_num_params(non_embedding=True)
    print(f"Number of parameters (non-embedding): {num_params:,}")
    
    batch_size = 2
    seq_len = 64
    
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    labels = input_ids.clone()
    
    outputs = model(input_ids, labels=labels)
    
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"Loss: {outputs['loss'].item():.4f}")
    
    assert outputs['logits'].shape == (batch_size, seq_len, config.vocab_size)
    assert 'loss' in outputs
    
    outputs['loss'].backward()
    print("Backward pass: SUCCESS")
    
    print("REGLAForCausalLM: PASSED\n")


def test_generation():
    """Test text generation capability."""
    print("=" * 60)
    print("Testing Generation")
    print("=" * 60)
    
    config = REGLAConfig(
        vocab_size=1000,
        hidden_size=256,
        num_layers=2,
        num_heads=4,
        head_dim=64,
        feature_dim=64,
        max_seq_len=256,
        dropout=0.0
    )
    
    model = REGLAForCausalLM(config)
    model.eval()
    
    batch_size = 2
    prompt_len = 10
    max_new_tokens = 20
    
    input_ids = torch.randint(0, config.vocab_size, (batch_size, prompt_len))
    
    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=1.0,
        do_sample=True
    )
    
    print(f"Input shape: {input_ids.shape}")
    print(f"Generated shape: {generated.shape}")
    
    assert generated.shape[0] == batch_size
    assert generated.shape[1] == prompt_len + max_new_tokens
    
    generated_greedy = model.generate(
        input_ids,
        max_new_tokens=10,
        do_sample=False
    )
    print(f"Greedy generation shape: {generated_greedy.shape}")
    
    print("Generation: PASSED\n")


def test_hybrid_model():
    """Test HybridREGLAForCausalLM."""
    print("=" * 60)
    print("Testing Hybrid Model")
    print("=" * 60)
    
    config = REGLAConfig(
        vocab_size=1000,
        hidden_size=256,
        num_layers=6,
        num_heads=4,
        head_dim=64,
        feature_dim=64,
        max_seq_len=512,
        dropout=0.0,
        hybrid_ratio=0.5
    )
    
    model = HybridREGLAForCausalLM(config)
    
    linear_layers = sum(1 for layer in model.model.layers if layer.use_linear_attention)
    softmax_layers = len(model.model.layers) - linear_layers
    
    print(f"Total layers: {len(model.model.layers)}")
    print(f"Linear attention layers: {linear_layers}")
    print(f"Softmax attention layers: {softmax_layers}")
    
    batch_size = 2
    seq_len = 32
    
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    labels = input_ids.clone()
    
    outputs = model(input_ids, labels=labels)
    
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"Loss: {outputs['loss'].item():.4f}")
    
    outputs['loss'].backward()
    print("Backward pass: SUCCESS")
    
    print("Hybrid Model: PASSED\n")


def test_create_model_factory():
    """Test model factory function."""
    print("=" * 60)
    print("Testing Model Factory")
    print("=" * 60)
    
    model_160m = create_regla_model('160m')
    print(f"160M model params: {model_160m.get_num_params():,}")
    
    model_hybrid = create_regla_model('160m', hybrid_ratio=0.5)
    print(f"160M hybrid model created successfully")
    
    print("Model Factory: PASSED\n")


def test_memory_efficiency():
    """Test memory efficiency of REGLA vs standard attention."""
    print("=" * 60)
    print("Testing Memory Efficiency")
    print("=" * 60)
    
    if not torch.cuda.is_available():
        print("CUDA not available, skipping memory test")
        return
    
    device = torch.device('cuda')
    
    config = REGLAConfig(
        vocab_size=1000,
        hidden_size=256,
        num_layers=4,
        num_heads=4,
        head_dim=64,
        feature_dim=64,
        max_seq_len=2048,
        dropout=0.0
    )
    
    model = REGLAForCausalLM(config).to(device)
    
    for seq_len in [128, 256, 512, 1024]:
        torch.cuda.reset_peak_memory_stats()
        
        input_ids = torch.randint(0, config.vocab_size, (1, seq_len), device=device)
        
        with torch.no_grad():
            outputs = model(input_ids)
        
        peak_memory = torch.cuda.max_memory_allocated() / 1024**2
        print(f"Seq len {seq_len}: Peak memory = {peak_memory:.2f} MB")
    
    print("Memory Efficiency: PASSED\n")


def test_inference_speed():
    """Test inference speed."""
    print("=" * 60)
    print("Testing Inference Speed")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    config = REGLAConfig(
        vocab_size=1000,
        hidden_size=256,
        num_layers=4,
        num_heads=4,
        head_dim=64,
        feature_dim=64,
        max_seq_len=1024,
        dropout=0.0
    )
    
    model = REGLAForCausalLM(config).to(device)
    model.eval()
    
    batch_size = 1
    seq_len = 256
    num_iterations = 10
    
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    
    with torch.no_grad():
        for _ in range(3):
            _ = model(input_ids)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = model(input_ids)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    elapsed_time = time.time() - start_time
    avg_time = elapsed_time / num_iterations * 1000
    
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}, Seq len: {seq_len}")
    print(f"Average inference time: {avg_time:.2f} ms")
    print(f"Throughput: {batch_size * seq_len / (avg_time / 1000):.0f} tokens/sec")
    
    print("Inference Speed: PASSED\n")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("REGLA Implementation Test Suite")
    print("=" * 60 + "\n")
    
    tests = [
        ("SafeExpFeatureMap", test_safe_exp_feature_map),
        ("Variance Reduction Scale", test_variance_reduction_scale),
        ("RefinedGate", test_refined_gate),
        ("GatedLinearAttention", test_gated_linear_attention),
        ("REGLABlock", test_regla_block),
        ("REGLAModel", test_regla_model),
        ("REGLAForCausalLM", test_regla_for_causal_lm),
        ("Generation", test_generation),
        ("Hybrid Model", test_hybrid_model),
        ("Model Factory", test_create_model_factory),
        ("Memory Efficiency", test_memory_efficiency),
        ("Inference Speed", test_inference_speed),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"{name}: FAILED")
            print(f"Error: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Test Summary: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
