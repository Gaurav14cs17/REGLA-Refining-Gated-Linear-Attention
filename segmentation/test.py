"""
Test Script for Segmentation Models

Runs quick tests to verify models, data, and training work correctly.

Usage:
    python -m segmentation.test
    python -m segmentation.test --full
"""

import argparse
import torch
import sys


def test_models():
    """Test model creation and forward pass."""
    print("\n[1/4] Testing Models...")
    
    from .models import create_model, REGLASegmentation, ViTSegmentation, iFormerSegmentation
    
    x = torch.randn(2, 3, 224, 224)
    
    for name in ['regla', 'vit', 'iformer']:
        model = create_model(name, img_size=224, num_classes=4, embed_dim=192, depth=2, num_heads=4)
        out = model(x)
        
        assert out.shape == (2, 4, 224, 224), f"{name}: wrong output shape"
        print(f"  {name.upper()}: {model.get_num_params()/1e6:.2f}M params, output {out.shape}")
    
    print("  PASSED")
    return True


def test_data():
    """Test data loading."""
    print("\n[2/4] Testing Data...")
    
    from .data import get_dataloaders, TinySegmentationDataset
    
    train_loader, val_loader = get_dataloaders(
        dataset_type='tiny',
        batch_size=4,
        img_size=128,
        num_workers=0,
        train_samples=16,
        val_samples=8
    )
    
    images, masks = next(iter(train_loader))
    
    assert images.shape == (4, 3, 128, 128), "Wrong image shape"
    assert masks.shape == (4, 128, 128), "Wrong mask shape"
    assert masks.min() >= 0 and masks.max() < 4, "Invalid mask values"
    
    print(f"  Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    print(f"  Image shape: {images.shape}, Mask shape: {masks.shape}")
    print("  PASSED")
    return True


def test_utils():
    """Test losses and metrics."""
    print("\n[3/4] Testing Utils...")
    
    from .utils import get_loss_function, SegmentationMetrics, compute_iou
    
    pred = torch.randn(2, 4, 32, 32)
    target = torch.randint(0, 4, (2, 32, 32))
    
    # Test losses
    for loss_type in ['ce', 'dice', 'focal', 'dice_ce']:
        loss_fn = get_loss_function(loss_type, num_classes=4)
        loss = loss_fn(pred, target)
        assert loss.item() > 0, f"{loss_type}: invalid loss"
    
    # Test metrics
    metrics = SegmentationMetrics(num_classes=4)
    metrics.update(pred.argmax(1), target)
    results = metrics.compute()
    
    assert 'mIoU' in results, "Missing mIoU"
    assert 'mean_dice' in results, "Missing mean_dice"
    assert 0 <= results['mIoU'] <= 1, "Invalid mIoU range"
    
    print(f"  Losses: ce, dice, focal, dice_ce")
    print(f"  Metrics: mIoU={results['mIoU']:.4f}, Dice={results['mean_dice']:.4f}")
    print("  PASSED")
    return True


def test_training(full=False):
    """Test training loop."""
    print("\n[4/4] Testing Training...")
    
    from .models import create_model
    from .data import get_dataloaders
    from .utils import get_loss_function, SegmentationMetrics
    
    device = torch.device('cpu')
    
    train_loader, val_loader = get_dataloaders(
        dataset_type='tiny',
        batch_size=4,
        img_size=128,
        num_workers=0,
        train_samples=16,
        val_samples=8
    )
    
    model = create_model('regla', img_size=128, num_classes=4, embed_dim=96, depth=2, num_heads=2).to(device)
    criterion = get_loss_function('dice_ce', num_classes=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics = SegmentationMetrics(num_classes=4)
    
    # Train one batch
    model.train()
    images, masks = next(iter(train_loader))
    images, masks = images.to(device), masks.to(device)
    
    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, masks)
    loss.backward()
    optimizer.step()
    
    metrics.update(outputs.argmax(1), masks)
    results = metrics.compute()
    
    print(f"  Loss: {loss.item():.4f}, mIoU: {results['mIoU']:.4f}")
    
    if full:
        # Train for a few epochs
        print("  Running full training test (3 epochs)...")
        for epoch in range(3):
            total_loss = 0
            for images, masks in train_loader:
                images, masks = images.to(device), masks.to(device)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            print(f"    Epoch {epoch+1}: loss={total_loss/len(train_loader):.4f}")
    
    print("  PASSED")
    return True


def run_all_tests(full=False):
    """Run all tests."""
    print("="*50)
    print("SEGMENTATION MODULE TESTS")
    print("="*50)
    
    results = []
    
    try:
        results.append(("Models", test_models()))
    except Exception as e:
        print(f"  FAILED: {e}")
        results.append(("Models", False))
    
    try:
        results.append(("Data", test_data()))
    except Exception as e:
        print(f"  FAILED: {e}")
        results.append(("Data", False))
    
    try:
        results.append(("Utils", test_utils()))
    except Exception as e:
        print(f"  FAILED: {e}")
        results.append(("Utils", False))
    
    try:
        results.append(("Training", test_training(full)))
    except Exception as e:
        print(f"  FAILED: {e}")
        results.append(("Training", False))
    
    # Summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    for name, result in results:
        status = "PASSED" if result else "FAILED"
        print(f"  {name}: {status}")
    
    print(f"\n{passed}/{total} tests passed")
    print("="*50)
    
    return passed == total


def main():
    parser = argparse.ArgumentParser(description='Test segmentation module')
    parser.add_argument('--full', action='store_true', help='Run full training test')
    args = parser.parse_args()
    
    success = run_all_tests(args.full)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
