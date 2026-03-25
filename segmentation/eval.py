"""
Evaluation Script for Segmentation Models

Usage:
    python -m segmentation.eval --checkpoint checkpoints/REGLA_best.pth
    python -m segmentation.eval --model regla --model vit --model iformer --compare
"""

import argparse
import torch
import numpy as np
from tqdm import tqdm
import json
import os
import time

from .models import create_model
from .data import get_dataloaders
from .utils import get_loss_function, SegmentationMetrics


@torch.no_grad()
def evaluate(model, loader, criterion, device, metrics):
    """Evaluate model on dataset."""
    model.eval()
    metrics.reset()
    total_loss = 0
    
    for images, masks in tqdm(loader, desc='Evaluating'):
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        total_loss += loss.item()
        metrics.update(outputs.argmax(1), masks)
    
    return total_loss / len(loader), metrics.compute()


@torch.no_grad()
def measure_speed(model, device, img_size=224, num_runs=100):
    """Measure inference speed."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size).to(device)
    
    # Warmup
    for _ in range(10):
        _ = model(x)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = model(x)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    
    times = np.array(times) * 1000
    return {
        'mean_ms': float(np.mean(times)),
        'std_ms': float(np.std(times)),
        'fps': float(1000 / np.mean(times))
    }


def eval_checkpoint(args):
    """Evaluate a saved checkpoint."""
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    saved_args = checkpoint.get('args', {})
    
    # Get model config from checkpoint or args
    model_name = saved_args.get('model', args.model)
    img_size = saved_args.get('img_size', args.img_size)
    num_classes = saved_args.get('num_classes', args.num_classes)
    embed_dim = saved_args.get('embed_dim', args.embed_dim)
    depth = saved_args.get('depth', args.depth)
    num_heads = saved_args.get('num_heads', args.num_heads)
    
    # Create model and load weights
    model = create_model(
        model_name, img_size=img_size, num_classes=num_classes,
        embed_dim=embed_dim, depth=depth, num_heads=num_heads
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Loaded: {args.checkpoint}")
    print(f"Model: {model.model_name}, Params: {model.get_num_params()/1e6:.2f}M")
    
    # Data
    _, val_loader = get_dataloaders(
        dataset_type=args.dataset,
        batch_size=args.batch_size,
        img_size=img_size,
        num_workers=args.num_workers,
        val_samples=args.val_samples
    )
    
    # Evaluate
    criterion = get_loss_function('dice_ce', num_classes)
    metrics = SegmentationMetrics(num_classes)
    
    val_loss, results = evaluate(model, val_loader, criterion, device, metrics)
    speed = measure_speed(model, device, img_size)
    
    print(f"\nResults:")
    print(f"  Loss: {val_loss:.4f}")
    print(f"  mIoU: {results['mIoU']:.4f}")
    print(f"  Dice: {results['mean_dice']:.4f}")
    print(f"  Accuracy: {results['pixel_accuracy']:.4f}")
    print(f"  FPS: {speed['fps']:.1f}")
    
    return results, speed


def compare_models(args):
    """Compare multiple models."""
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    
    # Data
    _, val_loader = get_dataloaders(
        dataset_type=args.dataset,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        val_samples=args.val_samples
    )
    
    criterion = get_loss_function('dice_ce', args.num_classes)
    
    results = {}
    
    for model_name in args.models:
        print(f"\n{'='*50}")
        print(f"Evaluating: {model_name.upper()}")
        print('='*50)
        
        model = create_model(
            model_name, img_size=args.img_size, num_classes=args.num_classes,
            embed_dim=args.embed_dim, depth=args.depth, num_heads=args.num_heads
        ).to(device)
        
        # Check for checkpoint
        ckpt_path = os.path.join(args.checkpoint_dir, f'{model.model_name}_best.pth')
        if os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded checkpoint: {ckpt_path}")
        else:
            print(f"No checkpoint found, using random weights")
        
        metrics = SegmentationMetrics(args.num_classes)
        val_loss, eval_results = evaluate(model, val_loader, criterion, device, metrics)
        speed = measure_speed(model, device, args.img_size)
        
        results[model_name] = {
            'loss': val_loss,
            'mIoU': eval_results['mIoU'],
            'dice': eval_results['mean_dice'],
            'accuracy': eval_results['pixel_accuracy'],
            'fps': speed['fps'],
            'params': model.get_num_params()
        }
        
        print(f"mIoU: {eval_results['mIoU']:.4f}, Dice: {eval_results['mean_dice']:.4f}, FPS: {speed['fps']:.1f}")
    
    # Print comparison table
    print(f"\n{'='*70}")
    print("COMPARISON RESULTS")
    print('='*70)
    print(f"{'Model':<12} {'Params':<10} {'mIoU':<10} {'Dice':<10} {'FPS':<10}")
    print('-'*70)
    
    for name, res in results.items():
        print(f"{name:<12} {res['params']/1e6:.2f}M{'':<4} {res['mIoU']:.4f}{'':<4} {res['dice']:.4f}{'':<4} {res['fps']:.1f}")
    
    print('='*70)
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, 'comparison.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate segmentation models')
    
    # Mode
    parser.add_argument('--checkpoint', type=str, default=None, help='Checkpoint to evaluate')
    parser.add_argument('--compare', action='store_true', help='Compare multiple models')
    parser.add_argument('--models', type=str, nargs='+', default=['regla', 'vit', 'iformer'])
    
    # Model config (for compare mode or if not in checkpoint)
    parser.add_argument('--model', type=str, default='regla')
    parser.add_argument('--embed_dim', type=int, default=384)
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--num_heads', type=int, default=6)
    
    # Data
    parser.add_argument('--dataset', type=str, default='tiny')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--num_classes', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--val_samples', type=int, default=100)
    
    # Other
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints')
    parser.add_argument('--output_dir', type=str, default='./results')
    
    args = parser.parse_args()
    
    if args.checkpoint:
        eval_checkpoint(args)
    elif args.compare:
        compare_models(args)
    else:
        print("Specify --checkpoint or --compare")


if __name__ == '__main__':
    main()
