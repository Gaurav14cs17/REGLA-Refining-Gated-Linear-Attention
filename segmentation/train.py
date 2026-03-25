"""
Training Script for Segmentation Models

Usage:
    python -m segmentation.train --model regla --epochs 30
    python -m segmentation.train --model vit --epochs 30
    python -m segmentation.train --model iformer --epochs 30
"""

import argparse
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import os
import json

from .models import create_model
from .data import get_dataloaders
from .utils import get_loss_function, SegmentationMetrics


def train_epoch(model, loader, criterion, optimizer, device, metrics):
    """Train for one epoch."""
    model.train()
    metrics.reset()
    total_loss = 0
    
    pbar = tqdm(loader, desc='Train')
    for images, masks in pbar:
        images, masks = images.to(device), masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        metrics.update(outputs.argmax(1), masks)
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(loader), metrics.compute()


@torch.no_grad()
def validate(model, loader, criterion, device, metrics):
    """Validate model."""
    model.eval()
    metrics.reset()
    total_loss = 0
    
    for images, masks in tqdm(loader, desc='Val'):
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        total_loss += loss.item()
        metrics.update(outputs.argmax(1), masks)
    
    return total_loss / len(loader), metrics.compute()


def train(args):
    """Main training function."""
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Device: {device}")
    
    # Data
    train_loader, val_loader = get_dataloaders(
        dataset_type=args.dataset,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        train_samples=args.train_samples,
        val_samples=args.val_samples
    )
    print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}")
    
    # Model
    model = create_model(
        args.model,
        img_size=args.img_size,
        num_classes=args.num_classes,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads
    ).to(device)
    print(f"Model: {model.model_name}, Params: {model.get_num_params()/1e6:.2f}M")
    
    # Training setup
    criterion = get_loss_function(args.loss, args.num_classes)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    train_metrics = SegmentationMetrics(args.num_classes)
    val_metrics = SegmentationMetrics(args.num_classes)
    
    # Output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Training loop
    best_miou = 0
    history = {'train_loss': [], 'val_loss': [], 'train_miou': [], 'val_miou': []}
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        train_loss, train_met = train_epoch(model, train_loader, criterion, optimizer, device, train_metrics)
        val_loss, val_met = validate(model, val_loader, criterion, device, val_metrics)
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_miou'].append(train_met['mIoU'])
        history['val_miou'].append(val_met['mIoU'])
        
        print(f"Train - Loss: {train_loss:.4f}, mIoU: {train_met['mIoU']:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, mIoU: {val_met['mIoU']:.4f}")
        
        # Save best model
        if val_met['mIoU'] > best_miou:
            best_miou = val_met['mIoU']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_miou': best_miou,
                'args': vars(args)
            }, os.path.join(args.output_dir, f'{model.model_name}_best.pth'))
            print(f"  Saved best model (mIoU: {best_miou:.4f})")
    
    # Save history
    with open(os.path.join(args.output_dir, f'{model.model_name}_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\nTraining complete. Best mIoU: {best_miou:.4f}")
    return history


def main():
    parser = argparse.ArgumentParser(description='Train segmentation model')
    
    # Model
    parser.add_argument('--model', type=str, default='regla', choices=['regla', 'vit', 'iformer'])
    parser.add_argument('--embed_dim', type=int, default=384)
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--num_heads', type=int, default=6)
    
    # Data
    parser.add_argument('--dataset', type=str, default='tiny')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--num_classes', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--train_samples', type=int, default=500)
    parser.add_argument('--val_samples', type=int, default=100)
    
    # Training
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--loss', type=str, default='dice_ce')
    
    # Other
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='./checkpoints')
    
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()
