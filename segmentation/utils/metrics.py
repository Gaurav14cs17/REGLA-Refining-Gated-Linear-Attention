"""
Evaluation Metrics for Segmentation

- SegmentationMetrics: Full metrics tracker
- compute_iou, compute_dice, compute_pixel_accuracy
"""

import torch
import numpy as np
from typing import Dict, List, Tuple


class SegmentationMetrics:
    """Compute mIoU, Dice, and Pixel Accuracy using confusion matrix."""
    
    def __init__(self, num_classes: int, ignore_index: int = -100):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()
    
    def reset(self):
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes))
    
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred = pred.cpu().numpy().flatten()
        target = target.cpu().numpy().flatten()
        
        mask = target != self.ignore_index
        pred, target = pred[mask], target[mask]
        
        for t, p in zip(target, pred):
            if 0 <= t < self.num_classes and 0 <= p < self.num_classes:
                self.confusion_matrix[int(t), int(p)] += 1
    
    def compute(self) -> Dict[str, float]:
        cm = self.confusion_matrix
        
        # Pixel Accuracy
        pixel_acc = np.diag(cm).sum() / (cm.sum() + 1e-10)
        
        # IoU per class
        intersection = np.diag(cm)
        union = cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm)
        iou_per_class = intersection / (union + 1e-10)
        miou = np.nanmean(iou_per_class)
        
        # Dice per class
        dice_per_class = 2 * intersection / (cm.sum(axis=1) + cm.sum(axis=0) + 1e-10)
        mean_dice = np.nanmean(dice_per_class)
        
        return {
            'pixel_accuracy': float(pixel_acc),
            'mIoU': float(miou),
            'mean_dice': float(mean_dice),
            'iou_per_class': iou_per_class.tolist(),
            'dice_per_class': dice_per_class.tolist()
        }


def compute_iou(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> Tuple[float, List[float]]:
    """Compute mean IoU and per-class IoU."""
    if pred.dim() == 4:
        pred = pred.argmax(dim=1)
    
    pred = pred.cpu().numpy().flatten()
    target = target.cpu().numpy().flatten()
    
    iou_list = []
    for c in range(num_classes):
        intersection = ((pred == c) & (target == c)).sum()
        union = ((pred == c) | (target == c)).sum()
        iou_list.append(intersection / (union + 1e-10) if union > 0 else float('nan'))
    
    return float(np.nanmean(iou_list)), iou_list


def compute_dice(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> Tuple[float, List[float]]:
    """Compute mean Dice and per-class Dice."""
    if pred.dim() == 4:
        pred = pred.argmax(dim=1)
    
    pred = pred.cpu().numpy().flatten()
    target = target.cpu().numpy().flatten()
    
    dice_list = []
    for c in range(num_classes):
        intersection = ((pred == c) & (target == c)).sum()
        total = (pred == c).sum() + (target == c).sum()
        dice_list.append(2 * intersection / (total + 1e-10) if total > 0 else float('nan'))
    
    return float(np.nanmean(dice_list)), dice_list


def compute_pixel_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute pixel accuracy."""
    if pred.dim() == 4:
        pred = pred.argmax(dim=1)
    
    correct = (pred == target).sum().float()
    total = target.numel()
    
    return (correct / total).item()
