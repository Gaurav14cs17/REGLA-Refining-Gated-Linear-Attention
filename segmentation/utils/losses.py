"""
Loss Functions for Segmentation

- DiceLoss: Dice coefficient loss
- FocalLoss: Focal loss for class imbalance
- TverskyLoss: Tversky loss
- DiceCELoss: Combined Dice + CrossEntropy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DiceLoss(nn.Module):
    """Dice Loss: 1 - (2*|X∩Y|) / (|X| + |Y|)"""
    
    def __init__(self, num_classes: int, smooth: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_soft = F.softmax(pred, dim=1)
        target_onehot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        
        intersection = (pred_soft * target_onehot).sum(dim=(2, 3))
        union = pred_soft.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))
        
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


class FocalLoss(nn.Module):
    """Focal Loss: -α(1-p)^γ * log(p)"""
    
    def __init__(self, num_classes: int, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        if alpha is not None:
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = None
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_weight = (1 - pt) ** self.gamma
        
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, target.flatten()).view(target.shape)
            focal_weight = alpha_t * focal_weight
        
        return (focal_weight * ce_loss).mean()


class TverskyLoss(nn.Module):
    """Tversky Loss: 1 - TP/(TP + α*FP + β*FN)"""
    
    def __init__(self, num_classes: int, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_soft = F.softmax(pred, dim=1)
        target_onehot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        
        TP = (pred_soft * target_onehot).sum(dim=(2, 3))
        FP = (pred_soft * (1 - target_onehot)).sum(dim=(2, 3))
        FN = ((1 - pred_soft) * target_onehot).sum(dim=(2, 3))
        
        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        return 1 - tversky.mean()


class DiceCELoss(nn.Module):
    """Combined Dice + CrossEntropy Loss"""
    
    def __init__(self, num_classes: int, dice_weight: float = 0.5, smooth: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(pred, target)
        
        pred_soft = F.softmax(pred, dim=1)
        target_onehot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        
        intersection = (pred_soft * target_onehot).sum(dim=(2, 3))
        union = pred_soft.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))
        
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice.mean()
        
        return self.dice_weight * dice_loss + (1 - self.dice_weight) * ce_loss


def get_loss_function(loss_type: str, num_classes: int, **kwargs) -> nn.Module:
    """Factory function for loss functions."""
    loss_type = loss_type.lower()
    
    if loss_type == 'ce':
        return nn.CrossEntropyLoss(**kwargs)
    elif loss_type == 'dice':
        return DiceLoss(num_classes, **kwargs)
    elif loss_type == 'focal':
        return FocalLoss(num_classes, **kwargs)
    elif loss_type == 'dice_ce':
        return DiceCELoss(num_classes, **kwargs)
    elif loss_type == 'tversky':
        return TverskyLoss(num_classes, **kwargs)
    else:
        raise ValueError(f"Unknown loss: {loss_type}")
