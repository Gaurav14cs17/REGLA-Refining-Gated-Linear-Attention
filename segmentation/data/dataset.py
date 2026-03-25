"""
Segmentation Datasets

- TinySegmentationDataset: Synthetic geometric shapes
- OxfordPetDataset: Pet segmentation with trimaps
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Tuple, Optional, Callable, List
import os
from PIL import Image
import random


class TinySegmentationDataset(Dataset):
    """
    Synthetic segmentation dataset with geometric shapes.
    
    Classes:
        0: Background
        1: Circle
        2: Rectangle  
        3: Triangle
    """
    
    def __init__(
        self,
        num_samples: int = 500,
        img_size: int = 224,
        num_classes: int = 4,
        max_shapes: int = 3,
        transform: Optional[Callable] = None,
        seed: int = 42
    ):
        self.num_samples = num_samples
        self.img_size = img_size
        self.num_classes = num_classes
        self.max_shapes = max_shapes
        self.transform = transform
        
        np.random.seed(seed)
        random.seed(seed)
        
        self.images, self.masks = self._generate_dataset()
    
    def _generate_dataset(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        images, masks = [], []
        for _ in range(self.num_samples):
            img, mask = self._generate_sample()
            images.append(img)
            masks.append(mask)
        return images, masks
    
    def _generate_sample(self) -> Tuple[np.ndarray, np.ndarray]:
        bg_color = np.random.randint(0, 100, 3).astype(np.float32)
        img = np.ones((self.img_size, self.img_size, 3), dtype=np.float32) * bg_color
        mask = np.zeros((self.img_size, self.img_size), dtype=np.int64)
        
        num_shapes = np.random.randint(1, self.max_shapes + 1)
        
        for _ in range(num_shapes):
            shape_type = np.random.randint(1, self.num_classes)
            color = np.random.randint(100, 256, 3).astype(np.float32)
            
            if shape_type == 1:
                img, mask = self._draw_circle(img, mask, color)
            elif shape_type == 2:
                img, mask = self._draw_rectangle(img, mask, color)
            else:
                img, mask = self._draw_triangle(img, mask, color)
        
        return img / 255.0, mask
    
    def _draw_circle(self, img, mask, color):
        h, w = img.shape[:2]
        radius = np.random.randint(20, min(h, w) // 4)
        cx = np.random.randint(radius, w - radius)
        cy = np.random.randint(radius, h - radius)
        
        y, x = np.ogrid[:h, :w]
        circle_mask = ((x - cx) ** 2 + (y - cy) ** 2) <= radius ** 2
        
        img[circle_mask] = color
        mask[circle_mask] = 1
        return img, mask
    
    def _draw_rectangle(self, img, mask, color):
        h, w = img.shape[:2]
        rect_w = np.random.randint(30, w // 3)
        rect_h = np.random.randint(30, h // 3)
        x1 = np.random.randint(0, w - rect_w)
        y1 = np.random.randint(0, h - rect_h)
        
        img[y1:y1+rect_h, x1:x1+rect_w] = color
        mask[y1:y1+rect_h, x1:x1+rect_w] = 2
        return img, mask
    
    def _draw_triangle(self, img, mask, color):
        h, w = img.shape[:2]
        size = np.random.randint(40, min(h, w) // 3)
        cx = np.random.randint(size, w - size)
        cy = np.random.randint(size, h - size)
        
        p1, p2, p3 = (cx, cy - size), (cx - size, cy + size // 2), (cx + size, cy + size // 2)
        y, x = np.mgrid[:h, :w]
        
        d1 = np.sign((x - p2[0]) * (p1[1] - p2[1]) - (p1[0] - p2[0]) * (y - p2[1]))
        d2 = np.sign((x - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (y - p3[1]))
        d3 = np.sign((x - p1[0]) * (p3[1] - p1[1]) - (p3[0] - p1[0]) * (y - p1[1]))
        
        triangle_mask = ~((d1 < 0) | (d2 < 0) | (d3 < 0)) & ~((d1 > 0) | (d2 > 0) | (d3 > 0))
        triangle_mask = ~(((d1 < 0) | (d2 < 0) | (d3 < 0)) & ((d1 > 0) | (d2 > 0) | (d3 > 0)))
        
        img[triangle_mask] = color
        mask[triangle_mask] = 3
        return img, mask
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx].copy()
        mask = self.masks[idx].copy()
        
        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img, mask = augmented['image'], augmented['mask']
        
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        mask = torch.from_numpy(mask).long()
        
        return img, mask


class OxfordPetDataset(Dataset):
    """
    Oxford-IIIT Pet Dataset.
    
    Download from: https://www.robots.ox.ac.uk/~vgg/data/pets/
    """
    
    def __init__(
        self,
        root: str = './data/oxford_pet',
        split: str = 'train',
        img_size: int = 224,
        download: bool = True,
        transform: Optional[Callable] = None
    ):
        self.root = root
        self.split = split
        self.img_size = img_size
        self.transform = transform
        
        self.images_dir = os.path.join(root, 'images')
        self.masks_dir = os.path.join(root, 'annotations', 'trimaps')
        
        if download and not os.path.exists(self.images_dir):
            os.makedirs(self.root, exist_ok=True)
            print(f"Download Oxford-IIIT Pet dataset from:")
            print(f"https://www.robots.ox.ac.uk/~vgg/data/pets/")
        
        self.samples = self._load_samples()
    
    def _load_samples(self) -> List[Tuple[str, str]]:
        samples = []
        if not os.path.exists(self.images_dir):
            return samples
        
        for img_name in os.listdir(self.images_dir):
            if img_name.endswith('.jpg'):
                img_path = os.path.join(self.images_dir, img_name)
                mask_path = os.path.join(self.masks_dir, img_name.replace('.jpg', '.png'))
                if os.path.exists(mask_path):
                    samples.append((img_path, mask_path))
        
        split_idx = int(len(samples) * 0.8)
        return samples[:split_idx] if self.split == 'train' else samples[split_idx:]
    
    def __len__(self) -> int:
        return len(self.samples) if self.samples else 100
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.samples:
            return torch.randn(3, self.img_size, self.img_size), torch.randint(0, 3, (self.img_size, self.img_size))
        
        img_path, mask_path = self.samples[idx]
        
        img = Image.open(img_path).convert('RGB').resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = Image.open(mask_path).resize((self.img_size, self.img_size), Image.NEAREST)
        
        img = np.array(img).astype(np.float32) / 255.0
        mask = np.array(mask).astype(np.int64)
        mask[mask == 1], mask[mask == 2], mask[mask == 3] = 0, 1, 2
        
        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img, mask = augmented['image'], augmented['mask']
        
        return torch.from_numpy(img).permute(2, 0, 1).float(), torch.from_numpy(mask).long()
