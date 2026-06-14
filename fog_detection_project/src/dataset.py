"""
Custom PyTorch Dataset for Fog Detection
Handles loading and processing of fog images with labels
"""

import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np


class FogDetectionDataset(Dataset):
    """
    Custom PyTorch Dataset for Fog Detection
    
    Expects directory structure:
    dataset_root/
        ├── train/
        │   ├── no_fog/
        │   ├── low_fog/
        │   ├── medium_fog/
        │   └── high_fog/
        ├── val/
        │   ├── no_fog/
        │   ├── low_fog/
        │   ├── medium_fog/
        │   └── high_fog/
        └── test/
            ├── no_fog/
            ├── low_fog/
            ├── medium_fog/
            └── high_fog/
    """
    
    # Class labels and corresponding density values
    CLASS_NAMES = ['no_fog', 'low_fog', 'medium_fog', 'high_fog']
    CLASS_TO_IDX = {cls_name: idx for idx, cls_name in enumerate(CLASS_NAMES)}
    DENSITY_VALUES = {0: 0.0, 1: 0.33, 2: 0.66, 3: 1.0}
    
    def __init__(self, root_dir, split='train', transform=None, use_density_targets=False):
        """
        Initialize the dataset
        
        Args:
            root_dir: Path to the dataset directory
            split: One of 'train', 'val', or 'test'
            transform: Torchvision transforms to apply
            use_density_targets: If True, use regression targets; if False, use class labels
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.use_density_targets = use_density_targets
        
        self.split_dir = os.path.join(root_dir, split)
        
        if not os.path.exists(self.split_dir):
            raise ValueError(f"Split directory not found: {self.split_dir}")
        
        # Collect all image paths and labels
        self.image_paths = []
        self.labels = []
        self.density_targets = []
        
        self._load_dataset()
        
    def _load_dataset(self):
        """Load all images and their corresponding labels"""
        for class_idx, class_name in enumerate(self.CLASS_NAMES):
            class_dir = os.path.join(self.split_dir, class_name)
            
            if not os.path.exists(class_dir):
                print(f"Warning: Class directory not found: {class_dir}")
                continue
            
            # Get all image files in the class directory
            for img_file in os.listdir(class_dir):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                    img_path = os.path.join(class_dir, img_file)
                    self.image_paths.append(img_path)
                    self.labels.append(class_idx)
                    self.density_targets.append(self.DENSITY_VALUES[class_idx])
        
        print(f"Loaded {len(self.image_paths)} images for split '{self.split}'")
    
    def __len__(self):
        """Return the total number of images"""
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """
        Get a sample from the dataset
        
        Args:
            idx: Index of the sample
            
        Returns:
            image: Transformed image tensor
            label: Class label (0-3)
            density_target: Fog density target (0-1)
        """
        try:
            # Load image
            img_path = self.image_paths[idx]
            image = Image.open(img_path).convert('RGB')
            
            # Apply transforms
            if self.transform:
                image = self.transform(image)
            
            # Get label and density target as proper torch tensors
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            density_target = torch.tensor(self.density_targets[idx], dtype=torch.float32)

            return image, label, density_target
        
        except Exception as e:
            print(f"Error loading image {self.image_paths[idx]}: {e}")
            # Return a dummy sample if loading fails
            dummy_image = torch.zeros(3, 224, 224)
            return dummy_image, torch.tensor(0, dtype=torch.long), torch.tensor(0.0, dtype=torch.float32)


def get_transforms(image_size=224, augment=True):
    """
    Get data transforms for training and validation
    
    Args:
        image_size: Size to resize images to (default: 224)
        augment: Whether to apply data augmentation (default: True)
        
    Returns:
        train_transform: Transforms for training data
        val_transform: Transforms for validation/test data
    """
    
    # Normalization values from ImageNet
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    # Training transforms with augmentation
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        normalize
    ]) if augment else transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize
    ])
    
    # Validation/test transforms (no augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize
    ])
    
    return train_transform, val_transform


def get_dataloaders(dataset_root, batch_size=32, num_workers=0, image_size=224):
    """
    Create train, validation, and test dataloaders
    
    Args:
        dataset_root: Path to the dataset root directory
        batch_size: Batch size for dataloaders (default: 32)
        num_workers: Number of workers for data loading (default: 0)
        image_size: Image size (default: 224)
        
    Returns:
        train_loader: Training dataloader
        val_loader: Validation dataloader
        test_loader: Test dataloader
    """
    
    train_transform, val_transform = get_transforms(image_size=image_size, augment=True)
    
    # Create datasets
    train_dataset = FogDetectionDataset(
        dataset_root, 
        split='train', 
        transform=train_transform
    )
    
    val_dataset = FogDetectionDataset(
        dataset_root, 
        split='val', 
        transform=val_transform
    )
    
    test_dataset = FogDetectionDataset(
        dataset_root, 
        split='test', 
        transform=val_transform
    )
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
