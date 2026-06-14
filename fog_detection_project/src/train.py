"""
Training Script for Fog Detection Model
Handles model training, validation, and checkpoint saving
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import argparse
from tqdm import tqdm
import numpy as np

from .model import FogDetectionModel, MobileNetFogDetectionModel
from .dataset import get_dataloaders
from .utils import (
    get_device, save_model, AverageMeter, calculate_accuracy, 
    calculate_regression_metrics, plot_training_history, 
    save_training_metrics, count_parameters
)


class FogDetectionTrainer:
    """Trainer class for Fog Detection Model"""
    
    def __init__(self, model, device, learning_rate=1e-3, weight_decay=1e-5):
        """
        Initialize trainer
        
        Args:
            model: PyTorch model
            device: Device to train on
            learning_rate: Initial learning rate (default: 1e-3)
            weight_decay: Weight decay for regularization (default: 1e-5)
        """
        self.model = model.to(device)
        self.device = device
        
        # Loss functions
        self.criterion_class = nn.CrossEntropyLoss()
        self.criterion_regression = nn.MSELoss()
        
        # Optimizer
        self.optimizer = optim.Adam(
            model.parameters(), 
            lr=learning_rate, 
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler (remove verbose for compatibility)
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
        
        # Training history
        self.history = {
            'train_class_loss': [],
            'val_class_loss': [],
            'train_reg_loss': [],
            'val_reg_loss': [],
            'train_acc': [],
            'val_acc': [],
            'train_mae': [],
            'val_mae': []
        }
        
        # Print model info
        print("\nModel Architecture:")
        print(model)
        print("\nParameter Count:")
        count_parameters(model)
    
    def train_epoch(self, train_loader, epoch, total_epochs):
        """
        Train one epoch
        
        Args:
            train_loader: Training dataloader
            epoch: Current epoch number
            total_epochs: Total number of epochs
            
        Returns:
            Dictionary with epoch metrics
        """
        self.model.train()
        
        class_loss_meter = AverageMeter('Class Loss')
        reg_loss_meter = AverageMeter('Reg Loss')
        accuracy_meter = AverageMeter('Accuracy')
        mae_meter = AverageMeter('MAE')
        
        # Progress bar
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{total_epochs} [TRAIN]')
        
        for images, class_labels, density_targets in pbar:
            # Move to device
            images = images.to(self.device)
            class_labels = class_labels.to(self.device)
            density_targets = density_targets.to(self.device).unsqueeze(1)
            
            # Forward pass
            class_logits, density_pred = self.model(images)
            
            # Calculate losses
            class_loss = self.criterion_class(class_logits, class_labels)
            reg_loss = self.criterion_regression(density_pred, density_targets)
            
            # Total loss (weighted combination)
            total_loss = class_loss + 0.5 * reg_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Calculate metrics
            accuracy = calculate_accuracy(class_logits, class_labels)
            reg_metrics = calculate_regression_metrics(density_pred, density_targets)
            
            # Update meters
            class_loss_meter.update(class_loss.item(), images.size(0))
            reg_loss_meter.update(reg_loss.item(), images.size(0))
            accuracy_meter.update(accuracy, images.size(0))
            mae_meter.update(reg_metrics['mae'], images.size(0))
            
            # Update progress bar
            pbar.set_postfix({
                'Class Loss': f'{class_loss_meter.avg:.4f}',
                'Reg Loss': f'{reg_loss_meter.avg:.4f}',
                'Accuracy': f'{accuracy_meter.avg:.2f}%',
                'MAE': f'{mae_meter.avg:.4f}'
            })
        
        return {
            'class_loss': class_loss_meter.avg,
            'reg_loss': reg_loss_meter.avg,
            'accuracy': accuracy_meter.avg,
            'mae': mae_meter.avg
        }
    
    def validate(self, val_loader, epoch, total_epochs):
        """
        Validate model
        
        Args:
            val_loader: Validation dataloader
            epoch: Current epoch number
            total_epochs: Total number of epochs
            
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        
        class_loss_meter = AverageMeter('Class Loss')
        reg_loss_meter = AverageMeter('Reg Loss')
        accuracy_meter = AverageMeter('Accuracy')
        mae_meter = AverageMeter('MAE')
        
        pbar = tqdm(val_loader, desc=f'Epoch {epoch}/{total_epochs} [VAL]')
        
        with torch.no_grad():
            for images, class_labels, density_targets in pbar:
                # Move to device
                images = images.to(self.device)
                class_labels = class_labels.to(self.device)
                density_targets = density_targets.to(self.device).unsqueeze(1)
                
                # Forward pass
                class_logits, density_pred = self.model(images)
                
                # Calculate losses
                class_loss = self.criterion_class(class_logits, class_labels)
                reg_loss = self.criterion_regression(density_pred, density_targets)
                
                # Calculate metrics
                accuracy = calculate_accuracy(class_logits, class_labels)
                reg_metrics = calculate_regression_metrics(density_pred, density_targets)
                
                # Update meters
                class_loss_meter.update(class_loss.item(), images.size(0))
                reg_loss_meter.update(reg_loss.item(), images.size(0))
                accuracy_meter.update(accuracy, images.size(0))
                mae_meter.update(reg_metrics['mae'], images.size(0))
                
                # Update progress bar
                pbar.set_postfix({
                    'Class Loss': f'{class_loss_meter.avg:.4f}',
                    'Reg Loss': f'{reg_loss_meter.avg:.4f}',
                    'Accuracy': f'{accuracy_meter.avg:.2f}%',
                    'MAE': f'{mae_meter.avg:.4f}'
                })
        
        return {
            'class_loss': class_loss_meter.avg,
            'reg_loss': reg_loss_meter.avg,
            'accuracy': accuracy_meter.avg,
            'mae': mae_meter.avg
        }
    
    def train(self, train_loader, val_loader, num_epochs, model_save_path, 
              metrics_save_path, unfreeze_at_epoch=None):
        """
        Full training loop
        
        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            num_epochs: Number of epochs to train
            model_save_path: Path to save best model
            metrics_save_path: Path to save training metrics
            unfreeze_at_epoch: Epoch at which to unfreeze backbone (optional)
        """
        best_val_loss = float('inf')
        patience = 10
        patience_counter = 0
        
        print("\nStarting training...\n")
        
        for epoch in range(1, num_epochs + 1):
            # Unfreeze backbone at specified epoch
            if unfreeze_at_epoch and epoch == unfreeze_at_epoch:
                print(f"\nUnfreezing backbone at epoch {epoch}")
                self.model.unfreeze_backbone()
            
            # Train
            train_metrics = self.train_epoch(train_loader, epoch, num_epochs)
            
            # Validate
            val_metrics = self.validate(val_loader, epoch, num_epochs)
            
            # Update history
            self.history['train_class_loss'].append(train_metrics['class_loss'])
            self.history['val_class_loss'].append(val_metrics['class_loss'])
            self.history['train_reg_loss'].append(train_metrics['reg_loss'])
            self.history['val_reg_loss'].append(val_metrics['reg_loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['train_mae'].append(train_metrics['mae'])
            self.history['val_mae'].append(val_metrics['mae'])
            
            # Update learning rate scheduler
            val_loss = val_metrics['class_loss'] + 0.5 * val_metrics['reg_loss']
            self.scheduler.step(val_loss)
            
            # Print epoch summary
            print(f"\nEpoch {epoch}/{num_epochs} Summary:")
            print(f"  Train - Class Loss: {train_metrics['class_loss']:.4f}, "
                  f"Reg Loss: {train_metrics['reg_loss']:.4f}, "
                  f"Accuracy: {train_metrics['accuracy']:.2f}%, "
                  f"MAE: {train_metrics['mae']:.4f}")
            print(f"  Val   - Class Loss: {val_metrics['class_loss']:.4f}, "
                  f"Reg Loss: {val_metrics['reg_loss']:.4f}, "
                  f"Accuracy: {val_metrics['accuracy']:.2f}%, "
                  f"MAE: {val_metrics['mae']:.4f}\n")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                save_model(self.model, self.optimizer, epoch, val_loss, model_save_path)
            else:
                patience_counter += 1
                
                # Early stopping
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch}")
                    break
        
        print("\nTraining completed!")
        
        # Save training history
        save_training_metrics(self.history, metrics_save_path)
        
        # Plot training history
        plot_training_history(self.history, save_path=os.path.join(
            os.path.dirname(metrics_save_path), 'training_history.png'
        ))


def main():
    """Main training function"""
    
    parser = argparse.ArgumentParser(description='Train Fog Detection Model')
    parser.add_argument('--dataset_root', type=str, default='./dataset',
                       help='Path to dataset root directory')
    parser.add_argument('--model_name', type=str, default='resnet18',
                       choices=['resnet18', 'mobilenetv2'],
                       help='Model architecture to use')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay')
    parser.add_argument('--model_save_path', type=str, default='./models/fog_model.pth',
                       help='Path to save model')
    parser.add_argument('--metrics_save_path', type=str, default='./models/metrics.json',
                       help='Path to save metrics')
    parser.add_argument('--unfreeze_at_epoch', type=int, default=None,
                       help='Epoch at which to unfreeze backbone')
    parser.add_argument('--num_workers', type=int, default=0,
                       help='Number of workers for data loading')
    
    args = parser.parse_args()
    
    # Get device
    device = get_device(prefer_gpu=True)
    
    # Create model
    if args.model_name == 'resnet18':
        model = FogDetectionModel(num_classes=4, pretrained=True)
    else:
        model = MobileNetFogDetectionModel(num_classes=4, pretrained=True)
    
    print(f"Using model: {args.model_name}")
    
    # Freeze backbone for initial training
    model.freeze_backbone()
    print("Backbone frozen for initial training")
    
    # Get dataloaders
    train_loader, val_loader, _ = get_dataloaders(
        args.dataset_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Create trainer
    trainer = FogDetectionTrainer(
        model,
        device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Train
    trainer.train(
        train_loader,
        val_loader,
        num_epochs=args.epochs,
        model_save_path=args.model_save_path,
        metrics_save_path=args.metrics_save_path,
        unfreeze_at_epoch=args.unfreeze_at_epoch
    )


if __name__ == '__main__':
    main()
