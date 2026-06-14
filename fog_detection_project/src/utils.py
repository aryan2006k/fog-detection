"""
Utility Functions for Fog Detection Project
Helper functions for training, evaluation, and inference
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import json
import cv2


class AverageMeter:
    """Compute and store the average and current value"""
    
    def __init__(self, name='Metric', fmt=':f'):
        """
        Initialize metric tracker
        
        Args:
            name: Name of the metric
            fmt: Format string for display
        """
        self.name = name
        self.fmt = fmt
        self.reset()
    
    def reset(self):
        """Reset all statistics"""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        """
        Update statistics
        
        Args:
            val: Value to add
            n: Number of samples
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        """Format metric for printing"""
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(name=self.name, val=self.val, avg=self.avg)


def get_device(prefer_gpu=True):
    """
    Get computing device (GPU if available, otherwise CPU)
    
    Args:
        prefer_gpu: Whether to prefer GPU (default: True)
        
    Returns:
        torch.device object
    """
    if prefer_gpu and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    return device


def save_model(model, optimizer, epoch, loss, model_path):
    """
    Save model checkpoint
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        loss: Current loss
        model_path: Path to save model
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'timestamp': datetime.now().isoformat()
    }
    
    torch.save(checkpoint, model_path)
    print(f"Model saved to {model_path}")


def load_model(model, model_path, device, load_optimizer=False):
    """
    Load model checkpoint
    
    Args:
        model: PyTorch model
        model_path: Path to model checkpoint
        device: Device to load model on
        load_optimizer: Whether to load optimizer state (default: False)
        
    Returns:
        epoch, loss, optimizer (if load_optimizer=True)
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', 0)
    
    print(f"Model loaded from {model_path} (epoch: {epoch})")
    
    if load_optimizer:
        return epoch, loss, checkpoint.get('optimizer_state_dict')
    
    return epoch, loss


def calculate_accuracy(outputs, targets):
    """
    Calculate classification accuracy
    
    Args:
        outputs: Model predictions (logits)
        targets: Ground truth labels
        
    Returns:
        Accuracy as percentage
    """
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == targets).sum().item()
    total = targets.size(0)
    
    return 100.0 * correct / total


def calculate_regression_metrics(predictions, targets):
    """
    Calculate regression metrics (MAE, RMSE)
    
    Args:
        predictions: Predicted values
        targets: Ground truth values
        
    Returns:
        Dictionary with metrics
    """
    mae = torch.mean(torch.abs(predictions - targets)).item()
    mse = torch.mean((predictions - targets) ** 2).item()
    rmse = np.sqrt(mse)
    
    return {'mae': mae, 'rmse': rmse, 'mse': mse}


def plot_training_history(history, save_path=None):
    """
    Plot training history
    
    Args:
        history: Dictionary with training metrics
        save_path: Path to save plot (optional)
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Classification loss
    axes[0, 0].plot(history['train_class_loss'], label='Train', linewidth=2)
    axes[0, 0].plot(history['val_class_loss'], label='Validation', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Classification Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Regression loss
    axes[0, 1].plot(history['train_reg_loss'], label='Train', linewidth=2)
    axes[0, 1].plot(history['val_reg_loss'], label='Validation', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Regression Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Classification accuracy
    axes[1, 0].plot(history['train_acc'], label='Train', linewidth=2)
    axes[1, 0].plot(history['val_acc'], label='Validation', linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].set_title('Classification Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Regression MAE
    axes[1, 1].plot(history['train_mae'], label='Train', linewidth=2)
    axes[1, 1].plot(history['val_mae'], label='Validation', linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('MAE')
    axes[1, 1].set_title('Regression MAE')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def save_training_metrics(metrics, save_path):
    """
    Save training metrics to JSON file
    
    Args:
        metrics: Dictionary with training metrics
        save_path: Path to save metrics
    """
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    
    # Convert numpy arrays to lists for JSON serialization
    metrics_json = {}
    for key, value in metrics.items():
        if isinstance(value, (list, np.ndarray)):
            metrics_json[key] = [float(v) for v in value]
        else:
            metrics_json[key] = value
    
    with open(save_path, 'w') as f:
        json.dump(metrics_json, f, indent=4)
    
    print(f"Metrics saved to {save_path}")


def get_fog_level_label(class_idx):
    """
    Get fog level label from class index
    
    Args:
        class_idx: Class index (0-3)
        
    Returns:
        Fog level label string
    """
    labels = ['No Fog', 'Low Fog', 'Medium Fog', 'High Fog']
    return labels[class_idx] if 0 <= class_idx < len(labels) else 'Unknown'


def get_fog_level_from_density(density_score):
    """
    Get fog level from density score (0-1)
    
    Args:
        density_score: Fog density score (0-1)
        
    Returns:
        Fog level label and class index
    """
    if density_score < 0.25:
        return 'No Fog', 0
    elif density_score < 0.5:
        return 'Low Fog', 1
    elif density_score < 0.75:
        return 'Medium Fog', 2
    else:
        return 'High Fog', 3


def visualize_predictions(image, class_pred, density_pred, class_label, true_label=None):
    """
    Visualize predictions on image
    
    Args:
        image: Input image (numpy array, 0-255)
        class_pred: Predicted class index
        density_pred: Predicted density score (0-1)
        class_label: Label of predicted class
        true_label: True label (optional)
        
    Returns:
        Image with predictions drawn
    """
    image_copy = image.copy()
    
    if image_copy.max() <= 1.0:
        image_copy = (image_copy * 255).astype(np.uint8)
    
    # Ensure image is in BGR format for OpenCV
    if len(image_copy.shape) == 2:
        image_copy = np.stack([image_copy] * 3, axis=2)
    
    height, width = image_copy.shape[:2]
    
    # Draw prediction text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    color = (0, 255, 0)  # Green
    
    text_lines = [
        f"Fog Level: {class_label}",
        f"Density: {density_pred:.2f}",
        f"Confidence: {max(density_pred, 1 - density_pred):.2f}"
    ]
    
    if true_label:
        text_lines.append(f"True Label: {true_label}")
    
    # Draw background rectangle and text
    y_offset = 30
    for line in text_lines:
        text_size = cv2.getTextSize(line, font, font_scale, thickness)[0]
        cv2.rectangle(image_copy, (10, y_offset - text_size[1] - 5),
                     (20 + text_size[0], y_offset + 5), (0, 0, 0), -1)
        cv2.putText(image_copy, line, (15, y_offset), font, font_scale, color, thickness)
        y_offset += 35
    
    return image_copy


def print_model_summary(model, input_size=(1, 3, 224, 224)):
    """
    Print model architecture summary
    
    Args:
        model: PyTorch model
        input_size: Input tensor size (default: (1, 3, 224, 224))
    """
    try:
        from torchsummary import summary
        summary(model, input_size[1:])
    except ImportError:
        print("torchsummary not installed. Showing model architecture:")
        print(model)


def count_parameters(model):
    """
    Count total number of parameters in model
    
    Args:
        model: PyTorch model
        
    Returns:
        Total number of parameters
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    return total_params, trainable_params
