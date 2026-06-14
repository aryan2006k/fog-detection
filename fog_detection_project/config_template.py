"""
Configuration Template for Fog Detection Project
Copy this file to config.py and customize for your needs
"""

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

DATASET_CONFIG = {
    'root_dir': './dataset',
    'train_split': 'train',
    'val_split': 'val',
    'test_split': 'test',
    'image_size': 224,
    'class_names': ['no_fog', 'low_fog', 'medium_fog', 'high_fog'],
    'num_classes': 4,
}

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

TRAINING_CONFIG = {
    # Model architecture
    'model_name': 'resnet18',  # 'resnet18' or 'mobilenetv2'
    'pretrained': True,
    'dropout_rate': 0.5,
    
    # Training parameters
    'epochs': 50,
    'batch_size': 32,
    'learning_rate': 1e-3,
    'weight_decay': 1e-5,
    'momentum': 0.9,
    
    # Scheduler
    'scheduler': 'reduce_on_plateau',  # 'reduce_on_plateau' or 'cosine'
    'lr_patience': 5,
    'lr_factor': 0.5,
    
    # Early stopping
    'early_stopping_patience': 10,
    
    # Backbone training
    'freeze_backbone_initial': True,
    'unfreeze_at_epoch': None,  # Set to epoch number to unfreeze
    
    # Loss weights
    'class_loss_weight': 1.0,
    'regression_loss_weight': 0.5,
    
    # Data loading
    'num_workers': 0,
    'pin_memory': True,
    'shuffle_train': True,
    
    # Device
    'device': 'cuda',  # 'cuda' or 'cpu'
    'mixed_precision': False,  # Experimental
}

# ============================================================================
# INFERENCE CONFIGURATION
# ============================================================================

INFERENCE_CONFIG = {
    # Model
    'model_name': 'resnet18',
    'model_path': './models/fog_model.pth',
    
    # Inference
    'batch_size': 32,
    'image_size': 224,
    'device': 'cuda',
    
    # Display options
    'display_confidence': True,
    'display_density': True,
    'display_fps': True,
    
    # Visualization
    'output_dir': './predictions',
    'save_visualizations': True,
}

# ============================================================================
# VIDEO PROCESSING CONFIGURATION
# ============================================================================

VIDEO_CONFIG = {
    # Video processing
    'frame_skip': 1,  # Process every Nth frame
    'max_frames': None,  # None for all frames
    'output_codec': 'mp4v',
    'output_fps': 30,
    
    # Display
    'display_confidence': True,
    'display_density': True,
    'display_class_probs': False,
    
    # Performance
    'num_workers': 0,
}

# ============================================================================
# REAL-TIME WEBCAM CONFIGURATION
# ============================================================================

WEBCAM_CONFIG = {
    # Webcam
    'camera_id': 0,
    'resolution': (1280, 720),  # Width, Height
    
    # Processing
    'smoothing_enabled': True,
    'smoothing_window': 5,  # Number of frames for temporal smoothing
    
    # Display
    'display_fps': True,
    'display_confidence': True,
    'display_density': True,
    'display_class_probs': False,
    'font_scale': 1.0,
    
    # Recording
    'save_video': None,  # Path to save video, None to not save
    'save_frames': False,  # Save individual frames
    'frame_save_dir': './webcam_frames',
    
    # Performance
    'skip_frames': 1,  # Process every Nth frame for speed
}

# ============================================================================
# DATA AUGMENTATION CONFIGURATION
# ============================================================================

AUGMENTATION_CONFIG = {
    # Geometric transforms
    'horizontal_flip_prob': 0.5,
    'vertical_flip_prob': 0.3,
    'rotation_range': 15,  # degrees
    'translation_range': 0.1,  # 10% of image
    
    # Color transforms
    'brightness_range': 0.2,
    'contrast_range': 0.2,
    'saturation_range': 0.2,
    'hue_range': 0.0,  # Usually 0 for foggy images
    
    # Blur and noise
    'blur_prob': 0.3,
    'blur_kernel_range': (3, 5),
    'gaussian_noise_prob': 0.2,
    
    # Morphological operations
    'clahe_enabled': True,
    'clahe_clip_limit': 3.0,
}

# ============================================================================
# PREPROCESSING CONFIGURATION
# ============================================================================

PREPROCESSING_CONFIG = {
    # Normalization (ImageNet values)
    'normalize_mean': [0.485, 0.456, 0.406],
    'normalize_std': [0.229, 0.224, 0.225],
    
    # Preprocessing methods
    'resize_interpolation': 'linear',  # 'linear', 'nearest', 'cubic'
    'auto_contrast_enhancement': True,
    'noise_reduction_method': 'bilateral',  # 'bilateral', 'morphological', 'gaussian'
    'noise_reduction_strength': 1.0,
    
    # Image quality checks
    'min_image_size': 100,  # Skip images smaller than this
    'validate_images': True,
}

# ============================================================================
# LOGGING AND OUTPUT CONFIGURATION
# ============================================================================

OUTPUT_CONFIG = {
    # Directories
    'models_dir': './models',
    'logs_dir': './logs',
    'predictions_dir': './predictions',
    'metrics_dir': './metrics',
    
    # File naming
    'model_name': 'fog_model.pth',
    'metrics_name': 'metrics.json',
    'plot_name': 'training_history.png',
    'log_name': 'training.log',
    
    # Logging
    'log_level': 'INFO',  # 'DEBUG', 'INFO', 'WARNING', 'ERROR'
    'save_logs': True,
    'print_interval': 50,  # Print stats every N batches
    
    # Visualization
    'plot_training': True,
    'plot_every_n_epochs': 1,
    'dpi': 300,  # Resolution for saved plots
}

# ============================================================================
# CLASS DISTRIBUTION AND WEIGHTING
# ============================================================================

CLASS_WEIGHT_CONFIG = {
    # Use None for equal weights, or specify custom weights
    'weights': None,  # e.g., [1.0, 1.2, 1.5, 2.0] for imbalanced data
    'auto_compute': True,  # Compute weights from class frequencies
    'smooth_factor': 1.0,  # Smoothing factor for weight computation
}

# ============================================================================
# LOSS FUNCTION CONFIGURATION
# ============================================================================

LOSS_CONFIG = {
    # Classification loss
    'classification_loss': 'cross_entropy',  # 'cross_entropy' or 'focal'
    'focal_loss_alpha': 0.25,  # For focal loss
    'focal_loss_gamma': 2.0,  # For focal loss
    
    # Regression loss
    'regression_loss': 'mse',  # 'mse' or 'mae' or 'smooth_l1'
    'regression_reduction': 'mean',  # 'mean' or 'sum'
    
    # Loss weighting
    'classification_weight': 1.0,
    'regression_weight': 0.5,
}

# ============================================================================
# OPTIMIZER CONFIGURATION
# ============================================================================

OPTIMIZER_CONFIG = {
    # Optimizer selection
    'optimizer': 'adam',  # 'adam', 'sgd', 'adamw'
    
    # Adam/AdamW parameters
    'beta1': 0.9,
    'beta2': 0.999,
    'epsilon': 1e-8,
    
    # SGD parameters
    'momentum': 0.9,
    'nesterov': True,
    
    # General
    'weight_decay': 1e-5,
    'gradient_clip': 1.0,  # Max gradient norm
}

# ============================================================================
# MODEL CHECKPOINT CONFIGURATION
# ============================================================================

CHECKPOINT_CONFIG = {
    # Save strategy
    'save_best_only': True,
    'save_every_n_epochs': None,  # Save checkpoint every N epochs (None to disable)
    'save_last': True,  # Always save last checkpoint
    
    # What to save
    'save_optimizer_state': True,
    'save_scheduler_state': True,
    'save_metrics': True,
    
    # Checkpoint cleanup
    'keep_only_best': True,
    'keep_n_checkpoints': 5,
}

# ============================================================================
# EVALUATION CONFIGURATION
# ============================================================================

EVALUATION_CONFIG = {
    # Evaluation metrics
    'compute_confusion_matrix': True,
    'compute_roc_curve': False,  # For binary classification
    'per_class_metrics': True,
    
    # Evaluation frequency
    'evaluate_on_val': True,
    'evaluate_on_test': True,
    'eval_every_n_epochs': 1,
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_config(section='all'):
    """
    Get configuration dictionary
    
    Args:
        section: Configuration section to retrieve
        
    Returns:
        Configuration dictionary
    """
    configs = {
        'dataset': DATASET_CONFIG,
        'training': TRAINING_CONFIG,
        'inference': INFERENCE_CONFIG,
        'video': VIDEO_CONFIG,
        'webcam': WEBCAM_CONFIG,
        'augmentation': AUGMENTATION_CONFIG,
        'preprocessing': PREPROCESSING_CONFIG,
        'output': OUTPUT_CONFIG,
        'class_weight': CLASS_WEIGHT_CONFIG,
        'loss': LOSS_CONFIG,
        'optimizer': OPTIMIZER_CONFIG,
        'checkpoint': CHECKPOINT_CONFIG,
        'evaluation': EVALUATION_CONFIG,
    }
    
    if section == 'all':
        return configs
    return configs.get(section, {})


def print_config(section='all'):
    """Print configuration"""
    import json
    configs = get_config(section)
    
    if section == 'all':
        for sec_name, sec_config in configs.items():
            print(f"\n{'='*60}")
            print(f"{sec_name.upper()}")
            print(f"{'='*60}")
            print(json.dumps(sec_config, indent=2))
    else:
        print(json.dumps(configs, indent=2))


if __name__ == '__main__':
    # Print all configurations
    print_config('all')
