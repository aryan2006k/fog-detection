"""
Fog Detection Package
Complete end-to-end fog detection and density estimation using deep learning
"""

__version__ = "1.0"
__author__ = "ML Engineer"
__description__ = "Fog Detection and Density Estimation Project"

from .model import FogDetectionModel, MobileNetFogDetectionModel
from .dataset import FogDetectionDataset, get_dataloaders, get_transforms
from .preprocess import ImagePreprocessor, VideoPreprocessor
from .utils import (
    get_device,
    save_model,
    load_model,
    calculate_accuracy,
    get_fog_level_from_density,
    get_fog_level_label
)

__all__ = [
    'FogDetectionModel',
    'MobileNetFogDetectionModel',
    'FogDetectionDataset',
    'get_dataloaders',
    'get_transforms',
    'ImagePreprocessor',
    'VideoPreprocessor',
    'get_device',
    'save_model',
    'load_model',
    'calculate_accuracy',
    'get_fog_level_from_density',
    'get_fog_level_label',
]
