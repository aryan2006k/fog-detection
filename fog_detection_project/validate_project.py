"""
Validation and Test Script for Fog Detection Project
Verifies all modules work correctly
"""

import sys
import traceback

def test_imports():
    """Test all required imports"""
    print("=" * 60)
    print("Testing Imports...")
    print("=" * 60)
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        import torchvision
        print(f"✓ torchvision {torchvision.__version__}")
    except ImportError as e:
        print(f"✗ torchvision import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        import cv2
        print(f"✓ OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        return False
    
    try:
        from PIL import Image
        print(f"✓ Pillow")
    except ImportError as e:
        print(f"✗ Pillow import failed: {e}")
        return False
    
    try:
        import matplotlib
        print(f"✓ Matplotlib {matplotlib.__version__}")
    except ImportError as e:
        print(f"✗ Matplotlib import failed: {e}")
        return False
    
    try:
        from tqdm import tqdm
        print(f"✓ tqdm")
    except ImportError as e:
        print(f"✗ tqdm import failed: {e}")
        return False
    
    print()
    return True


def test_project_modules():
    """Test project module imports"""
    print("=" * 60)
    print("Testing Project Modules...")
    print("=" * 60)
    
    try:
        from src.model import FogDetectionModel, MobileNetFogDetectionModel
        print("✓ model.py - FogDetectionModel")
        print("✓ model.py - MobileNetFogDetectionModel")
    except Exception as e:
        print(f"✗ model.py import failed: {e}")
        traceback.print_exc()
        return False
    
    try:
        from src.dataset import FogDetectionDataset, get_dataloaders, get_transforms
        print("✓ dataset.py - FogDetectionDataset")
        print("✓ dataset.py - get_dataloaders")
        print("✓ dataset.py - get_transforms")
    except Exception as e:
        print(f"✗ dataset.py import failed: {e}")
        traceback.print_exc()
        return False
    
    try:
        from src.preprocess import ImagePreprocessor, VideoPreprocessor
        print("✓ preprocess.py - ImagePreprocessor")
        print("✓ preprocess.py - VideoPreprocessor")
    except Exception as e:
        print(f"✗ preprocess.py import failed: {e}")
        traceback.print_exc()
        return False
    
    try:
        from src.utils import (
            get_device, save_model, load_model,
            calculate_accuracy, get_fog_level_from_density
        )
        print("✓ utils.py - Utility functions")
    except Exception as e:
        print(f"✗ utils.py import failed: {e}")
        traceback.print_exc()
        return False
    
    try:
        from src.train import FogDetectionTrainer
        print("✓ train.py - FogDetectionTrainer")
    except Exception as e:
        print(f"✗ train.py import failed: {e}")
        traceback.print_exc()
        return False
    
    try:
        from src.predict_image import FogDetector
        print("✓ predict_image.py - FogDetector")
    except Exception as e:
        print(f"✗ predict_image.py import failed: {e}")
        traceback.print_exc()
        return False
    
    try:
        from src.predict_video import VideoFogDetector
        print("✓ predict_video.py - VideoFogDetector")
    except Exception as e:
        print(f"✗ predict_video.py import failed: {e}")
        traceback.print_exc()
        return False
    
    try:
        from src.webcam_detect import WebcamFogDetector
        print("✓ webcam_detect.py - WebcamFogDetector")
    except Exception as e:
        print(f"✗ webcam_detect.py import failed: {e}")
        traceback.print_exc()
        return False
    
    print()
    return True


def test_model_creation():
    """Test model instantiation"""
    print("=" * 60)
    print("Testing Model Creation...")
    print("=" * 60)
    
    try:
        import torch
        from src.model import FogDetectionModel, MobileNetFogDetectionModel
        
        # Test ResNet18 model
        model1 = FogDetectionModel(num_classes=4, pretrained=False)
        model1.eval()  # Set to evaluation mode
        print(f"✓ ResNet18 model created")
        print(f"  - Parameters: {sum(p.numel() for p in model1.parameters()):,}")
        
        # Test MobileNetV2 model
        model2 = MobileNetFogDetectionModel(num_classes=4, pretrained=False)
        model2.eval()  # Set to evaluation mode
        print(f"✓ MobileNetV2 model created")
        print(f"  - Parameters: {sum(p.numel() for p in model2.parameters()):,}")
        
        # Test forward pass
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            class_logits, density = model1(dummy_input)
        print(f"✓ Forward pass successful")
        print(f"  - Class logits shape: {class_logits.shape}")
        print(f"  - Density shape: {density.shape}")
        
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        traceback.print_exc()
        return False
    
    print()
    return True


def test_utils():
    """Test utility functions"""
    print("=" * 60)
    print("Testing Utility Functions...")
    print("=" * 60)
    
    try:
        from src.utils import get_fog_level_from_density, get_fog_level_label
        
        # Test density to fog level conversion
        test_densities = [0.0, 0.25, 0.5, 0.75, 1.0]
        for density in test_densities:
            fog_level, class_idx = get_fog_level_from_density(density)
            print(f"✓ Density {density:.2f} → {fog_level} (class {class_idx})")
        
        # Test label retrieval
        for i in range(4):
            label = get_fog_level_label(i)
            print(f"✓ Class {i} → {label}")
        
    except Exception as e:
        print(f"✗ Utility functions failed: {e}")
        traceback.print_exc()
        return False
    
    print()
    return True


def test_device():
    """Test device detection"""
    print("=" * 60)
    print("Testing Device Detection...")
    print("=" * 60)
    
    try:
        from src.utils import get_device
        import torch
        
        device = get_device(prefer_gpu=True)
        print(f"✓ Device: {device}")
        print(f"✓ CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        
    except Exception as e:
        print(f"✗ Device detection failed: {e}")
        traceback.print_exc()
        return False
    
    print()
    return True


def main():
    """Run all tests"""
    print("\n")
    print("█" * 60)
    print("  FOG DETECTION PROJECT - VALIDATION TEST SUITE")
    print("█" * 60)
    print("\n")
    
    all_passed = True
    
    # Run tests
    if not test_imports():
        all_passed = False
    
    if not test_device():
        all_passed = False
    
    if not test_project_modules():
        all_passed = False
    
    if not test_model_creation():
        all_passed = False
    
    if not test_utils():
        all_passed = False
    
    # Print summary
    print("=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    
    if all_passed:
        print("✓ ALL TESTS PASSED - PROJECT IS READY TO USE!")
    else:
        print("✗ SOME TESTS FAILED - PLEASE INSTALL DEPENDENCIES")
        print("\nTo install dependencies, run:")
        print("  pip install -r requirements.txt")
    
    print("=" * 60)
    print()
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
