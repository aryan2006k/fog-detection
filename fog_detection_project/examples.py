"""
Example Usage of Fog Detection Project
Demonstrates how to use the modules programmatically
"""

import torch
import cv2
import numpy as np
from pathlib import Path

# Import project modules
from src.model import FogDetectionModel
from src.dataset import get_dataloaders, get_transforms
from src.preprocess import ImagePreprocessor, VideoPreprocessor
from src.utils import get_device, load_model, get_fog_level_from_density
from src.predict_image import FogDetector
from src.predict_video import VideoFogDetector
from src.webcam_detect import WebcamFogDetector


def example_1_load_model():
    """Example 1: Load trained model"""
    print("="*60)
    print("Example 1: Loading Trained Model")
    print("="*60)
    
    device = get_device(prefer_gpu=True)
    model_path = './models/fog_model.pth'
    
    # Create model
    model = FogDetectionModel(num_classes=4, pretrained=False)
    
    # Load weights
    epoch, loss = load_model(model, model_path, device)
    
    print(f"✓ Model loaded from epoch {epoch}")
    print(f"✓ Validation loss: {loss:.4f}")
    print()


def example_2_preprocess_image():
    """Example 2: Preprocess a single image"""
    print("="*60)
    print("Example 2: Image Preprocessing")
    print("="*60)
    
    # Create preprocessor
    preprocessor = ImagePreprocessor(image_size=224)
    
    # Load image
    image_path = './dataset/test/no_fog/sample.jpg'
    image = cv2.imread(image_path)
    
    if image is not None:
        # Preprocess
        processed = preprocessor.preprocess(image)
        print(f"✓ Original shape: {image.shape}")
        print(f"✓ Processed shape: {processed.shape}")
        print(f"✓ Value range: [{processed.min():.3f}, {processed.max():.3f}]")
        
        # Enhance
        enhanced = preprocessor.enhance_contrast(processed)
        print(f"✓ Contrast enhanced")
    else:
        print("✗ Image not found")
    print()


def example_3_load_dataset():
    """Example 3: Load dataset and create dataloaders"""
    print("="*60)
    print("Example 3: Loading Dataset")
    print("="*60)
    
    dataset_root = './dataset'
    
    try:
        train_loader, val_loader, test_loader = get_dataloaders(
            dataset_root,
            batch_size=32,
            num_workers=0,
            image_size=224
        )
        
        print(f"✓ Train loader: {len(train_loader)} batches")
        print(f"✓ Val loader: {len(val_loader)} batches")
        print(f"✓ Test loader: {len(test_loader)} batches")
        
        # Get one batch
        images, labels, densities = next(iter(train_loader))
        print(f"✓ Batch shapes:")
        print(f"  - Images: {images.shape}")
        print(f"  - Labels: {labels.shape}")
        print(f"  - Densities: {densities.shape}")
        
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
    print()


def example_4_image_inference():
    """Example 4: Run inference on single image"""
    print("="*60)
    print("Example 4: Image Inference")
    print("="*60)
    
    try:
        device = get_device(prefer_gpu=True)
        model_path = './models/fog_model.pth'
        
        # Create detector
        detector = FogDetector(model_path, model_name='resnet18', device=device)
        
        # Predict on image
        image_path = './dataset/test/no_fog/sample.jpg'
        result = detector.predict_image(image_path)
        
        print(f"✓ Image: {result['image_path']}")
        print(f"✓ Predicted class: {result['class_prediction']}")
        print(f"✓ Confidence: {result['class_confidence']:.4f}")
        print(f"✓ Density score: {result['density_score']:.4f}")
        print(f"✓ Fog level: {result['fog_level']}")
        
        print("\nClass probabilities:")
        for class_name, prob in result['all_class_probs'].items():
            print(f"  - {class_name}: {prob:.4f}")
        
    except Exception as e:
        print(f"✗ Error: {e}")
    print()


def example_5_batch_inference():
    """Example 5: Batch image inference"""
    print("="*60)
    print("Example 5: Batch Image Inference")
    print("="*60)
    
    try:
        device = get_device(prefer_gpu=True)
        model_path = './models/fog_model.pth'
        image_dir = './dataset/test'
        
        # Create detector
        detector = FogDetector(model_path, model_name='resnet18', device=device)
        
        # Process batch
        results = detector.predict_batch(image_dir, image_pattern='**/*.jpg')
        
        print(f"✓ Processed {len(results)} images")
        
        # Statistics
        class_counts = {}
        for result in results:
            class_name = result['class_prediction']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        print("\nClass distribution:")
        for class_name, count in class_counts.items():
            print(f"  - {class_name}: {count}")
        
    except Exception as e:
        print(f"✗ Error: {e}")
    print()


def example_6_video_inference():
    """Example 6: Process video with fog detection"""
    print("="*60)
    print("Example 6: Video Inference")
    print("="*60)
    
    try:
        device = get_device(prefer_gpu=True)
        model_path = './models/fog_model.pth'
        video_path = './sample_video.mp4'
        output_path = './output_video.mp4'
        
        # Create detector
        detector = VideoFogDetector(model_path, model_name='resnet18', device=device)
        
        # Process video
        stats = detector.process_video(video_path, output_path, frame_skip=1)
        
        print(f"✓ Processed {stats['processed_frames']} frames")
        print(f"✓ Output saved to: {stats['output_path']}")
        
        if 'class_distribution' in stats:
            print("\nClass distribution:")
            for class_name, count in stats['class_distribution'].items():
                print(f"  - {class_name}: {count}")
        
        if 'avg_density' in stats:
            print(f"\nAverage metrics:")
            print(f"  - Avg density: {stats['avg_density']:.4f}")
            print(f"  - Avg confidence: {stats['avg_confidence']:.4f}")
        
    except Exception as e:
        print(f"✗ Error: {e}")
    print()


def example_7_webcam_detection():
    """Example 7: Real-time webcam detection"""
    print("="*60)
    print("Example 7: Real-time Webcam Detection")
    print("="*60)
    
    try:
        device = get_device(prefer_gpu=True)
        model_path = './models/fog_model.pth'
        
        # Create detector
        detector = WebcamFogDetector(
            model_path,
            model_name='resnet18',
            device=device,
            smoothing_window=5
        )
        
        print("✓ Detector initialized")
        print("Starting webcam (Press 'q' to quit)...")
        print()
        
        # Run webcam
        detector.run_webcam(
            camera_id=0,
            display_fps=True,
            display_confidence=True,
            display_density=True,
            enable_smoothing=True,
            save_video=None
        )
        
    except Exception as e:
        print(f"✗ Error: {e}")
    print()


def example_8_programmatic_inference():
    """Example 8: Programmatic inference without argparse"""
    print("="*60)
    print("Example 8: Programmatic Model Inference")
    print("="*60)
    
    try:
        device = get_device(prefer_gpu=True)
        
        # Create and load model
        model = FogDetectionModel(num_classes=4, pretrained=False)
        load_model(model, './models/fog_model.pth', device)
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(1, 3, 224, 224).to(device)
        
        # Forward pass
        with torch.no_grad():
            class_logits, density_pred = model(dummy_input)
        
        # Get predictions
        class_probs = torch.softmax(class_logits, dim=1)
        class_pred = torch.argmax(class_probs, dim=1).item()
        confidence = class_probs[0, class_pred].item()
        density = density_pred.item()
        
        fog_level, _ = get_fog_level_from_density(density)
        
        print(f"✓ Model output:")
        print(f"  - Class: {['no_fog', 'low_fog', 'medium_fog', 'high_fog'][class_pred]}")
        print(f"  - Confidence: {confidence:.4f}")
        print(f"  - Density: {density:.4f}")
        print(f"  - Fog level: {fog_level}")
        
    except Exception as e:
        print(f"✗ Error: {e}")
    print()


def example_9_extract_video_frames():
    """Example 9: Extract frames from video"""
    print("="*60)
    print("Example 9: Extract Video Frames")
    print("="*60)
    
    try:
        video_prep = VideoPreprocessor(image_size=224)
        video_path = './sample_video.mp4'
        output_dir = './extracted_frames'
        
        # Get video info
        info = video_prep.get_video_info(video_path)
        print(f"✓ Video info:")
        print(f"  - FPS: {info['fps']}")
        print(f"  - Duration: {info['duration']:.2f}s")
        print(f"  - Resolution: {info['width']}x{info['height']}")
        print(f"  - Total frames: {info['frame_count']}")
        
        # Extract frames
        frames = video_prep.extract_frames(
            video_path,
            output_dir=output_dir,
            frame_skip=5,
            max_frames=100
        )
        
        print(f"✓ Extracted {len(frames)} frames")
        
    except Exception as e:
        print(f"✗ Error: {e}")
    print()


def example_10_custom_model_evaluation():
    """Example 10: Custom model evaluation"""
    print("="*60)
    print("Example 10: Model Evaluation")
    print("="*60)
    
    try:
        device = get_device(prefer_gpu=True)
        
        # Load model
        model = FogDetectionModel(num_classes=4, pretrained=False)
        load_model(model, './models/fog_model.pth', device)
        model.eval()
        
        # Load test data
        _, _, test_loader = get_dataloaders('./dataset', batch_size=32, num_workers=0)
        
        # Evaluate
        total_correct = 0
        total_samples = 0
        total_reg_error = 0
        
        with torch.no_grad():
            for batch_idx, (images, labels, densities) in enumerate(test_loader):
                images = images.to(device)
                labels = labels.to(device)
                densities = densities.to(device)
                
                # Forward pass
                class_logits, density_pred = model(images)
                
                # Classification accuracy
                _, predicted = torch.max(class_logits, 1)
                total_correct += (predicted == labels).sum().item()
                total_samples += labels.size(0)
                
                # Regression error
                reg_error = torch.abs(density_pred.squeeze() - densities).mean().item()
                total_reg_error += reg_error
                
                if batch_idx == 0:
                    print(f"✓ Processing batches: ", end="", flush=True)
                if (batch_idx + 1) % 5 == 0:
                    print(f"{batch_idx + 1} ", end="", flush=True)
        
        accuracy = 100 * total_correct / total_samples
        avg_reg_error = total_reg_error / len(test_loader)
        
        print(f"\n\n✓ Test Results:")
        print(f"  - Accuracy: {accuracy:.2f}%")
        print(f"  - Avg Regression Error: {avg_reg_error:.4f}")
        
    except Exception as e:
        print(f"✗ Error: {e}")
    print()


def main():
    """Run all examples"""
    print("\n")
    print("█" * 60)
    print("  FOG DETECTION PROJECT - USAGE EXAMPLES")
    print("█" * 60)
    print("\n")
    
    # Note: Some examples require trained model and dataset
    # Modify paths and conditions as needed
    
    print("Note: Some examples require pre-trained model and dataset")
    print("Make sure you have trained the model first using: python src/train.py\n")
    
    # Run examples
    example_1_load_model()
    example_2_preprocess_image()
    example_3_load_dataset()
    # example_4_image_inference()  # Requires model and images
    # example_5_batch_inference()  # Requires model and images
    # example_6_video_inference()  # Requires model and video
    # example_7_webcam_detection()  # Requires model and webcam
    example_8_programmatic_inference()
    # example_9_extract_video_frames()  # Requires video
    # example_10_custom_model_evaluation()  # Requires model and dataset
    
    print("\n" + "█" * 60)
    print("Examples completed! See output above.")
    print("█" * 60 + "\n")
    
    print("To run the commented examples, ensure you have:")
    print("  1. Trained model at ./models/fog_model.pth")
    print("  2. Dataset in ./dataset with proper structure")
    print("  3. Test video at ./sample_video.mp4")
    print("  4. Available webcam (for real-time detection)")


if __name__ == '__main__':
    main()
