"""
Image Inference Script
Run fog detection on single images
"""

import os
import torch
import cv2
import argparse
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from .model import FogDetectionModel, MobileNetFogDetectionModel
from .preprocess import ImagePreprocessor
from .utils import (
    get_device, load_model, get_fog_level_from_density, 
    get_fog_level_label, visualize_predictions
)


class FogDetector:
    """Fog detection inference class"""
    
    CLASS_NAMES = ['no_fog', 'low_fog', 'medium_fog', 'high_fog']
    
    def __init__(self, model_path, model_name='resnet18', device=None):
        """
        Initialize fog detector
        
        Args:
            model_path: Path to trained model
            model_name: Model architecture ('resnet18' or 'mobilenetv2')
            device: Device to use (default: GPU if available, else CPU)
        """
        # Get device
        if device is None:
            device = get_device(prefer_gpu=True)
        
        self.device = device
        self.model_name = model_name
        
        # Create model
        if model_name == 'resnet18':
            self.model = FogDetectionModel(num_classes=4, pretrained=False)
        elif model_name == 'mobilenetv2':
            self.model = MobileNetFogDetectionModel(num_classes=4, pretrained=False)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Load model weights
        _, _ = load_model(self.model, model_path, self.device)
        self.model.eval()
        
        # Preprocessor
        self.preprocessor = ImagePreprocessor(image_size=224)
    
    def predict_image(self, image_path):
        """
        Predict fog level for single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with predictions
        """
        # Load and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Store original image
        original_image = image.copy()
        
        # Preprocess
        image_processed = self.preprocessor.preprocess(image)
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image_processed).unsqueeze(0).float()
        image_tensor = image_tensor.permute(0, 3, 1, 2).to(self.device)  # NHWC -> NCHW
        
        # Inference
        with torch.no_grad():
            class_logits, density_pred = self.model(image_tensor)
        
        # Get predictions
        class_probs = torch.softmax(class_logits, dim=1)
        class_pred = torch.argmax(class_probs, dim=1).item()
        class_confidence = class_probs[0, class_pred].item()
        
        density_score = density_pred.item()
        fog_level, fog_class = get_fog_level_from_density(density_score)
        
        results = {
            'image_path': image_path,
            'class_prediction': self.CLASS_NAMES[class_pred],
            'class_confidence': class_confidence,
            'density_score': density_score,
            'fog_level': fog_level,
            'fog_class': fog_class,
            'all_class_probs': {
                self.CLASS_NAMES[i]: float(class_probs[0, i].item())
                for i in range(len(self.CLASS_NAMES))
            },
            'original_image': original_image,
            'processed_image': image_processed
        }
        
        return results
    
    def predict_batch(self, image_dir, image_pattern='*.jpg'):
        """
        Predict fog level for batch of images
        
        Args:
            image_dir: Directory containing images
            image_pattern: Pattern for image files (default: '*.jpg')
            
        Returns:
            List of prediction results
        """
        import glob
        
        image_paths = glob.glob(os.path.join(image_dir, image_pattern))
        results = []
        
        print(f"Processing {len(image_paths)} images...")
        
        for i, image_path in enumerate(image_paths):
            try:
                result = self.predict_image(image_path)
                results.append(result)
                
                if (i + 1) % 10 == 0:
                    print(f"Processed {i + 1}/{len(image_paths)} images")
            
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
        
        return results


def visualize_prediction(result, save_path=None):
    """
    Visualize prediction with overlays
    
    Args:
        result: Prediction result dictionary
        save_path: Path to save visualization (optional)
    """
    image = result['original_image'].copy()
    class_pred = result['class_prediction']
    density_score = result['density_score']
    class_confidence = result['class_confidence']
    
    # Add text overlays
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    thickness = 2
    color = (0, 255, 0)
    
    # Background rectangles for readability
    y_offset = 40
    texts = [
        f"Fog Level: {class_pred.replace('_', ' ').title()}",
        f"Density: {density_score:.3f}",
        f"Confidence: {class_confidence:.3f}"
    ]
    
    for text in texts:
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        cv2.rectangle(image, (10, y_offset - text_size[1] - 10),
                     (20 + text_size[0], y_offset + 5), (0, 0, 0), -1)
        cv2.putText(image, text, (15, y_offset), font, font_scale, color, thickness)
        y_offset += 50
    
    # Display class probabilities
    y_offset += 20
    cv2.putText(image, "Class Probabilities:", (15, y_offset), 
               font, 1.0, color, thickness)
    y_offset += 40
    
    for class_name, prob in result['all_class_probs'].items():
        text = f"{class_name.replace('_', ' ').title()}: {prob:.3f}"
        cv2.putText(image, text, (15, y_offset), font, 0.8, color, 1)
        y_offset += 30
    
    # Save if path provided
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        cv2.imwrite(save_path, image)
        print(f"Saved visualization to {save_path}")
    
    return image


def main():
    """Main inference function"""
    
    parser = argparse.ArgumentParser(description='Run fog detection on images')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--image_path', type=str,
                       help='Path to single image')
    parser.add_argument('--image_dir', type=str,
                       help='Directory containing images')
    parser.add_argument('--model_name', type=str, default='resnet18',
                       choices=['resnet18', 'mobilenetv2'],
                       help='Model architecture')
    parser.add_argument('--output_dir', type=str, default='./predictions',
                       help='Directory to save visualizations')
    
    args = parser.parse_args()
    
    # Get device
    device = get_device(prefer_gpu=True)
    
    # Create detector
    detector = FogDetector(args.model_path, args.model_name, device)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Run inference
    if args.image_path:
        # Single image
        print(f"Processing image: {args.image_path}")
        result = detector.predict_image(args.image_path)
        
        # Print results
        print("\nPrediction Results:")
        print(f"  Class: {result['class_prediction']}")
        print(f"  Confidence: {result['class_confidence']:.4f}")
        print(f"  Density: {result['density_score']:.4f}")
        print(f"  Fog Level: {result['fog_level']}")
        print("\nClass Probabilities:")
        for class_name, prob in result['all_class_probs'].items():
            print(f"  {class_name}: {prob:.4f}")
        
        # Visualize
        image_viz = visualize_prediction(result)
        save_path = os.path.join(args.output_dir, 'prediction_viz.jpg')
        cv2.imwrite(save_path, image_viz)
        print(f"\nVisualization saved to {save_path}")
    
    elif args.image_dir:
        # Batch images
        results = detector.predict_batch(args.image_dir)
        
        # Print summary
        print(f"\n\nBatch Processing Summary:")
        print(f"Total images: {len(results)}")
        
        # Count predictions
        class_counts = {}
        for result in results:
            class_name = result['class_prediction']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        print("\nPrediction Distribution:")
        for class_name, count in class_counts.items():
            print(f"  {class_name}: {count}")
        
        # Save visualizations
        for i, result in enumerate(results):
            image_path = result['image_path']
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            save_path = os.path.join(args.output_dir, f'{image_name}_pred.jpg')
            visualize_prediction(result, save_path)
        
        print(f"\nVisualizations saved to {args.output_dir}")
    
    else:
        print("Please provide either --image_path or --image_dir")


if __name__ == '__main__':
    main()
