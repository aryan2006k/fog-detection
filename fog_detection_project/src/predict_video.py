"""
Video Inference Script
Run fog detection on video files and save output
"""

import os
import torch
import cv2
import argparse
import numpy as np
from tqdm import tqdm

from .model import FogDetectionModel, MobileNetFogDetectionModel
from .preprocess import ImagePreprocessor
from .utils import (
    get_device, load_model, get_fog_level_from_density, 
    get_fog_level_label
)


class VideoFogDetector:
    """Fog detection for video files"""
    
    CLASS_NAMES = ['no_fog', 'low_fog', 'medium_fog', 'high_fog']
    
    def __init__(self, model_path, model_name='resnet18', device=None):
        """
        Initialize video fog detector
        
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
    
    def predict_frame(self, frame):
        """
        Predict fog level for single frame
        
        Args:
            frame: Input frame (numpy array)
            
        Returns:
            class_pred, class_confidence, density_score
        """
        # Preprocess frame
        frame_processed = self.preprocessor.preprocess(frame)
        
        # Convert to tensor
        frame_tensor = torch.from_numpy(frame_processed).unsqueeze(0).float()
        frame_tensor = frame_tensor.permute(0, 3, 1, 2).to(self.device)  # NHWC -> NCHW
        
        # Inference
        with torch.no_grad():
            class_logits, density_pred = self.model(frame_tensor)
        
        # Get predictions
        class_probs = torch.softmax(class_logits, dim=1)
        class_pred = torch.argmax(class_probs, dim=1).item()
        class_confidence = class_probs[0, class_pred].item()
        density_score = density_pred.item()
        
        return class_pred, class_confidence, density_score
    
    def process_video(self, video_path, output_path, frame_skip=1, 
                     display_confidence=True, display_density=True):
        """
        Process video file with fog detection
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video
            frame_skip: Process every Nth frame (default: 1)
            display_confidence: Show confidence on frame (default: True)
            display_density: Show density on frame (default: True)
            
        Returns:
            Statistics about processed video
        """
        # Open video file
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            raise ValueError(f"Failed to create output video: {output_path}")
        
        print(f"Processing video: {video_path}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Total frames: {total_frames}")
        
        # Statistics
        predictions_list = []
        frame_count = 0
        processed_count = 0
        
        # Progress bar
        pbar = tqdm(total=total_frames, desc='Processing frames')
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            frame_count += 1
            
            # Process every frame_skip-th frame
            if frame_count % frame_skip == 0:
                try:
                    # Get predictions
                    class_pred, class_confidence, density_score = self.predict_frame(frame)
                    fog_level, _ = get_fog_level_from_density(density_score)
                    
                    # Store predictions
                    predictions_list.append({
                        'frame': frame_count,
                        'class': class_pred,
                        'confidence': class_confidence,
                        'density': density_score,
                        'fog_level': fog_level
                    })
                    
                    processed_count += 1
                
                except Exception as e:
                    print(f"Error processing frame {frame_count}: {e}")
                    class_pred = 0
                    class_confidence = 0.0
                    density_score = 0.0
                    fog_level = 'Unknown'
            else:
                # Use last prediction for skipped frames
                if predictions_list:
                    last_pred = predictions_list[-1]
                    class_pred = last_pred['class']
                    class_confidence = last_pred['confidence']
                    density_score = last_pred['density']
                    fog_level = last_pred['fog_level']
                else:
                    class_pred = 0
                    class_confidence = 0.0
                    density_score = 0.0
                    fog_level = 'Unknown'
            
            # Prepare display frame
            display_frame = frame.copy()
            
            # Draw fog level and other info
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.0
            thickness = 2
            color = (0, 255, 0)  # Green
            
            y_offset = 40
            
            # Fog level
            text = f"Fog Level: {fog_level}"
            cv2.putText(display_frame, text, (15, y_offset), font, font_scale, color, thickness)
            y_offset += 45
            
            # Density
            if display_density:
                text = f"Density: {density_score:.3f}"
                cv2.putText(display_frame, text, (15, y_offset), font, font_scale, color, thickness)
                y_offset += 45
            
            # Confidence
            if display_confidence:
                text = f"Confidence: {class_confidence:.3f}"
                cv2.putText(display_frame, text, (15, y_offset), font, font_scale, color, thickness)
                y_offset += 45
            
            # Frame number
            text = f"Frame: {frame_count}/{total_frames}"
            cv2.putText(display_frame, text, (15, y_offset), font, 0.8, (255, 255, 255), 1)
            
            # Write frame
            out.write(display_frame)
            
            # Update progress bar
            pbar.update(1)
        
        pbar.close()
        
        # Release resources
        cap.release()
        out.release()
        
        # Calculate statistics
        statistics = {
            'total_frames': total_frames,
            'processed_frames': processed_count,
            'input_path': video_path,
            'output_path': output_path,
            'predictions': predictions_list
        }
        
        # Add class distribution
        class_counts = {}
        for pred in predictions_list:
            class_name = self.CLASS_NAMES[pred['class']]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        statistics['class_distribution'] = class_counts
        
        # Average metrics
        if predictions_list:
            avg_confidence = np.mean([p['confidence'] for p in predictions_list])
            avg_density = np.mean([p['density'] for p in predictions_list])
            statistics['avg_confidence'] = avg_confidence
            statistics['avg_density'] = avg_density
        
        print(f"\nVideo processing completed!")
        print(f"Output saved to: {output_path}")
        
        return statistics
    
    def print_statistics(self, statistics):
        """Print processing statistics"""
        print("\n" + "="*50)
        print("VIDEO PROCESSING STATISTICS")
        print("="*50)
        print(f"Total Frames: {statistics['total_frames']}")
        print(f"Processed Frames: {statistics['processed_frames']}")
        
        if 'avg_confidence' in statistics:
            print(f"Average Confidence: {statistics['avg_confidence']:.4f}")
        if 'avg_density' in statistics:
            print(f"Average Density: {statistics['avg_density']:.4f}")
        
        print("\nClass Distribution:")
        for class_name, count in statistics['class_distribution'].items():
            percentage = 100 * count / statistics['processed_frames']
            print(f"  {class_name}: {count} ({percentage:.1f}%)")
        print("="*50)


def main():
    """Main video processing function"""
    
    parser = argparse.ArgumentParser(description='Run fog detection on video file')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--video_path', type=str, required=True,
                       help='Path to input video')
    parser.add_argument('--output_path', type=str, required=True,
                       help='Path to save output video')
    parser.add_argument('--model_name', type=str, default='resnet18',
                       choices=['resnet18', 'mobilenetv2'],
                       help='Model architecture')
    parser.add_argument('--frame_skip', type=int, default=1,
                       help='Process every Nth frame')
    
    args = parser.parse_args()
    
    # Get device
    device = get_device(prefer_gpu=True)
    
    # Create detector
    detector = VideoFogDetector(args.model_path, args.model_name, device)
    
    # Process video
    statistics = detector.process_video(
        args.video_path,
        args.output_path,
        frame_skip=args.frame_skip
    )
    
    # Print statistics
    detector.print_statistics(statistics)


if __name__ == '__main__':
    main()
