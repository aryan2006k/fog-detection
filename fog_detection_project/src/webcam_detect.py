"""
Real-Time Webcam Fog Detection
Live fog detection using webcam with real-time inference
"""

import torch
import cv2
import argparse
import numpy as np
from collections import deque
import time

from .model import FogDetectionModel, MobileNetFogDetectionModel
from .preprocess import ImagePreprocessor
from .utils import get_device, load_model, get_fog_level_from_density


class WebcamFogDetector:
    """Real-time webcam fog detection"""
    
    CLASS_NAMES = ['no_fog', 'low_fog', 'medium_fog', 'high_fog']
    CLASS_COLORS = {
        'no_fog': (0, 255, 0),        # Green
        'low_fog': (0, 255, 255),     # Yellow
        'medium_fog': (0, 165, 255),  # Orange
        'high_fog': (0, 0, 255)       # Red
    }
    
    def __init__(self, model_path, model_name='resnet18', device=None, 
                 smoothing_window=5):
        """
        Initialize webcam detector
        
        Args:
            model_path: Path to trained model
            model_name: Model architecture ('resnet18' or 'mobilenetv2')
            device: Device to use (default: GPU if available, else CPU)
            smoothing_window: Number of frames for smoothing predictions (default: 5)
        """
        # Get device
        if device is None:
            device = get_device(prefer_gpu=True)
        
        self.device = device
        self.model_name = model_name
        self.smoothing_window = smoothing_window
        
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
        
        # Prediction smoothing
        self.density_history = deque(maxlen=smoothing_window)
        self.class_history = deque(maxlen=smoothing_window)
        self.confidence_history = deque(maxlen=smoothing_window)
        
        # Performance metrics
        self.fps_history = deque(maxlen=30)
        self.frame_times = deque(maxlen=30)
    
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
    
    def smooth_predictions(self, class_pred, class_confidence, density_score):
        """
        Smooth predictions using historical data
        
        Args:
            class_pred: Current class prediction
            class_confidence: Current confidence
            density_score: Current density score
            
        Returns:
            Smoothed predictions
        """
        self.class_history.append(class_pred)
        self.confidence_history.append(class_confidence)
        self.density_history.append(density_score)
        
        # Smooth by averaging
        smoothed_class = int(np.round(np.mean(self.class_history)))
        smoothed_confidence = np.mean(self.confidence_history)
        smoothed_density = np.mean(self.density_history)
        
        return smoothed_class, smoothed_confidence, smoothed_density
    
    def calculate_fps(self, frame_time):
        """Calculate FPS"""
        self.frame_times.append(frame_time)
        if len(self.frame_times) >= 2:
            avg_time = np.mean(list(self.frame_times)[:-1])
            fps = 1.0 / avg_time if avg_time > 0 else 0
            return fps
        return 0
    
    def run_webcam(self, camera_id=0, display_fps=True, display_confidence=True, 
                  display_density=True, enable_smoothing=True, save_video=None):
        """
        Run real-time fog detection on webcam
        
        Args:
            camera_id: Camera ID (default: 0)
            display_fps: Show FPS on frame (default: True)
            display_confidence: Show confidence (default: True)
            display_density: Show density (default: True)
            enable_smoothing: Smooth predictions (default: True)
            save_video: Path to save video (optional)
        """
        # Open webcam
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            raise ValueError(f"Failed to open camera: {camera_id}")
        
        # Get camera properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Camera opened: {width}x{height} @ {fps} FPS")
        
        # Video writer if save path provided
        out = None
        if save_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(save_video, fourcc, fps, (width, height))
            print(f"Video will be saved to: {save_video}")
        
        frame_count = 0
        start_time = time.time()
        
        print("\nRunning real-time fog detection (Press 'q' to quit, 's' to save frame)\n")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Failed to grab frame")
                break
            
            frame_count += 1
            frame_start = time.time()
            
            try:
                # Get predictions
                class_pred, class_confidence, density_score = self.predict_frame(frame)
                
                # Smooth if enabled
                if enable_smoothing:
                    class_pred, class_confidence, density_score = self.smooth_predictions(
                        class_pred, class_confidence, density_score
                    )
                
                # Get fog level
                fog_level, _ = get_fog_level_from_density(density_score)
                class_name = self.CLASS_NAMES[class_pred]
                
            except Exception as e:
                print(f"Error in inference: {e}")
                class_name = 'Unknown'
                fog_level = 'Unknown'
                class_confidence = 0.0
                density_score = 0.0
            
            # Prepare display frame
            display_frame = frame.copy()
            
            # Get color based on fog level
            color = self.CLASS_COLORS.get(class_name, (255, 255, 255))
            
            # Draw information
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.0
            thickness = 2
            
            y_offset = 40
            
            # Fog level (large text)
            text = f"Fog: {fog_level}"
            cv2.putText(display_frame, text, (15, y_offset), font, 1.5, color, thickness + 1)
            y_offset += 60
            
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
            
            # FPS
            if display_fps:
                frame_end = time.time()
                frame_time = frame_end - frame_start
                current_fps = self.calculate_fps(frame_time)
                text = f"FPS: {current_fps:.1f}"
                cv2.putText(display_frame, text, (15, y_offset), font, font_scale, 
                           (0, 255, 0), thickness)
            
            # Frame counter
            elapsed = time.time() - start_time
            text = f"Frame: {frame_count} ({elapsed:.1f}s)"
            cv2.putText(display_frame, text, (15, height - 20), font, 0.7, (255, 255, 255), 1)
            
            # Draw status bar
            bar_height = 20
            bar_width = int(width * density_score)
            cv2.rectangle(display_frame, (0, height - bar_height), 
                         (bar_width, height), color, -1)
            
            # Save frame if video writer is active
            if out:
                out.write(display_frame)
            
            # Display frame
            cv2.imshow('Fog Detection - Webcam', display_frame)
            
            # Key handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord('s'):
                filename = f'fog_detection_frame_{frame_count}.jpg'
                cv2.imwrite(filename, display_frame)
                print(f"Frame saved: {filename}")
        
        # Clean up
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        # Print summary
        print(f"\nWebcam session completed!")
        print(f"Total frames: {frame_count}")
        print(f"Duration: {elapsed:.1f}s")
        print(f"Average FPS: {frame_count / elapsed:.1f}")


def main():
    """Main webcam detection function"""
    
    parser = argparse.ArgumentParser(description='Real-time fog detection using webcam')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--model_name', type=str, default='resnet18',
                       choices=['resnet18', 'mobilenetv2'],
                       help='Model architecture')
    parser.add_argument('--camera_id', type=int, default=0,
                       help='Camera ID (default: 0)')
    parser.add_argument('--save_video', type=str, default=None,
                       help='Path to save output video')
    parser.add_argument('--no_smoothing', action='store_true',
                       help='Disable prediction smoothing')
    parser.add_argument('--smoothing_window', type=int, default=5,
                       help='Smoothing window size (default: 5)')
    
    args = parser.parse_args()
    
    # Get device
    device = get_device(prefer_gpu=True)
    
    # Create detector
    detector = WebcamFogDetector(
        args.model_path,
        args.model_name,
        device,
        smoothing_window=args.smoothing_window
    )
    
    # Run webcam
    detector.run_webcam(
        camera_id=args.camera_id,
        display_fps=True,
        display_confidence=True,
        display_density=True,
        enable_smoothing=not args.no_smoothing,
        save_video=args.save_video
    )


if __name__ == '__main__':
    main()
