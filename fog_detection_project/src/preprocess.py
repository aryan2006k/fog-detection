"""
Image Preprocessing and Enhancement Pipeline
Handles frame extraction, preprocessing, and quality improvement
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance
import os


class ImagePreprocessor:
    """Handle image preprocessing and enhancement"""
    
    def __init__(self, image_size=224, normalize=True):
        """
        Initialize preprocessor
        
        Args:
            image_size: Target image size (default: 224)
            normalize: Whether to normalize images (default: True)
        """
        self.image_size = image_size
        self.normalize = normalize
    
    def preprocess(self, image):
        """
        Preprocess a single image
        
        Args:
            image: Input image (numpy array or PIL Image)
            
        Returns:
            Preprocessed image as numpy array
        """
        # Convert PIL Image to numpy if needed
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Ensure BGR format (OpenCV format)
        if len(image.shape) == 2:  # Grayscale
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:  # RGBA
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        
        # Resize to target size
        image = cv2.resize(image, (self.image_size, self.image_size), 
                         interpolation=cv2.INTER_LINEAR)
        
        # Normalize to [0, 1]
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        
        return image
    
    def enhance_contrast(self, image):
        """
        Enhance image contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            Enhanced image
        """
        if image.dtype == np.float32 and image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        # Convert to LAB color space for better contrast enhancement
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge channels and convert back
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return enhanced.astype(np.float32) / 255.0 if enhanced.max() > 1.0 else enhanced
    
    def enhance_sharpness(self, image):
        """
        Enhance image sharpness using unsharp masking
        
        Args:
            image: Input image (numpy array)
            
        Returns:
            Sharpened image
        """
        if image.dtype == np.float32 and image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        # Apply Gaussian blur
        gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
        
        # Unsharp mask
        sharpened = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)
        
        return sharpened.astype(np.float32) / 255.0 if sharpened.max() > 1.0 else sharpened
    
    def remove_noise(self, image, method='bilateral'):
        """
        Remove noise from image
        
        Args:
            image: Input image (numpy array)
            method: Denoising method ('bilateral', 'morphological', 'gaussian')
            
        Returns:
            Denoised image
        """
        if image.dtype == np.float32 and image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        if method == 'bilateral':
            denoised = cv2.bilateralFilter(image, 9, 75, 75)
        elif method == 'morphological':
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            denoised = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        else:  # gaussian
            denoised = cv2.GaussianBlur(image, (5, 5), 0)
        
        return denoised.astype(np.float32) / 255.0 if denoised.max() > 1.0 else denoised


class VideoPreprocessor:
    """Handle video processing - frame extraction and preprocessing"""
    
    def __init__(self, image_size=224):
        """
        Initialize video preprocessor
        
        Args:
            image_size: Target frame size (default: 224)
        """
        self.image_size = image_size
        self.preprocessor = ImagePreprocessor(image_size=image_size)
    
    def extract_frames(self, video_path, output_dir=None, frame_skip=1, max_frames=None):
        """
        Extract frames from video file
        
        Args:
            video_path: Path to video file
            output_dir: Directory to save extracted frames (optional)
            frame_skip: Extract every Nth frame (default: 1)
            max_frames: Maximum number of frames to extract (default: None)
            
        Returns:
            List of extracted frames as numpy arrays
        """
        if not os.path.exists(video_path):
            raise ValueError(f"Video file not found: {video_path}")
        
        # Open video file
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        
        frames = []
        frame_count = 0
        extracted_count = 0
        
        print(f"Extracting frames from: {video_path}")
        
        # Create output directory if specified
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Extract every frame_skip-th frame
            if frame_count % frame_skip == 0:
                # Preprocess frame
                processed_frame = self.preprocessor.preprocess(frame)
                frames.append(processed_frame)
                
                # Save frame if output directory is specified
                if output_dir:
                    output_path = os.path.join(output_dir, f"frame_{extracted_count:06d}.jpg")
                    cv2.imwrite(output_path, (processed_frame * 255).astype(np.uint8))
                
                extracted_count += 1
                
                # Check if max frames reached
                if max_frames and extracted_count >= max_frames:
                    break
            
            frame_count += 1
            
            # Print progress
            if extracted_count % 100 == 0:
                print(f"Extracted {extracted_count} frames")
        
        cap.release()
        
        print(f"Total frames extracted: {extracted_count}")
        return frames
    
    def get_video_info(self, video_path):
        """
        Get information about video file
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary containing video properties
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        
        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        }
        
        cap.release()
        
        return info


def preprocess_image_file(image_path, image_size=224):
    """
    Preprocess a single image file
    
    Args:
        image_path: Path to image file
        image_size: Target image size (default: 224)
        
    Returns:
        Preprocessed image as numpy array
    """
    image = cv2.imread(image_path)
    
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    preprocessor = ImagePreprocessor(image_size=image_size)
    return preprocessor.preprocess(image)


def batch_preprocess_images(image_dir, output_dir=None, image_size=224, 
                           enhance_contrast=True):
    """
    Preprocess all images in a directory
    
    Args:
        image_dir: Directory containing images
        output_dir: Directory to save preprocessed images (optional)
        image_size: Target image size (default: 224)
        enhance_contrast: Whether to enhance contrast (default: True)
        
    Returns:
        List of preprocessed images
    """
    if not os.path.exists(image_dir):
        raise ValueError(f"Directory not found: {image_dir}")
    
    preprocessor = ImagePreprocessor(image_size=image_size)
    images = []
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # Get all image files
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    image_files = [f for f in os.listdir(image_dir) 
                  if f.lower().endswith(image_extensions)]
    
    print(f"Processing {len(image_files)} images from {image_dir}")
    
    for idx, image_file in enumerate(image_files):
        image_path = os.path.join(image_dir, image_file)
        
        try:
            image = cv2.imread(image_path)
            
            if image is None:
                print(f"Failed to load: {image_file}")
                continue
            
            # Preprocess
            processed = preprocessor.preprocess(image)
            
            # Enhance contrast if requested
            if enhance_contrast:
                processed = preprocessor.enhance_contrast(processed)
            
            images.append(processed)
            
            # Save if output directory specified
            if output_dir:
                output_path = os.path.join(output_dir, image_file)
                cv2.imwrite(output_path, (processed * 255).astype(np.uint8))
            
            if (idx + 1) % 50 == 0:
                print(f"Processed {idx + 1}/{len(image_files)} images")
        
        except Exception as e:
            print(f"Error processing {image_file}: {e}")
    
    print(f"Total images processed: {len(images)}")
    return images
