# Fog Detection and Fog Density Estimation Project

A complete, production-quality end-to-end machine learning project for detecting fog and estimating fog density from videos and webcam streams using deep learning, OpenCV, and PyTorch.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Dataset Setup](#dataset-setup)
- [Training](#training)
- [Inference](#inference)
  - [Image Inference](#image-inference)
  - [Video Inference](#video-inference)
  - [Real-time Webcam Detection](#real-time-webcam-detection)
- [Model Architecture](#model-architecture)
- [API Reference](#api-reference)
- [Performance](#performance)
- [Troubleshooting](#troubleshooting)

## 🎯 Overview

This project implements a comprehensive fog detection and density estimation system using:
- **Transfer Learning** with ResNet18 or MobileNetV2 pretrained on ImageNet
- **Multi-task Learning**: Simultaneous fog classification (4 classes) and density estimation (0-1 regression)
- **Real-time Inference** supporting video files, image batches, and live webcam streams
- **Production-ready Code** with proper error handling, logging, and documentation

### Key Capabilities

- ✅ Detect fog presence in images and videos
- ✅ Estimate fog density on a continuous scale (0-1)
- ✅ Classify fog into 4 levels: No Fog, Low Fog, Medium Fog, High Fog
- ✅ Real-time processing from webcam streams
- ✅ Support for GPU acceleration (CUDA) and CPU fallback
- ✅ Smooth predictions using temporal filtering
- ✅ FPS monitoring and performance metrics

## 🚀 Features

### Core Features
- **Transfer Learning**: Leverages pretrained models for better accuracy and faster convergence
- **Multi-task Learning**: Joint classification and regression for robust predictions
- **Data Augmentation**: Comprehensive augmentation pipeline for improved generalization
- **Early Stopping**: Prevents overfitting with early stopping based on validation loss
- **Learning Rate Scheduling**: Adaptive learning rate reduction during training

### Inference Features
- **Batch Processing**: Efficient processing of multiple images
- **Video Processing**: Frame-by-frame analysis with overlay text and metrics
- **Real-time Webcam**: Live detection with FPS display and optional video saving
- **Prediction Smoothing**: Temporal smoothing for stable real-time predictions
- **Confidence Scoring**: Model confidence for each prediction

### Visualization & Analysis
- **Training History Plots**: Loss, accuracy, and MAE tracking
- **Frame Overlays**: Real-time fog level, density, and confidence display
- **Class Distribution**: Statistics on fog levels in processed videos
- **Performance Metrics**: FPS, processing time, and accuracy metrics

## 📦 Requirements

- Python 3.10+
- CUDA 11.8+ (optional, for GPU support)
- 8GB RAM minimum (16GB recommended for GPU)
- 2GB disk space for model and dataset

### Software Dependencies

See `requirements.txt` for complete list:
- PyTorch 2.1.0
- torchvision 0.16.0
- OpenCV 4.8.0
- NumPy 1.24.3
- Pillow 10.0.0
- Matplotlib 3.7.2
- scikit-learn 1.3.1

## 💻 Installation

### 1. Clone or Download the Project

```bash
cd fog_detection_project
```

### 2. Create Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv fog_env
.\fog_env\Scripts\Activate.ps1
```

**Linux/Mac (Bash):**
```bash
python3 -m venv fog_env
source fog_env/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import torch; print(f'PyTorch Version: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"
```

## 📁 Project Structure

```
fog_detection_project/
│
├── dataset/                          # Dataset directory
│   ├── train/                        # Training images
│   │   ├── no_fog/                   # No fog images
│   │   ├── low_fog/                  # Low fog images
│   │   ├── medium_fog/               # Medium fog images
│   │   └── high_fog/                 # High fog images
│   ├── val/                          # Validation images (same structure)
│   └── test/                         # Test images (same structure)
│
├── models/                           # Trained models
│   ├── fog_model.pth                 # Best model checkpoint
│   ├── metrics.json                  # Training metrics
│   └── training_history.png          # Loss/accuracy plots
│
├── src/                              # Source code
│   ├── __init__.py
│   ├── model.py                      # Model architecture
│   ├── dataset.py                    # Dataset class and dataloaders
│   ├── preprocess.py                 # Image preprocessing
│   ├── utils.py                      # Utility functions
│   ├── train.py                      # Training script
│   ├── predict_image.py              # Image inference
│   ├── predict_video.py              # Video inference
│   └── webcam_detect.py              # Real-time webcam detection
│
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## 📊 Dataset Setup

### Directory Structure

Organize your images into the following structure:

```
dataset/
├── train/
│   ├── no_fog/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── low_fog/
│   ├── medium_fog/
│   └── high_fog/
├── val/
│   ├── no_fog/
│   ├── low_fog/
│   ├── medium_fog/
│   └── high_fog/
└── test/
    ├── no_fog/
    ├── low_fog/
    ├── medium_fog/
    └── high_fog/
```

### Recommended Dataset Statistics

- **Minimum images per class**: 50 (training), 10 (validation), 10 (test)
- **Recommended images per class**: 500+ (training), 100 (validation), 100 (test)
- **Image format**: JPEG, PNG, BMP, TIFF
- **Image resolution**: 224×224 pixels or larger

### Data Augmentation

The system automatically applies these augmentations to training data:
- Random horizontal/vertical flips
- Random rotation (±15°)
- Color jitter (brightness, contrast, saturation)
- Random affine transformations
- Gaussian blur
- CLAHE contrast enhancement (during preprocessing)

## 🎓 Training

### Basic Training

```bash
python src/train.py \
    --dataset_root ./dataset \
    --epochs 50 \
    --batch_size 32 \
    --learning_rate 1e-3 \
    --model_save_path ./models/fog_model.pth
```

### Advanced Training with Custom Parameters

```bash
python src/train.py \
    --dataset_root ./dataset \
    --model_name resnet18 \
    --epochs 100 \
    --batch_size 64 \
    --learning_rate 1e-3 \
    --weight_decay 1e-5 \
    --unfreeze_at_epoch 20 \
    --model_save_path ./models/fog_model.pth \
    --metrics_save_path ./models/metrics.json \
    --num_workers 4
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset_root` | `./dataset` | Path to dataset root directory |
| `--model_name` | `resnet18` | Model architecture: `resnet18` or `mobilenetv2` |
| `--epochs` | `50` | Number of training epochs |
| `--batch_size` | `32` | Batch size for training |
| `--learning_rate` | `1e-3` | Initial learning rate |
| `--weight_decay` | `1e-5` | L2 regularization weight |
| `--model_save_path` | `./models/fog_model.pth` | Path to save best model |
| `--metrics_save_path` | `./models/metrics.json` | Path to save metrics |
| `--unfreeze_at_epoch` | `None` | Epoch to unfreeze backbone |
| `--num_workers` | `0` | Data loading workers |

### Training Tips

1. **Start frozen**: Initially train with frozen backbone (default behavior)
2. **Unfreeze gradually**: Set `--unfreeze_at_epoch` to 10-20 for fine-tuning
3. **Monitor metrics**: Check `models/training_history.png` for convergence
4. **Adjust batch size**: Use larger batches (64-128) if you have GPU memory
5. **Early stopping**: Training stops automatically if validation loss doesn't improve
6. **Learning rate**: Start with 1e-3 and adjust based on loss curves

### Expected Training Time

- **ResNet18 on GPU**: ~10-20 hours for 100 epochs (512 images per class)
- **ResNet18 on CPU**: ~2-3 days for 100 epochs
- **MobileNetV2 on GPU**: ~5-10 hours (faster, lighter model)

## 🔍 Inference

### Image Inference

#### Single Image

```bash
python src/predict_image.py \
    --model_path ./models/fog_model.pth \
    --image_path ./path/to/image.jpg \
    --output_dir ./predictions
```

#### Batch Processing

```bash
python src/predict_image.py \
    --model_path ./models/fog_model.pth \
    --image_dir ./path/to/images \
    --output_dir ./predictions \
    --model_name resnet18
```

#### Expected Output

```
Prediction Results:
  Class: low_fog
  Confidence: 0.8342
  Density: 0.3456
  Fog Level: Low Fog

Class Probabilities:
  no_fog: 0.0234
  low_fog: 0.8342
  medium_fog: 0.1156
  high_fog: 0.0268

Visualization saved to ./predictions/prediction_viz.jpg
```

### Video Inference

Process entire video file with frame-by-frame analysis:

```bash
python src/predict_video.py \
    --model_path ./models/fog_model.pth \
    --video_path ./path/to/video.mp4 \
    --output_path ./predictions/output_video.mp4 \
    --frame_skip 1 \
    --model_name resnet18
```

#### Video Processing Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--video_path` | Required | Input video file |
| `--output_path` | Required | Output video file |
| `--frame_skip` | `1` | Process every Nth frame |
| `--model_name` | `resnet18` | Model architecture |

#### Expected Output

```
Processing video: ./input_video.mp4
  Resolution: 1920x1080
  FPS: 30
  Total frames: 900

[Progress bar: Processing frames...]

==================================================
VIDEO PROCESSING STATISTICS
==================================================
Total Frames: 900
Processed Frames: 900
Average Confidence: 0.8234
Average Density: 0.4567

Class Distribution:
  no_fog: 234 (26.0%)
  low_fog: 432 (48.0%)
  medium_fog: 198 (22.0%)
  high_fog: 36 (4.0%)
==================================================
```

### Real-time Webcam Detection

Launch live fog detection from webcam:

```bash
python src/webcam_detect.py \
    --model_path ./models/fog_model.pth \
    --camera_id 0 \
    --model_name resnet18
```

#### Webcam Detection with Video Saving

```bash
python src/webcam_detect.py \
    --model_path ./models/fog_model.pth \
    --save_video ./predictions/webcam_output.mp4 \
    --smoothing_window 5
```

#### Controls

| Key | Action |
|-----|--------|
| `q` | Quit application |
| `s` | Save current frame |

#### Features Displayed

- **Fog Level**: Large text showing current fog classification
- **Density Score**: Numerical fog density (0-1)
- **Confidence**: Model confidence in prediction
- **FPS**: Real-time frames per second
- **Status Bar**: Visual density indicator at bottom

## 🧠 Model Architecture

### ResNet18 (Default)

- **Backbone**: ResNet18 pretrained on ImageNet
- **Input Size**: 3 × 224 × 224
- **Output Heads**: 
  - Classification: 4 classes
  - Regression: Fog density (0-1)
- **Parameters**: ~11.2M
- **Speed**: ~50-100 FPS on modern GPU

**Architecture Summary:**
```
ResNet18 Backbone
    ↓
Global Average Pooling (512 features)
    ├──→ Classification Head (512 → 256 → 128 → 4)
    └──→ Regression Head (512 → 256 → 128 → 1)
```

### MobileNetV2 (Lightweight Alternative)

- **Backbone**: MobileNetV2 pretrained on ImageNet
- **Input Size**: 3 × 224 × 224
- **Output Heads**: Same as ResNet18
- **Parameters**: ~3.5M (71% smaller)
- **Speed**: ~100-150 FPS on GPU
- **Suitable for**: Edge devices, real-time applications

**Use MobileNetV2 when:**
- Deploying on edge devices or mobile
- Need faster inference
- Limited computational resources

**Use ResNet18 when:**
- Maximum accuracy needed
- GPU resources available
- Processing large batches

### Multi-task Learning Approach

The model performs two related tasks simultaneously:

1. **Classification Task**: Predict fog class (0-3)
   - Loss: Cross-entropy
   - Output: Class probabilities

2. **Regression Task**: Predict fog density (0-1)
   - Loss: Mean squared error
   - Output: Continuous density score

**Total Loss** = Classification Loss + 0.5 × Regression Loss

This joint training encourages the model to learn complementary representations.

## 📚 API Reference

### Model Classes

#### FogDetectionModel

```python
from model import FogDetectionModel

model = FogDetectionModel(
    num_classes=4,
    pretrained=True,
    dropout_rate=0.5
)

# Forward pass
class_logits, density_pred = model(input_tensor)
```

#### MobileNetFogDetectionModel

```python
from model import MobileNetFogDetectionModel

model = MobileNetFogDetectionModel(
    num_classes=4,
    pretrained=True,
    dropout_rate=0.4
)
```

### Dataset Classes

#### FogDetectionDataset

```python
from dataset import FogDetectionDataset, get_transforms

train_transform, val_transform = get_transforms(image_size=224, augment=True)

dataset = FogDetectionDataset(
    root_dir='./dataset',
    split='train',
    transform=train_transform
)

image, class_label, density_target = dataset[0]
```

#### get_dataloaders

```python
from dataset import get_dataloaders

train_loader, val_loader, test_loader = get_dataloaders(
    dataset_root='./dataset',
    batch_size=32,
    num_workers=4,
    image_size=224
)
```

### Preprocessing Functions

#### ImagePreprocessor

```python
from preprocess import ImagePreprocessor

preprocessor = ImagePreprocessor(image_size=224, normalize=True)

# Preprocess single image
processed = preprocessor.preprocess(image_cv2)

# Enhance contrast
enhanced = preprocessor.enhance_contrast(processed)

# Remove noise
denoised = preprocessor.remove_noise(processed, method='bilateral')
```

#### VideoPreprocessor

```python
from preprocess import VideoPreprocessor

video_prep = VideoPreprocessor(image_size=224)

# Extract frames
frames = video_prep.extract_frames(
    video_path='video.mp4',
    frame_skip=1,
    max_frames=1000
)

# Get video info
info = video_prep.get_video_info('video.mp4')
print(f"FPS: {info['fps']}, Duration: {info['duration']}s")
```

### Inference Classes

#### FogDetector (Image Inference)

```python
from predict_image import FogDetector

detector = FogDetector(
    model_path='./models/fog_model.pth',
    model_name='resnet18',
    device=None
)

result = detector.predict_image('./image.jpg')
print(f"Fog Level: {result['fog_level']}")
print(f"Density: {result['density_score']:.3f}")
```

#### VideoFogDetector (Video Inference)

```python
from predict_video import VideoFogDetector

detector = VideoFogDetector(
    model_path='./models/fog_model.pth',
    model_name='resnet18'
)

stats = detector.process_video(
    video_path='./video.mp4',
    output_path='./output.mp4',
    frame_skip=1
)
```

#### WebcamFogDetector (Real-time)

```python
from webcam_detect import WebcamFogDetector

detector = WebcamFogDetector(
    model_path='./models/fog_model.pth',
    model_name='resnet18',
    smoothing_window=5
)

detector.run_webcam(
    camera_id=0,
    display_fps=True,
    enable_smoothing=True
)
```

### Utility Functions

```python
from utils import (
    get_device, save_model, load_model,
    calculate_accuracy, calculate_regression_metrics,
    get_fog_level_from_density, get_fog_level_label
)

# Get device
device = get_device(prefer_gpu=True)

# Get fog level from density score
fog_level, class_idx = get_fog_level_from_density(0.5)  # Returns "Medium Fog", 2

# Get label from class index
label = get_fog_level_label(1)  # Returns "Low Fog"
```

## 📊 Performance

### Benchmarks

These are approximate benchmarks on typical hardware:

#### Inference Speed (224×224 images)

| Model | GPU (RTX 2080) | CPU (i7-9700) |
|-------|---|---|
| ResNet18 | ~50-100 FPS | ~3-5 FPS |
| MobileNetV2 | ~100-150 FPS | ~5-8 FPS |

#### Memory Usage

| Model | GPU Memory | RAM |
|-------|---|---|
| ResNet18 | ~2.5 GB (batch=32) | ~4 GB |
| MobileNetV2 | ~1.5 GB (batch=32) | ~2 GB |

#### Typical Accuracy

On a well-labeled fog dataset:
- **Classification Accuracy**: 85-95%
- **Regression MAE**: 0.05-0.10
- **Cross-class Precision**: 0.80-0.92

### Optimization Tips

1. **Batch Processing**: Use larger batches when GPU memory allows
2. **Frame Skipping**: In video processing, skip frames for faster processing
3. **Model Quantization**: Convert to FP16 for 2x speedup (PyTorch):
   ```python
   model = model.half()
   ```
4. **ONNX Export**: Convert to ONNX for optimized inference
5. **TorchScript**: Use torch.jit.trace() for JIT compilation

## 🐛 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory

**Error**: `RuntimeError: CUDA out of memory`

**Solutions**:
- Reduce batch size: `--batch_size 16`
- Use MobileNetV2: `--model_name mobilenetv2`
- Clear GPU cache: `torch.cuda.empty_cache()`
- Use CPU: Set `device = torch.device('cpu')`

#### 2. Model Not Loading

**Error**: `RuntimeError: Unexpected key(s) in state_dict`

**Solutions**:
- Verify model architecture matches: `--model_name resnet18`
- Ensure model file is correct
- Check PyTorch version compatibility

#### 3. Poor Prediction Accuracy

**Possible Causes**:
- Insufficient training data (< 100 images per class)
- Class imbalance (different number of images per class)
- Poor image quality or resolution
- Model not fully trained (check loss curves)

**Solutions**:
- Collect more data for each class
- Use data augmentation
- Increase training epochs
- Adjust class weights in loss function

#### 4. Low FPS in Real-time Detection

**Possible Causes**:
- Using CPU instead of GPU
- Large input resolution
- Using ResNet18 on low-end GPU

**Solutions**:
- Enable GPU: Ensure CUDA is available
- Use MobileNetV2: Lighter and faster
- Reduce resolution to 192×192
- Use frame skipping

#### 5. Dataset Not Found

**Error**: `ValueError: Split directory not found: ./dataset/train`

**Solutions**:
- Create dataset directory structure
- Verify paths are correct
- Ensure images are in correct subdirectories

#### 6. Module Import Error

**Error**: `ModuleNotFoundError: No module named 'torch'`

**Solutions**:
- Install requirements: `pip install -r requirements.txt`
- Verify virtual environment is activated
- Check Python version (3.10+)

## 🔐 Best Practices

### Model Development

1. **Always train with validation set** to monitor generalization
2. **Use early stopping** to prevent overfitting
3. **Save best model** based on validation metrics
4. **Track training history** (loss, accuracy, MAE)
5. **Use consistent image preprocessing** for train and inference

### Data Management

1. **Organize data properly** in the required directory structure
2. **Maintain class balance** (similar number of images per class)
3. **Use separate train/val/test splits** (~70%/15%/15%)
4. **Document data sources** and labeling criteria
5. **Version control** your dataset

### Inference

1. **Use GPU when available** for faster processing
2. **Batch process images** instead of processing one at a time
3. **Enable prediction smoothing** for real-time applications
4. **Monitor FPS** and adjust parameters if needed
5. **Save outputs** for later analysis

### Deployment

1. **Quantize models** for production (FP16, INT8)
2. **Profile inference time** on target hardware
3. **Test with diverse images** before deployment
4. **Implement error handling** and fallbacks
5. **Monitor predictions** for distribution shift

## 📝 License

This project is provided as-is for educational and research purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📧 Support

For issues or questions:
1. Check the troubleshooting section
2. Review the API reference
3. Check training/inference logs for errors

## 🔗 References

- PyTorch Documentation: https://pytorch.org/docs/stable/index.html
- torchvision Models: https://pytorch.org/vision/stable/models.html
- OpenCV Documentation: https://docs.opencv.org/
- Transfer Learning: https://cs231n.github.io/transfer-learning/

---

**Version**: 1.0  
**Last Updated**: 2024  
**Python**: 3.10+  
**Status**: Production-Ready ✅
