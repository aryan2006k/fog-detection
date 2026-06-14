# Quick Start Guide - Fog Detection Project

## 🚀 Get Started in 5 Minutes

### Step 1: Setup Environment (2 min)

```bash
# Navigate to project directory
cd fog_detection_project

# Create virtual environment
python -m venv fog_env

# Activate environment
# Windows:
.\fog_env\Scripts\activate
# Linux/Mac:
source fog_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Verify Installation (1 min)

```bash
# Check PyTorch and CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'GPU: {torch.cuda.is_available()}')"

# Check other dependencies
python -c "import cv2, numpy, PIL; print('All dependencies installed!')"
```

### Step 3: Prepare Dataset (2 min)

Create directory structure and add images:

```
dataset/
├── train/
│   ├── no_fog/          (add images here)
│   ├── low_fog/         (add images here)
│   ├── medium_fog/      (add images here)
│   └── high_fog/        (add images here)
├── val/                 (same structure)
└── test/                (same structure)
```

**Minimum setup**: 20 images per class for testing

### Step 4: Train Model (depends on hardware)

```bash
python src/train.py \
    --dataset_root ./dataset \
    --epochs 50 \
    --batch_size 32 \
    --model_name resnet18
```

Check `models/training_history.png` to monitor training.

### Step 5: Run Inference

**On Images:**
```bash
python src/predict_image.py \
    --model_path ./models/fog_model.pth \
    --image_dir ./dataset/test/no_fog
```

**On Videos:**
```bash
python src/predict_video.py \
    --model_path ./models/fog_model.pth \
    --video_path input_video.mp4 \
    --output_path output_video.mp4
```

**Real-time Webcam:**
```bash
python src/webcam_detect.py \
    --model_path ./models/fog_model.pth
```

## 📊 Expected Output

### Training
- Loss curves saved to `models/training_history.png`
- Best model saved to `models/fog_model.pth`
- Metrics saved to `models/metrics.json`

### Image Inference
```
Class: low_fog
Confidence: 0.84
Density: 0.35
Fog Level: Low Fog
```

### Video/Webcam
- Overlays: Fog level, density score, confidence, FPS
- Visual density bar at bottom of frame
- Real-time processing with smooth predictions

## 🎯 Next Steps

1. **Prepare better dataset**: Collect 100+ images per class for production quality
2. **Fine-tune model**: Adjust hyperparameters based on your data
3. **Optimize inference**: Use MobileNetV2 for faster inference if needed
4. **Deploy**: Save model and integrate into your application

## 🔗 Full Documentation

See `README.md` for:
- Detailed API reference
- Advanced training options
- Troubleshooting guide
- Performance benchmarks
- Best practices

## ⚡ Performance Tips

| Goal | Action |
|------|--------|
| Faster training | Reduce batch size, fewer epochs |
| Better accuracy | More data, more epochs, unfreeze backbone |
| Faster inference | Use MobileNetV2, frame skipping |
| Smoother real-time | Enable prediction smoothing |

## 💡 Pro Tips

1. **Monitor GPU usage**: Run `nvidia-smi` to watch GPU during training
2. **Test on small dataset first**: Train on 50 images to verify setup
3. **Use data augmentation**: Helps with small datasets
4. **Check early stopping**: Model stops when validation loss plateaus
5. **Save every checkpoint**: Already implemented, check `models/` folder

## ❓ Troubleshooting

**Out of Memory?** → Reduce `--batch_size` to 16 or 8

**No GPU detected?** → Run `python -c "import torch; print(torch.cuda.is_available())"`

**Slow inference?** → Add `--model_name mobilenetv2` for faster model

**Model not training?** → Check `models/training_history.png` for loss curves

## 📞 Need Help?

Refer to the main `README.md` for detailed documentation on:
- Dataset setup
- Training parameters
- API reference
- Known issues and solutions

---

**Happy fog detecting! 🎉**
