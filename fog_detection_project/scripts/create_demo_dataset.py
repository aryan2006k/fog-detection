"""Create a small synthetic demo dataset for fog detection.
Generates simple images with different levels of "fog" simulated by overlaying
sem-transparent white layers and Gaussian blur.
"""
from PIL import Image, ImageFilter, ImageDraw
import os
import random

BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dataset")
CLASSES = ["no_fog", "low_fog", "medium_fog", "high_fog"]
SPLITS = {"train":8, "val":2, "test":2}  # images per class per split
SIZE = (224, 224)

os.makedirs(BASE_DIR, exist_ok=True)

for split, count in SPLITS.items():
    for cls in CLASSES:
        out_dir = os.path.join(BASE_DIR, split, cls)
        os.makedirs(out_dir, exist_ok=True)
        for i in range(count):
            # start with a colorful gradient background
            img = Image.new("RGB", SIZE, (random.randint(50,200), random.randint(50,200), random.randint(50,200)))
            draw = ImageDraw.Draw(img)
            for y in range(0, SIZE[1], 8):
                color = (random.randint(0,255), random.randint(0,255), random.randint(0,255))
                draw.rectangle([0, y, SIZE[0], y+8], fill=color)

            # apply fog intensity
            if cls == "no_fog":
                fog_level = 0.0
            elif cls == "low_fog":
                fog_level = 0.25
            elif cls == "medium_fog":
                fog_level = 0.55
            else:
                fog_level = 0.85

            # overlay semi-transparent white
            if fog_level > 0:
                overlay = Image.new("RGBA", SIZE, (255,255,255,int(fog_level*200)))
                img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
                # blur more for higher fog
                blur_radius = int(fog_level * 10)
                if blur_radius > 0:
                    img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

            # save image
            img_path = os.path.join(out_dir, f"{cls}_{i}.jpg")
            img.save(img_path, quality=85)

print(f"Demo dataset created at: {BASE_DIR}")
