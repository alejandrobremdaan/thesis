import os
import random
import math
import csv
from PIL import Image, ImageDraw

# --- Configuration ---
DATASET_DIR = "shape_dataset"
CLASSES = ["circle", "square", "triangle"]
SAMPLES_PER_CLASS = 1000  # Adjust as needed for your classifier
IMAGE_SIZE = 128
BG_COLOR = (0, 0, 0)      # Black background
SHAPE_COLOR = (255, 255, 255) # White shapes

def setup_directories():
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)
    for c in CLASSES:
        class_path = os.path.join(DATASET_DIR, c)
        if not os.path.exists(class_path):
            os.makedirs(class_path)

def rotate_points(center_x, center_y, points, angle_degrees):
    """Rotates a list of (x, y) points around a center point."""
    rad = math.radians(angle_degrees)
    cos_val, sin_val = math.cos(rad), math.sin(rad)
    rotated = []
    for px, py in points:
        nx = cos_val * (px - center_x) - sin_val * (py - center_y) + center_x
        ny = sin_val * (px - center_x) + cos_val * (py - center_y) + center_y
        rotated.append((nx, ny))
    return rotated

def generate_dataset():
    setup_directories()
    metadata = [["filename", "class", "x", "y", "scale", "rotation"]]
    
    for shape_class in CLASSES:
        print(f"Generating {shape_class}s...")
        for i in range(SAMPLES_PER_CLASS):
            # Randomize latent factors
            scale = random.uniform(20, 60) # Size of the shape
            x = random.uniform(scale, IMAGE_SIZE - scale) # Ensure it stays in bounds
            y = random.uniform(scale, IMAGE_SIZE - scale)
            rotation = random.uniform(0, 360)
            
            # Create blank image
            img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), BG_COLOR)
            draw = ImageDraw.Draw(img)
            
            if shape_class == "circle":
                # Rotation doesn't affect a solid circle visually, but we record it anyway
                bbox = [x - scale/2, y - scale/2, x + scale/2, y + scale/2]
                draw.ellipse(bbox, fill=SHAPE_COLOR)
                
            elif shape_class == "square":
                half = scale / 2
                points = [(x-half, y-half), (x+half, y-half), (x+half, y+half), (x-half, y+half)]
                rotated = rotate_points(x, y, points, rotation)
                draw.polygon(rotated, fill=SHAPE_COLOR)
                
            elif shape_class == "triangle":
                # Equilateral triangle pointing up before rotation
                r = scale / 2
                points = [
                    (x, y - r),
                    (x - r * math.cos(math.radians(30)), y + r * math.sin(math.radians(30))),
                    (x + r * math.cos(math.radians(30)), y + r * math.sin(math.radians(30)))
                ]
                rotated = rotate_points(x, y, points, rotation)
                draw.polygon(rotated, fill=SHAPE_COLOR)
            
            # Save image
            filename = f"{shape_class}_{i:04d}.png"
            filepath = os.path.join(DATASET_DIR, shape_class, filename)
            img.save(filepath)
            
            # Record metadata for XAI
            metadata.append([filename, shape_class, round(x, 2), round(y, 2), round(scale, 2), round(rotation, 2)])
            
    # Save ground-truth metadata
    with open(os.path.join(DATASET_DIR, "labels.csv"), mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(metadata)
    print("Dataset generation complete!")

if __name__ == "__main__":
    generate_dataset()