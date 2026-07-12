# ===============================
# Tomato Ripeness Detection Project
# Phase 2 - Dataset Analysis
# ===============================

import os
import json
import cv2
import matplotlib.pyplot as plt

# Dataset path
dataset_path = "dataset/detection"

# Images folder path
images_path = os.path.join(dataset_path, "images")

# Annotation file path
annotation_path = os.path.join(dataset_path, "coco_annotations.json")

print("=" * 40)
print("DATASET INFORMATION")
print("=" * 40)

# Check dataset folder
if os.path.exists(dataset_path):
    print("✅ Dataset folder found")
else:
    print("❌ Dataset folder not found")

# Check images folder
if os.path.exists(images_path):
    print("✅ Images folder found")
else:
    print("❌ Images folder not found")

# Check annotation file
if os.path.exists(annotation_path):
    print("✅ Annotation file found")
else:
    print("❌ Annotation file not found")

# Count total images
image_count = len(os.listdir(images_path))
print(f"\n📸 Total Images: {image_count}")

# ==========================================
# Display the First Tomato Image
# ==========================================

# Get all image names
image_files = os.listdir(images_path)

# Sort the image names
image_files.sort()

# Take the first image
first_image = image_files[0]

print("\nFirst Image Name :", first_image)

# Complete path of the image
image_path = os.path.join(images_path, first_image)

# Read the image
image = cv2.imread(image_path)

# Convert BGR to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display the image
plt.imshow(image)
plt.title(first_image)
plt.axis("off")
plt.show()