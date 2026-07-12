# ==========================================================
# Tomato Ripeness Detection using Scikit-Learn & XGBoost
# Module 3 : Image Preprocessing
# ==========================================================

import os
import cv2
import matplotlib.pyplot as plt

# ==========================================================
# DATASET PATH
# ==========================================================

dataset_path = "dataset/detection"
images_path = os.path.join(dataset_path, "images")

# ==========================================================
# GET ALL IMAGE NAMES
# ==========================================================

image_files = sorted(os.listdir(images_path))

print("=" * 60)
print("IMAGE PREPROCESSING")
print("=" * 60)

print("Total Images :", len(image_files))

# ==========================================================
# READ FIRST IMAGE
# ==========================================================

first_image = image_files[0]

image_path = os.path.join(images_path, first_image)

image = cv2.imread(image_path)

if image is None:
    print("❌ Image not found.")
    exit()

print("\nImage Name :", first_image)
print("Original Shape :", image.shape)

# ==========================================================
# RESIZE IMAGE
# ==========================================================

resized_image = cv2.resize(image, (224, 224))

print("Resized Shape :", resized_image.shape)

# ==========================================================
# CONVERT TO RGB
# ==========================================================

rgb_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)

# ==========================================================
# CONVERT TO HSV
# ==========================================================

hsv_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2HSV)

print("\nHSV Conversion Completed Successfully!")

# ==========================================================
# DISPLAY ORIGINAL IMAGE
# ==========================================================

plt.figure(figsize=(6,6))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")
plt.show()

# ==========================================================
# DISPLAY RESIZED IMAGE
# ==========================================================

plt.figure(figsize=(6,6))
plt.imshow(rgb_image)
plt.title("Resized Image (224x224)")
plt.axis("off")
plt.show()

# ==========================================================
# DISPLAY HSV CHANNELS
# ==========================================================

h, s, v = cv2.split(hsv_image)

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(h, cmap="gray")
plt.title("Hue Channel")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(s, cmap="gray")
plt.title("Saturation Channel")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(v, cmap="gray")
plt.title("Value Channel")
plt.axis("off")

plt.show()

# ==========================================================
# PRINT PIXEL INFORMATION
# ==========================================================

print("\nFirst Pixel (RGB) :", rgb_image[0,0])
print("First Pixel (HSV) :", hsv_image[0,0])

# ==========================================================
# MODULE COMPLETED
# ==========================================================

print("\n" + "=" * 60)
print("MODULE 3 COMPLETED SUCCESSFULLY")
print("=" * 60)