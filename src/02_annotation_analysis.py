# ==========================================
# Tomato Ripeness Detection Project
# Module 2 - Annotation Analysis
# ==========================================

import os
import json
import cv2
import matplotlib.pyplot as plt

# ==========================================
# DATASET PATH
# ==========================================

dataset_path = "dataset/detection"
annotation_path = os.path.join(dataset_path, "coco_annotations.json")

# ==========================================
# LOAD JSON FILE
# ==========================================

with open(annotation_path, "r") as file:
    coco_data = json.load(file)

print("=" * 50)
print("ANNOTATION ANALYSIS")
print("=" * 50)

print("\n✅ Annotation file loaded successfully!")

# ==========================================
# JSON KEYS
# ==========================================

print("\nJSON Keys")
print("-" * 50)
print(coco_data.keys())

# ==========================================
# IMAGES
# ==========================================

print("\nTotal Images :", len(coco_data["images"]))

image_info = coco_data["images"][0]

print("\nFirst Image Information")
print("-" * 50)
print(image_info)

# ==========================================
# ANNOTATIONS
# ==========================================

print("\nTotal Annotations :", len(coco_data["annotations"]))

first_annotation = coco_data["annotations"][0]

print("\nFirst Annotation")
print("-" * 50)
print(first_annotation)

# ==========================================
# CATEGORIES
# ==========================================

print("\nCategories")
print("-" * 50)

for category in coco_data["categories"]:
    print(category)

# ==========================================
# IMAGE PATH
# ==========================================

image_path = os.path.join(
    dataset_path,
    "images",
    image_info["file_name"]
)

image = cv2.imread(image_path)

# ==========================================
# DRAW ALL BOUNDING BOXES
# ==========================================

count = 0

for annotation in coco_data["annotations"]:

    if annotation["image_id"] == image_info["id"]:

        x, y, w, h = annotation["bbox"]

        x = int(x)
        y = int(y)
        w = int(w)
        h = int(h)

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        count += 1

# ==========================================
# DISPLAY IMAGE
# ==========================================

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(8,6))
plt.imshow(image)
plt.title(f"{image_info['file_name']} ({count} Tomatoes)")
plt.axis("off")

# IMPORTANT:
# Close the image window after viewing it.
plt.show()

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 50)
print("SUMMARY")
print("=" * 50)

print("Image Name           :", image_info["file_name"])
print("Image Width          :", image_info["width"])
print("Image Height         :", image_info["height"])
print("Total Tomatoes Found :", count)

print("\n🎉 Module 2 Completed Successfully!")