# ==========================================================
# Tomato Ripeness Detection using Scikit-Learn & XGBoost
# Module 4 : Crop Tomatoes with Labels
# ==========================================================

import os
import json
import cv2

# ==========================================================
# PATHS
# ==========================================================

dataset_path = "dataset/detection"
images_path = os.path.join(dataset_path, "images")
annotation_path = os.path.join(dataset_path, "coco_annotations.json")

output_folder = "output/cropped_images"

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# ==========================================================
# DELETE OLD CROPPED IMAGES
# ==========================================================

print("Deleting old cropped images...")

for file in os.listdir(output_folder):

    file_path = os.path.join(output_folder, file)

    if os.path.isfile(file_path):
        os.remove(file_path)

print("Old images deleted successfully.\n")

# ==========================================================
# LOAD COCO JSON
# ==========================================================

with open(annotation_path, "r") as file:
    coco_data = json.load(file)

print("=" * 60)
print("CROPPING TOMATOES WITH LABELS")
print("=" * 60)

# ==========================================================
# CREATE IMAGE DICTIONARY
# ==========================================================

image_dict = {}

for image in coco_data["images"]:
    image_dict[image["id"]] = image

# ==========================================================
# CREATE CATEGORY DICTIONARY
# ==========================================================

category_dict = {}

for category in coco_data["categories"]:
    category_dict[category["id"]] = category["name"]

# ==========================================================
# START CROPPING
# ==========================================================

crop_count = 0

for annotation in coco_data["annotations"]:

    image_id = annotation["image_id"]

    image_info = image_dict[image_id]

    image_path = os.path.join(
        images_path,
        image_info["file_name"]
    )

    image = cv2.imread(image_path)

    if image is None:
        continue

    x, y, w, h = annotation["bbox"]

    x = int(x)
    y = int(y)
    w = int(w)
    h = int(h)

    # Keep coordinates inside image
    x = max(0, x)
    y = max(0, y)

    w = min(w, image.shape[1] - x)
    h = min(h, image.shape[0] - y)

    tomato = image[y:y+h, x:x+w]

    if tomato.size == 0:
        continue

    crop_count += 1

    # Get tomato label
    label = category_dict[annotation["category_id"]]

    # Create filename
    filename = f"{label}_{crop_count}.jpg"

    save_path = os.path.join(output_folder, filename)

    cv2.imwrite(save_path, tomato)

# ==========================================================
# SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

print("Total Images            :", len(coco_data["images"]))
print("Total Annotations       :", len(coco_data["annotations"]))
print("Total Cropped Tomatoes  :", crop_count)

print("\nSample Cropped Images:")

files = sorted(os.listdir(output_folder))

for file in files[:10]:
    print(file)

print("\nAll cropped images saved inside:")
print(output_folder)

print("\n🎉 Module 4 Completed Successfully!")