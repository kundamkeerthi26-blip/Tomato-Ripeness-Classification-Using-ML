# ==========================================================
# Tomato Ripeness Detection using Scikit-Learn & XGBoost
# Module 5 : Create Feature Dataset
# ==========================================================

import os
import cv2
import numpy as np
import pandas as pd

# ==========================================================
# PATHS
# ==========================================================

cropped_folder = "output/cropped_images"
output_csv = "output/features.csv"

print("=" * 60)
print("CREATING FEATURE DATASET")
print("=" * 60)

# ==========================================================
# CREATE EMPTY LIST
# ==========================================================

dataset = []

# ==========================================================
# READ EVERY CROPPED IMAGE
# ==========================================================

image_files = sorted(os.listdir(cropped_folder))

for file_name in image_files:

    image_path = os.path.join(cropped_folder, file_name)

    image = cv2.imread(image_path)

    if image is None:
        continue

    # Resize image
    image = cv2.resize(image, (224, 224))

    # -------------------------
    # RGB FEATURES
    # -------------------------

    blue_mean = np.mean(image[:, :, 0])
    green_mean = np.mean(image[:, :, 1])
    red_mean = np.mean(image[:, :, 2])

    # -------------------------
    # HSV FEATURES
    # -------------------------

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hue_mean = np.mean(hsv[:, :, 0])
    saturation_mean = np.mean(hsv[:, :, 1])
    value_mean = np.mean(hsv[:, :, 2])

    # -------------------------
    # SHAPE FEATURES
    # -------------------------

    height = image.shape[0]
    width = image.shape[1]

    area = width * height

    aspect_ratio = width / height

    # -------------------------
    # LABEL
    # -------------------------

    if file_name.startswith("riped"):
        label = "riped"

    elif file_name.startswith("unriped"):
        label = "unriped"

    else:
        label = "unknown"

    # -------------------------
    # STORE FEATURES
    # -------------------------

    dataset.append([

        file_name,

        red_mean,
        green_mean,
        blue_mean,

        hue_mean,
        saturation_mean,
        value_mean,

        width,
        height,
        area,
        aspect_ratio,

        label

    ])

# ==========================================================
# CREATE DATAFRAME
# ==========================================================

columns = [

    "Image",

    "Mean_R",
    "Mean_G",
    "Mean_B",

    "Mean_H",
    "Mean_S",
    "Mean_V",

    "Width",
    "Height",
    "Area",
    "Aspect_Ratio",

    "Label"

]

df = pd.DataFrame(dataset, columns=columns)

# ==========================================================
# SAVE CSV
# ==========================================================

df.to_csv(output_csv, index=False)

# ==========================================================
# OUTPUT
# ==========================================================

print("\nTotal Images Processed :", len(df))

print("\nFirst Five Rows\n")

print(df.head())

print("\nFeatures saved successfully!")

print("\nCSV File Location :")
print(output_csv)

print("\nModule 5 Completed Successfully!")