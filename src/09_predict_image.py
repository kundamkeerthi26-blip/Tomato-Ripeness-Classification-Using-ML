# ==========================================================
# Tomato Ripeness Classification using XGBoost
# Module 09 : Predict Tomato Ripeness
# ==========================================================

import cv2
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 60)
print("TOMATO RIPENESS CLASSIFICATION")
print("=" * 60)

# ----------------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------------

model = joblib.load("output/models/xgboost_model.pkl")
encoder = joblib.load("output/models/label_encoder.pkl")
feature_names = joblib.load("output/models/feature_names.pkl")

# ----------------------------------------------------------
# INPUT IMAGE
# ----------------------------------------------------------

print("\nNOTE:")
print("Upload ONLY ONE CROPPED TOMATO IMAGE.")
print("Background should be minimal.\n")

image_path = input("Enter image path : ").strip().strip('"')

image = cv2.imread(image_path)

if image is None:
    print("❌ Unable to load image.")
    exit()

print("\n✅ Image Loaded Successfully")

# Use complete image
cropped = image

# Resize
cropped = cv2.resize(cropped, (224, 224))



# ----------------------------------------------------------
# RGB FEATURES
# ----------------------------------------------------------

blue_mean = np.mean(cropped[:, :, 0])
green_mean = np.mean(cropped[:, :, 1])
red_mean = np.mean(cropped[:, :, 2])

# ----------------------------------------------------------
# HSV FEATURES
# ----------------------------------------------------------

hsv = cv2.cvtColor(cropped, cv2.COLOR_BGR2HSV)

hue_mean = np.mean(hsv[:, :, 0])
saturation_mean = np.mean(hsv[:, :, 1])
value_mean = np.mean(hsv[:, :, 2])

# ----------------------------------------------------------
# SHAPE FEATURES
# ----------------------------------------------------------

height = cropped.shape[0]
width = cropped.shape[1]

area = width * height
aspect_ratio = width / height

print("\n✅ Feature Extraction Completed")

# ----------------------------------------------------------
# CREATE FEATURE DATAFRAME
# ----------------------------------------------------------

features = pd.DataFrame([[
    red_mean,
    green_mean,
    blue_mean,
    hue_mean,
    saturation_mean,
    value_mean,
    width,
    height,
    area,
    aspect_ratio
]], columns=feature_names)



# ----------------------------------------------------------
# PREDICTION
# ----------------------------------------------------------

prediction = model.predict(features)[0]

probabilities = model.predict_proba(features)[0]

predicted_label = encoder.inverse_transform([prediction])[0]

confidence = np.max(probabilities) * 100

# ----------------------------------------------------------
# DISPLAY RESULTS
# ----------------------------------------------------------

print("\n" + "=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

print(f"\nPredicted Class : {predicted_label}")
print(f"Confidence      : {confidence:.2f}%")

print("\nClass Probabilities")
for i, label in enumerate(encoder.classes_):
    print(f"{label:10s}: {probabilities[i]*100:.2f}%")

# ----------------------------------------------------------
# DISPLAY IMAGE
# ----------------------------------------------------------

display_image = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(6, 6))
plt.imshow(display_image)
plt.title(f"Prediction : {predicted_label}\nConfidence : {confidence:.2f}%")
plt.axis("off")
plt.show()

print("\n" + "=" * 60)
print("INPUT REQUIREMENT")
print("=" * 60)
print("Upload ONLY one cropped tomato image.")
print("The model was trained on cropped tomato images,")
print("so cropped images provide the best accuracy.")

print("\n✅ Prediction Completed Successfully!")