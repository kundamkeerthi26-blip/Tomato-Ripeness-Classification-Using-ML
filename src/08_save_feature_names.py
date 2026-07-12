# ==========================================================
# Save Feature Names
# ==========================================================

import joblib
import pandas as pd
import os

# Load dataset
df = pd.read_csv("output/features.csv")

# Get feature names
feature_names = list(df.drop(columns=["Image", "Label"]).columns)

# Create models folder
os.makedirs("output/models", exist_ok=True)

# Save feature names
joblib.dump(feature_names, "output/models/feature_names.pkl")

print("=" * 60)
print("FEATURE NAMES SAVED")
print("=" * 60)

print("\nFeatures:")

for feature in feature_names:
    print(feature)

print("\nSaved as:")
print("output/models/feature_names.pkl")