# ==========================================================
# Tomato Ripeness Detection
# Module 8 : Save XGBoost Model
# ==========================================================

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from xgboost import XGBClassifier

# ==========================================================
# LOAD DATASET
# ==========================================================

df = pd.read_csv("output/features.csv")

X = df.drop(columns=["Image", "Label"])

encoder = LabelEncoder()

y = encoder.fit_transform(df["Label"])

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================================
# TRAIN XGBOOST
# ==========================================================

model = XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# ==========================================================
# CREATE MODELS FOLDER
# ==========================================================

os.makedirs("output/models", exist_ok=True)

# ==========================================================
# SAVE MODEL
# ==========================================================

joblib.dump(model, "output/models/xgboost_model.pkl")

joblib.dump(encoder, "output/models/label_encoder.pkl")

print("=" * 60)
print("MODEL SAVED SUCCESSFULLY")
print("=" * 60)

print("\nSaved Files:")

print("✔ xgboost_model.pkl")
print("✔ label_encoder.pkl")

print("\nLocation : output/models/")