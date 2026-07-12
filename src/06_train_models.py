# ==========================================================
# Tomato Ripeness Detection using Scikit-Learn & XGBoost
# Module 6 : Train Machine Learning Models
# ==========================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

# ==========================================================
# LOAD DATASET
# ==========================================================

print("=" * 60)
print("TRAINING MACHINE LEARNING MODELS")
print("=" * 60)

df = pd.read_csv("output/features.csv")

print("\nDataset Loaded Successfully!")
print("Total Records :", len(df))

# ==========================================================
# INPUT FEATURES
# ==========================================================

X = df.drop(columns=["Image", "Label"])

# ==========================================================
# OUTPUT LABEL
# ==========================================================

encoder = LabelEncoder()

y = encoder.fit_transform(df["Label"])

print("\nLabels Found :", list(encoder.classes_))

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

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ==========================================================
# MODELS
# ==========================================================

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "Random Forest":
        RandomForestClassifier(random_state=42),

    "KNN":
        KNeighborsClassifier(),

    "SVM":
        SVC(),

    "XGBoost":
        XGBClassifier(
            random_state=42,
            eval_metric="logloss"
        )
}

# ==========================================================
# TRAIN ALL MODELS
# ==========================================================

results = {}

print("\n" + "=" * 60)
print("MODEL ACCURACY")
print("=" * 60)

for model_name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results[model_name] = accuracy

    print(f"{model_name:25s} : {accuracy*100:.2f}%")

# ==========================================================
# BEST MODEL
# ==========================================================

best_model = max(results, key=results.get)

print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)

print(best_model)
print(f"Accuracy : {results[best_model]*100:.2f}%")

print("\n🎉 Module 6 Completed Successfully!")