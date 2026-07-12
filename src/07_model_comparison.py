# ==========================================================
# Tomato Ripeness Classification using Machine Learning
# Module 07 : Model Comparison
# ==========================================================

import pandas as pd
import matplotlib.pyplot as plt

print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

# ==========================================================
# MODEL RESULTS
# ==========================================================

results = {
    "Model": [
        "Random Forest",
        "XGBoost"
    ],
    "Accuracy": [
        93.68,
        93.68
    ],
    "Precision": [
        91.40,
        90.53
    ],
    "Recall": [
        96.59,
        97.73
    ],
    "F1 Score": [
        93.92,
        93.99
    ]
}

df = pd.DataFrame(results)

print("\nModel Comparison\n")
print(df)

# ==========================================================
# SELECT BEST MODEL
# ==========================================================

best_model = df.loc[df["F1 Score"].idxmax()]

print("\n" + "=" * 70)
print("BEST MODEL")
print("=" * 70)

print(f"Model      : {best_model['Model']}")
print(f"Accuracy   : {best_model['Accuracy']:.2f}%")
print(f"Precision  : {best_model['Precision']:.2f}%")
print(f"Recall     : {best_model['Recall']:.2f}%")
print(f"F1 Score   : {best_model['F1 Score']:.2f}%")

# ==========================================================
# CREATE GRAPH
# ==========================================================

plt.figure(figsize=(8,5))

plt.bar(df["Model"], df["Accuracy"])

plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")

for i, value in enumerate(df["Accuracy"]):
    plt.text(i, value + 0.2, f"{value:.2f}%", ha="center")

plt.tight_layout()

plt.savefig("output/model_comparison.png")

plt.show()

print("\nGraph saved successfully!")
print("Location : output/model_comparison.png")

print("\nModule 07 Completed Successfully!")