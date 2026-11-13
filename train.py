# train.py — Explore data, train model, save it
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load the data
df = pd.read_csv("data/ai4i2021.csv")

# 2. Quick exploration (Pandas)
print("Shape:", df.shape)
print(
    df[
        [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            "Machine failure",
        ]
    ].describe()
)
print("\nFailure rate:", df["Machine failure"].mean().round(4))

# 3. Features (X) and target (y)
FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
X = df[FEATURES]
y = df["Machine failure"]

# 4. Train/test split (stratify keeps failure ratio balanced)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Train a Random Forest
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluate
y_pred = model.predict(X_test)
print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))
print(classification_report(y_test, y_pred, target_names=["Healthy", "Failure"]))

# Feature importance — which sensors matter most
importances = pd.Series(model.feature_importances_, index=FEATURES)
print("\nFeature importance:")
print(importances.sort_values(ascending=False).round(3))

# 7. Save the model
joblib.dump(model, "model.pkl")
print("\n✅ Model saved to model.pkl")
