import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    accuracy_score,
    classification_report
)

# ==========================================
# LOAD DATASET
# ==========================================

print("Loading Dataset...")

df = pd.read_csv("ev_charging_station_data.csv")

# Use sample for faster training
df = df.sample(50000, random_state=42)

print("Dataset Loaded")
print("Shape:", df.shape)

# ==========================================
# HANDLE MISSING VALUES
# ==========================================

df = df.ffill()

# ==========================================
# ENCODE CATEGORICAL COLUMNS
# ==========================================

print("Encoding Data...")

for col in df.select_dtypes(include=["object", "string"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

print("Encoding Completed")

# ==========================================
# REGRESSION
# PREDICT WAIT TIME
# ==========================================

target_reg = "estimated_wait_time_mins"

X_reg = df.drop(columns=[target_reg])
y_reg = df[target_reg]

X_train, X_test, y_train, y_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.2,
    random_state=42
)

print("\nTraining Regression Model...")

reg_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

reg_model.fit(X_train, y_train)

pred_reg = reg_model.predict(X_test)

print("\n===== REGRESSION RESULTS =====")
print("Target:", target_reg)
print("MAE:", round(mean_absolute_error(y_test, pred_reg), 2))
print("R2 Score:", round(r2_score(y_test, pred_reg), 4))

joblib.dump(reg_model, "wait_time_model.pkl")

# ==========================================
# CLASSIFICATION
# PREDICT STATION STATUS
# ==========================================

target_cls = "station_status"

X_cls = df.drop(columns=[target_cls])
y_cls = df[target_cls]

X_train, X_test, y_train, y_test = train_test_split(
    X_cls,
    y_cls,
    test_size=0.2,
    random_state=42
)

print("\nTraining Classification Model...")

cls_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

cls_model.fit(X_train, y_train)

pred_cls = cls_model.predict(X_test)

print("\n===== CLASSIFICATION RESULTS =====")
print("Accuracy:", round(accuracy_score(y_test, pred_cls), 4))

print("\nClassification Report:")
print(classification_report(y_test, pred_cls))

joblib.dump(cls_model, "station_status_model.pkl")

# ==========================================
# SAMPLE PREDICTIONS
# ==========================================

print("\n===== SAMPLE WAIT TIME PREDICTIONS =====")

sample = X_reg.iloc[:5]

predictions = reg_model.predict(sample)

for i, p in enumerate(predictions):
    print(f"Prediction {i+1}: {round(p,2)} mins")

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

print("\nGenerating Feature Importance Graph...")

importance = cls_model.feature_importances_

plt.figure(figsize=(12, 6))
plt.bar(X_cls.columns, importance)
plt.xticks(rotation=90)
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

# ==========================================
# CORRELATION HEATMAP
# ==========================================

print("Generating Heatmap...")

plt.figure(figsize=(12, 8))
sns.heatmap(
    df.corr(numeric_only=True),
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.close()

# ==========================================
# FINISHED
# ==========================================

print("\nFiles Generated:")
print("✔ wait_time_model.pkl")
print("✔ station_status_model.pkl")
print("✔ feature_importance.png")
print("✔ correlation_heatmap.png")

print("\nPROJECT COMPLETED SUCCESSFULLY!")