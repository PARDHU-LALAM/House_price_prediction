"""
train_model.py - Train and save the House Price Prediction ML model
Run this script once to generate model.pkl and scaler.pkl
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import os

# ──────────────────────────────────────────────
# 1. Load Dataset
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "housing_data.csv")

df = pd.read_csv(DATA_PATH)
print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())

# ──────────────────────────────────────────────
# 2. Feature Engineering
# ──────────────────────────────────────────────
# house_age is already in the dataset; recalculate from year_built just in case
current_year = 2024
df["house_age"] = current_year - df["year_built"]

FEATURES = ["area", "bedrooms", "bathrooms", "floors",
            "house_age", "garage", "location_score"]
TARGET = "price"

X = df[FEATURES]
y = df[TARGET]

print(f"\n📊 Features used: {FEATURES}")
print(f"📈 Target: {TARGET}")

# ──────────────────────────────────────────────
# 3. Train / Test Split
# ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n🔀 Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# ──────────────────────────────────────────────
# 4. Feature Scaling
# ──────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ──────────────────────────────────────────────
# 5. Train Model
# ──────────────────────────────────────────────
model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=4,
    min_samples_split=5,
    min_samples_leaf=3,
    random_state=42
)

model.fit(X_train_scaled, y_train)
print("\n🤖 Model training complete!")

# ──────────────────────────────────────────────
# 6. Evaluate
# ──────────────────────────────────────────────
y_pred = model.predict(X_test_scaled)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print("\n📉 Model Evaluation:")
print(f"   MAE  : ${mae:,.0f}")
print(f"   RMSE : ${rmse:,.0f}")
print(f"   R²   : {r2:.4f}")

# Feature importance
importances = model.feature_importances_
feat_imp = pd.Series(importances, index=FEATURES).sort_values(ascending=False)
print("\n🏆 Feature Importances:")
for feat, imp in feat_imp.items():
    bar = "█" * int(imp * 40)
    print(f"   {feat:<16} {bar} {imp:.4f}")

# ──────────────────────────────────────────────
# 7. Save Model & Scaler
# ──────────────────────────────────────────────
BACKEND_DIR = os.path.join(BASE_DIR, "backend")
os.makedirs(BACKEND_DIR, exist_ok=True)

model_path  = os.path.join(BACKEND_DIR, "model.pkl")
scaler_path = os.path.join(BACKEND_DIR, "scaler.pkl")

with open(model_path,  "wb") as f:
    pickle.dump(model,  f)

with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)

print(f"\n💾 Model  saved → {model_path}")
print(f"💾 Scaler saved → {scaler_path}")
print("\n✅ Done! You can now run backend/app.py")
