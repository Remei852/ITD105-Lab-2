import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, ShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# -------------------------------
# 1️⃣ Load and clean dataset
df = pd.read_csv("GLB.Ts+dSST.csv", skiprows=1)

# Replace placeholders and empty strings with NaN
df.replace({"***": np.nan, "": np.nan}, inplace=True)

# Keep only Year and Annual anomaly (J-D)
df = df[["Year", "J-D"]].copy()

# Drop missing values
df = df.dropna(subset=["Year", "J-D"])

# Convert types
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df["J-D"] = pd.to_numeric(df["J-D"], errors="coerce")
df = df.dropna()

# Convert anomalies to °C (if in hundredths)
df["anomaly_C"] = df["J-D"] / 100.0

# Optional: remove extreme outliers (1st & 99th percentile)
q_low = df["anomaly_C"].quantile(0.01)
q_high = df["anomaly_C"].quantile(0.99)
df = df[(df["anomaly_C"] >= q_low) & (df["anomaly_C"] <= q_high)]

# -------------------------------
# 2️⃣ Prepare features and target
X = df["Year"].values.reshape(-1, 1)
y = df["anomaly_C"].values

# -------------------------------
# 3️⃣ Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------
# 4️⃣ Model A: Single train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model_a = LinearRegression()
model_a.fit(X_train, y_train)
y_pred_a = model_a.predict(X_test)

mse_a = mean_squared_error(y_test, y_pred_a)
mae_a = mean_absolute_error(y_test, y_pred_a)
r2_a = r2_score(y_test, y_pred_a)

print(f"Model A Metrics: MSE={mse_a:.5f}, MAE={mae_a:.5f}, R²={r2_a:.3f}")

# -------------------------------
# 5️⃣ Model B: Repeated Random Train-Test splits
n_splits = 10
ss = ShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=42)

mse_list, mae_list, r2_list = [], [], []
model_b = LinearRegression()

for train_idx, test_idx in ss.split(X_scaled):
    X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    model_b.fit(X_train, y_train)
    y_pred = model_b.predict(X_test)
    
    mse_list.append(mean_squared_error(y_test, y_pred))
    mae_list.append(mean_absolute_error(y_test, y_pred))
    r2_list.append(r2_score(y_test, y_pred))

mse_b = np.mean(mse_list)
mae_b = np.mean(mae_list)
r2_b = np.mean(r2_list)

print(f"Model B Metrics: MSE={mse_b:.5f}, MAE={mae_b:.5f}, R²={r2_b:.3f}")

# -------------------------------
# 6️⃣ Combined scoring to select best model
# Lower MSE/MAE is better, higher R² is better
def compute_score(mse, mae, r2):
    return (1/(1+mse) + 1/(1+mae) + r2) / 3  # equal weights

score_a = compute_score(mse_a, mae_a, r2_a)
score_b = compute_score(mse_b, mae_b, r2_b)

print(f"Model A Combined Score: {score_a:.4f}")
print(f"Model B Combined Score: {score_b:.4f}")

if score_b > score_a:
    best_model = model_b
    print("✅ Model B selected as best model based on combined metrics.")
else:
    best_model = model_a
    print("✅ Model A selected as best model based on combined metrics.")

# -------------------------------
# 7️⃣ Save best model and scaler using joblib
joblib.dump(best_model, "best_climate_model.pkl")
joblib.dump(scaler, "scaler2.pkl")
print("✅ Best model and scaler saved successfully using joblib.")
