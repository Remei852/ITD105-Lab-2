import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold, LeaveOneOut
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix, classification_report, roc_auc_score

import joblib

# Load dataset
df = pd.read_csv("stroke_risk_dataset.csv")

df = df.drop(['Age','Stroke Risk (%)'], axis=1)

feature_columns = [col for col in df.columns if col != "At Risk (Binary)"]

scaler = StandardScaler()
df[feature_columns] = scaler.fit_transform(df[feature_columns])


target = "At Risk (Binary)"
features = [col for col in df.columns if col != target]

X = df[features]
y = df[target]

joblib.dump(scaler, "models/scaler.pkl")

# Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# -----------------------------
# 3. Initialize Logistic Regression model
# -----------------------------
model = LogisticRegression(max_iter=1000)

# -----------------------------
# 4. Model A: K-Fold Cross-Validation
# -----------------------------
print("\n=== Model A: K-Fold Cross-Validation ===")
kf = KFold(n_splits=5, shuffle=True, random_state=42)

y_true_kf = []
y_pred_kf = []
y_prob_kf = []

for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:,1]
    
    y_true_kf.extend(y_test)
    y_pred_kf.extend(pred)
    y_prob_kf.extend(prob)

# Metrics
acc_kf = accuracy_score(y_true_kf, y_pred_kf)
logloss_kf = log_loss(y_true_kf, np.vstack([1 - np.array(y_prob_kf), y_prob_kf]).T)
roc_auc_kf = roc_auc_score(y_true_kf, y_prob_kf)

print("Classification Accuracy:", acc_kf)
print("Logarithmic Loss:", logloss_kf)
print("Confusion Matrix:\n", confusion_matrix(y_true_kf, y_pred_kf))
print("Classification Report:\n", classification_report(y_true_kf, y_pred_kf))
print("ROC-AUC:", roc_auc_kf)

# -----------------------------
# 5. Model B: Leave-One-Out Cross-Validation
# -----------------------------
print("\n=== Model B: Leave-One-Out Cross-Validation ===")
loo = LeaveOneOut()

y_true_loo = []
y_pred_loo = []
y_prob_loo = []

for train_index, test_index in loo.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    
    model.fit(X_train, y_train)
    pred = model.predict(X_test)[0]
    prob = model.predict_proba(X_test)[0][1]
    
    y_true_loo.append(y_test.values[0])
    y_pred_loo.append(pred)
    y_prob_loo.append(prob)

# Metrics
acc_loo = accuracy_score(y_true_loo, y_pred_loo)
logloss_loo = log_loss(y_true_loo, np.vstack([1 - np.array(y_prob_loo), y_prob_loo]).T)
roc_auc_loo = roc_auc_score(y_true_loo, y_prob_loo)

print("Classification Accuracy:", acc_loo)
print("Logarithmic Loss:", logloss_loo)
print("Confusion Matrix:\n", confusion_matrix(y_true_loo, y_pred_loo))
print("Classification Report:\n", classification_report(y_true_loo, y_pred_loo))
print("ROC-AUC:", roc_auc_loo)

print(len(X.columns))
print(X.columns)

# -----------------------------
# 6. Choose Best Model and Save
# -----------------------------
# Use ROC-AUC to decide
if roc_auc_kf >= roc_auc_loo:
    print("\nModel A (K-Fold CV) selected as best.")
    model.fit(X, y)  # Train final model on full small dataset
else:
    print("\nModel B (LOO CV) selected as best.")
    model.fit(X, y)

# Save the model
joblib.dump(model, "models/stroke_model.pkl")
print("Best model saved as 'stroke_model.pkl'")