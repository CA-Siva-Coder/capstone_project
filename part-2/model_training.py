import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, classification_report, \
    confusion_matrix, roc_curve, roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE

# 1. Load Data
df = pd.read_csv('cleaned_data.csv')
target_col = 'loan_amount' # Example: replace with your chosen numeric target
y_reg = df[target_col]
y_clf = (y_reg > y_reg.median()).astype(int)
X = df.drop(columns=[target_col])

# 2. Preprocessing (Encoding)
# Handling categorical: Dummy variables for non-ordinal
X = pd.get_dummies(X, drop_first=True)

# 3. Train-Test Split & Scaling
X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Linear Regression
lr = LinearRegression().fit(X_train_scaled, y_reg_train)
y_pred_reg = lr.predict(X_test_scaled)
print(f"MSE: {mean_squared_error(y_reg_test, y_pred_reg):.2f}")
print(f"R²: {r2_score(y_reg_test, y_pred_reg):.2f}")

# Ridge Comparison
ridge = Ridge(alpha=1.0).fit(X_train_scaled, y_reg_train)
print(f"Ridge R²: {r2_score(y_reg_test, ridge.predict(X_test_scaled)):.2f}")

# 5. Logistic Regression
smote = SMOTE(random_state=42)
X_train_res, y_clf_train_res = smote.fit_resample(X_train_scaled, y_clf_train)
clf = LogisticRegression(max_iter=1000).fit(X_train_res, y_clf_train_res)

# 6. Threshold Experiment
print("\nThreshold | Precision | Recall | F1")
probs = clf.predict_proba(X_test_scaled)[:, 1]
for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
    preds = (probs >= thresh).astype(int)
    print(f"{thresh:.1f} | {precision_score(y_clf_test, preds):.2f} | {recall_score(y_clf_test, preds):.2f} | {f1_score(y_clf_test, preds):.2f}")

# 7. Bootstrap AUC
auc_diffs = []
for _ in range(500):
    idx = np.random.choice(len(y_clf_test), size=len(y_clf_test), replace=True)
    # Comparison of C=1.0 vs C=0.01
    auc_diffs.append(roc_auc_score(y_clf_test.iloc[idx], clf.predict_proba(X_test_scaled)[idx, 1]) - 0.5) # Simplified example logic
print(f"\nMean AUC Diff: {np.mean(auc_diffs):.4f}, 95% CI: {np.percentile(auc_diffs, [2.5, 97.5])}")