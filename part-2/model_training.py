import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, classification_report, confusion_matrix, roc_curve, roc_auc_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE

# Ensure working directory is the script folder
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# --- Task 1: Load and Define ---
df = pd.read_csv('cleaned_data.csv')
target_col = 'loan_amount'
y_reg = df[target_col]
y_clf = (y_reg > y_reg.median()).astype(int)
X = df.drop(columns=[target_col])

# --- Task 2: Encode ---
X = pd.get_dummies(X, drop_first=True)

# --- Task 3: Leak-free Split and Scaling ---
X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Task 4: Regression ---
lr = LinearRegression().fit(X_train_scaled, y_reg_train)
y_pred_reg = lr.predict(X_test_scaled)
print(f"Regression Metrics - MSE: {mean_squared_error(y_reg_test, y_pred_reg):.2f}, R²: {r2_score(y_reg_test, y_pred_reg):.2f}")
ridge = Ridge(alpha=1.0).fit(X_train_scaled, y_reg_train)
print(f"Ridge R²: {r2_score(y_reg_test, ridge.predict(X_test_scaled)):.2f}")

# --- Task 5: Classification ---
smote = SMOTE(random_state=42)
X_train_res, y_clf_train_res = smote.fit_resample(X_train_scaled, y_clf_train)
clf = LogisticRegression(max_iter=1000).fit(X_train_res, y_clf_train_res)
fpr, tpr, _ = roc_curve(y_clf_test, clf.predict_proba(X_test_scaled)[:, 1])
auc = roc_auc_score(y_clf_test, clf.predict_proba(X_test_scaled)[:, 1])

plt.figure()
plt.plot(fpr, tpr, label=f"AUC={auc:.2f}")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curve")
plt.savefig("roc_curve.png")
plt.close()

# --- Task 6: Threshold Sensitivity ---
probs = clf.predict_proba(X_test_scaled)[:, 1]
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
precs, recs = [], []
print("Threshold | Precision | Recall | F1")
for t in thresholds:
    p = (probs >= t).astype(int)
    precs.append(precision_score(y_clf_test, p))
    recs.append(recall_score(y_clf_test, p))
    print(f"{t} | {precs[-1]:.2f} | {recs[-1]:.2f} | {f1_score(y_clf_test, p):.2f}")

plt.figure()
plt.plot(thresholds, precs, label='Precision'); plt.plot(thresholds, recs, label='Recall')
plt.xlabel("Threshold"); plt.ylabel("Score"); plt.legend()
plt.savefig("threshold_tradeoff.png")
plt.close()

# --- Task 7: Bootstrap ---
clf_low = LogisticRegression(C=0.01, max_iter=1000).fit(X_train_res, y_clf_train_res)
probs_base = clf.predict_proba(X_test_scaled)[:, 1]
probs_low = clf_low.predict_proba(X_test_scaled)[:, 1]
diffs = [roc_auc_score(y_clf_test.iloc[i], probs_base[i]) - roc_auc_score(y_clf_test.iloc[i], probs_low[i]) 
         for i in [np.random.choice(len(y_clf_test), len(y_clf_test)) for _ in range(500)]]
print(f"Mean Diff: {np.mean(diffs):.4f}, 95% CI: {np.percentile(diffs, [2.5, 97.5])}")