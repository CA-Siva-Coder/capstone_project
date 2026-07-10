import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATASET_FILE = "cleaned_data.csv"
REGRESSION_TARGET = "loan_amount"
CLASSIFICATION_TARGET = "loan_status"
RANDOM_STATE = 42


def print_section(title):
    print(f"\n--- {title} ---")


def load_data():
    print_section("Task 1: Load Cleaned Dataset and Define Labels")

    df = pd.read_csv(DATASET_FILE)
    df.columns = df.columns.str.strip()

    y_reg = df[REGRESSION_TARGET]
    y_clf = df[CLASSIFICATION_TARGET].astype(str).str.strip().map(
        {"Rejected": 0, "Approved": 1}
    )

    X = df.drop(columns=[REGRESSION_TARGET, CLASSIFICATION_TARGET])

    print("Dataset shape:", df.shape)
    print(f"Regression label: {REGRESSION_TARGET}")
    print(f"Classification label: {CLASSIFICATION_TARGET} (Rejected = 0, Approved = 1)")
    print("\nClassification label counts:\n", y_clf.value_counts())

    return X, y_reg, y_clf


def encode_features(X):
    print_section("Task 2: Encode Categorical Features")

    categorical_columns = X.select_dtypes(include=["object", "category"]).columns.tolist()
    X_encoded = pd.get_dummies(X, columns=categorical_columns, drop_first=True)

    print("Categorical columns encoded:", categorical_columns)
    print("Encoded feature matrix shape:", X_encoded.shape)

    return X_encoded


def split_and_scale(X, y_reg, y_clf):
    print_section("Task 3: Leak-Free Train-Test Split and Scaling")

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X,
        y_reg,
        y_clf,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_clf,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training feature shape:", X_train_scaled.shape)
    print("Test feature shape:", X_test_scaled.shape)
    print("\nScaler was fitted only on the training features.")

    return X_train, X_test, X_train_scaled, X_test_scaled, y_reg_train, y_reg_test, y_clf_train, y_clf_test


def train_regression_models(X_train_scaled, X_test_scaled, y_train, y_test, feature_names):
    print_section("Task 4: Regression Models")

    linear_model = LinearRegression()
    linear_model.fit(X_train_scaled, y_train)
    linear_predictions = linear_model.predict(X_test_scaled)

    ridge_model = Ridge(alpha=1.0)
    ridge_model.fit(X_train_scaled, y_train)
    ridge_predictions = ridge_model.predict(X_test_scaled)

    regression_results = pd.DataFrame(
        {
            "Model": ["Linear Regression", "Ridge Regression"],
            "MSE": [
                mean_squared_error(y_test, linear_predictions),
                mean_squared_error(y_test, ridge_predictions),
            ],
            "R2": [
                r2_score(y_test, linear_predictions),
                r2_score(y_test, ridge_predictions),
            ],
        }
    )

    coefficients = pd.DataFrame(
        {
            "Feature": feature_names,
            "Coefficient": linear_model.coef_,
        }
    )
    coefficients["Abs_Coefficient"] = coefficients["Coefficient"].abs()
    top_coefficients = coefficients.sort_values("Abs_Coefficient", ascending=False).head(3)

    print("Regression comparison:\n", regression_results)
    print("\nLinear Regression coefficients:\n", coefficients.sort_values("Abs_Coefficient", ascending=False))
    print("\nTop 3 features by absolute coefficient:\n", top_coefficients)

    regression_results.to_csv("part2_regression_results.csv", index=False)
    coefficients.to_csv("part2_linear_coefficients.csv", index=False)

    return regression_results, coefficients, top_coefficients


def balance_training_data(X_train_scaled, y_train):
    print_section("Task 5: Class Imbalance Check")

    before_counts = y_train.value_counts().sort_index()
    minority_ratio = before_counts.min() / before_counts.sum()

    print("Training class counts before balancing:\n", before_counts)
    print(f"Minority class ratio: {minority_ratio:.2%}")

    if minority_ratio < 0.35:
        smote = SMOTE(random_state=RANDOM_STATE)
        X_balanced, y_balanced = smote.fit_resample(X_train_scaled, y_train)
        print("\nSMOTE applied because one class was below 35% of the training set.")
    else:
        X_balanced, y_balanced = X_train_scaled, y_train
        print("\nSMOTE was not required because both classes were reasonably represented.")

    after_counts = pd.Series(y_balanced).value_counts().sort_index()
    print("\nTraining class counts after balancing decision:\n", after_counts)

    return X_balanced, y_balanced, before_counts, after_counts


def train_logistic_model(X_train, y_train, C=1.0):
    model = LogisticRegression(C=C, max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


def evaluate_classifier(model, X_test_scaled, y_test, model_name):
    predicted_labels = model.predict(X_test_scaled)
    predicted_probabilities = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predicted_labels),
        "Precision": precision_score(y_test, predicted_labels),
        "Recall": recall_score(y_test, predicted_labels),
        "F1": f1_score(y_test, predicted_labels),
        "AUC": roc_auc_score(y_test, predicted_probabilities),
    }

    print(f"\n{model_name} confusion matrix:\n", confusion_matrix(y_test, predicted_labels))
    print(f"\n{model_name} classification report:\n", classification_report(y_test, predicted_labels))
    print(f"{model_name} AUC: {metrics['AUC']:.4f}")

    return metrics, predicted_probabilities


def plot_roc_curve(y_test, probabilities, auc_value):
    fpr, tpr, _ = roc_curve(y_test, probabilities)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc_value:.2f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: Logistic Regression")
    plt.legend(loc="lower right")
    plt.savefig("part2_roc_curve.png", bbox_inches="tight")
    plt.close()


def threshold_sensitivity(y_test, probabilities):
    print_section("Task 6: Decision Threshold Sensitivity")

    rows = []
    for threshold in [0.30, 0.40, 0.50, 0.60, 0.70]:
        predicted_labels = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "Threshold": threshold,
                "Precision": precision_score(y_test, predicted_labels),
                "Recall": recall_score(y_test, predicted_labels),
                "F1": f1_score(y_test, predicted_labels),
            }
        )

    threshold_results = pd.DataFrame(rows)
    best_threshold = threshold_results.loc[threshold_results["F1"].idxmax()]

    print(threshold_results)
    print(
        f"\nBest threshold by F1: {best_threshold['Threshold']:.2f} "
        f"(F1 = {best_threshold['F1']:.4f})"
    )

    plt.figure(figsize=(7, 5))
    plt.plot(threshold_results["Threshold"], threshold_results["Precision"], marker="o", label="Precision")
    plt.plot(threshold_results["Threshold"], threshold_results["Recall"], marker="o", label="Recall")
    plt.plot(threshold_results["Threshold"], threshold_results["F1"], marker="o", label="F1")
    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.title("Threshold Sensitivity")
    plt.legend()
    plt.savefig("part2_threshold_tradeoff.png", bbox_inches="tight")
    plt.close()

    threshold_results.to_csv("part2_threshold_results.csv", index=False)

    return threshold_results, best_threshold


def bootstrap_auc_difference(y_test, baseline_probabilities, regularized_probabilities):
    print_section("Task 7: Bootstrap AUC Difference")

    y_test_array = np.array(y_test)
    rng = np.random.default_rng(RANDOM_STATE)
    auc_differences = []

    for _ in range(500):
        sample_index = rng.choice(len(y_test_array), size=len(y_test_array), replace=True)
        sample_y = y_test_array[sample_index]

        if len(np.unique(sample_y)) < 2:
            continue

        baseline_auc = roc_auc_score(sample_y, baseline_probabilities[sample_index])
        regularized_auc = roc_auc_score(sample_y, regularized_probabilities[sample_index])
        auc_differences.append(baseline_auc - regularized_auc)

    ci_low, ci_high = np.percentile(auc_differences, [2.5, 97.5])
    mean_difference = np.mean(auc_differences)

    print(f"Mean AUC difference: {mean_difference:.4f}")
    print(f"95% confidence interval: [{ci_low:.4f}, {ci_high:.4f}]")

    return mean_difference, ci_low, ci_high


def main():
    X, y_reg, y_clf = load_data()
    X_encoded = encode_features(X)

    (
        X_train,
        X_test,
        X_train_scaled,
        X_test_scaled,
        y_reg_train,
        y_reg_test,
        y_clf_train,
        y_clf_test,
    ) = split_and_scale(X_encoded, y_reg, y_clf)

    train_regression_models(
        X_train_scaled,
        X_test_scaled,
        y_reg_train,
        y_reg_test,
        X_train.columns,
    )

    X_train_balanced, y_train_balanced, before_counts, after_counts = balance_training_data(
        X_train_scaled,
        y_clf_train,
    )

    baseline_model = train_logistic_model(X_train_balanced, y_train_balanced, C=1.0)
    baseline_metrics, baseline_probabilities = evaluate_classifier(
        baseline_model,
        X_test_scaled,
        y_clf_test,
        "Logistic Regression C=1.0",
    )

    plot_roc_curve(y_clf_test, baseline_probabilities, baseline_metrics["AUC"])
    threshold_sensitivity(y_clf_test, baseline_probabilities)

    regularized_model = train_logistic_model(X_train_balanced, y_train_balanced, C=0.01)
    regularized_metrics, regularized_probabilities = evaluate_classifier(
        regularized_model,
        X_test_scaled,
        y_clf_test,
        "Logistic Regression C=0.01",
    )

    classification_comparison = pd.DataFrame([baseline_metrics, regularized_metrics])
    print("\nLogistic regression regularization comparison:\n", classification_comparison)
    classification_comparison.to_csv("part2_classification_comparison.csv", index=False)

    bootstrap_auc_difference(y_clf_test, baseline_probabilities, regularized_probabilities)


main()
