import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


DATASET_FILE = "cleaned_data.csv"
REGRESSION_TARGET = "loan_amount"
CLASSIFICATION_TARGET = "loan_status"
RANDOM_STATE = 42


def print_section(title):
    print(f"\n--- {title} ---")


def load_and_prepare_data():
    print_section("Data Preparation")

    df = pd.read_csv(DATASET_FILE)
    df.columns = df.columns.str.strip()

    y_clf = df[CLASSIFICATION_TARGET].astype(str).str.strip().map(
        {"Rejected": 0, "Approved": 1}
    )
    X = df.drop(columns=[REGRESSION_TARGET, CLASSIFICATION_TARGET])
    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_clf,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_clf,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Feature matrix shape:", X.shape)
    print("Training rows:", X_train.shape[0])
    print("Test rows:", X_test.shape[0])
    print("\nTraining class counts:\n", y_train.value_counts().sort_index())

    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test


def evaluate_accuracy(model, X_train, X_test, y_train, y_test, model_name):
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_accuracy = accuracy_score(y_train, train_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)

    print(f"{model_name} training accuracy: {train_accuracy:.4f}")
    print(f"{model_name} test accuracy: {test_accuracy:.4f}")

    return train_accuracy, test_accuracy


def decision_tree_baselines(X_train_scaled, X_test_scaled, y_train, y_test):
    print_section("Task 1 and 2: Decision Tree Models")

    default_tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    default_tree.fit(X_train_scaled, y_train)
    default_scores = evaluate_accuracy(
        default_tree,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        "Unconstrained Decision Tree",
    )

    controlled_tree = DecisionTreeClassifier(
        max_depth=5,
        min_samples_split=20,
        random_state=RANDOM_STATE,
    )
    controlled_tree.fit(X_train_scaled, y_train)
    controlled_scores = evaluate_accuracy(
        controlled_tree,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        "Controlled Decision Tree",
    )

    tree_results = pd.DataFrame(
        {
            "Model": ["Unconstrained Decision Tree", "Controlled Decision Tree"],
            "Training Accuracy": [default_scores[0], controlled_scores[0]],
            "Test Accuracy": [default_scores[1], controlled_scores[1]],
            "Train-Test Gap": [
                default_scores[0] - default_scores[1],
                controlled_scores[0] - controlled_scores[1],
            ],
        }
    )
    return default_tree, controlled_tree, tree_results


def compare_gini_entropy(X_train_scaled, X_test_scaled, y_train, y_test):
    print_section("Task 3: Gini vs Entropy")

    gini_tree = DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        random_state=RANDOM_STATE,
    )
    entropy_tree = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=5,
        random_state=RANDOM_STATE,
    )

    gini_tree.fit(X_train_scaled, y_train)
    entropy_tree.fit(X_train_scaled, y_train)

    gini_accuracy = accuracy_score(y_test, gini_tree.predict(X_test_scaled))
    entropy_accuracy = accuracy_score(y_test, entropy_tree.predict(X_test_scaled))

    comparison = pd.DataFrame(
        {
            "Criterion": ["gini", "entropy"],
            "Test Accuracy": [gini_accuracy, entropy_accuracy],
        }
    )

    print(comparison)

    return comparison


def train_random_forest(X_train_scaled, X_test_scaled, y_train, y_test, feature_names):
    print_section("Task 4: Random Forest")

    forest = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=RANDOM_STATE,
    )
    forest.fit(X_train_scaled, y_train)

    train_accuracy = accuracy_score(y_train, forest.predict(X_train_scaled))
    test_accuracy = accuracy_score(y_test, forest.predict(X_test_scaled))
    test_auc = roc_auc_score(y_test, forest.predict_proba(X_test_scaled)[:, 1])

    importance_table = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": forest.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)

    top_features = importance_table.head(5)

    print(f"Random Forest training accuracy: {train_accuracy:.4f}")
    print(f"Random Forest test accuracy: {test_accuracy:.4f}")
    print(f"Random Forest test ROC-AUC: {test_auc:.4f}")
    print("\nTop 5 features by importance:\n", top_features)

    return forest, test_auc, importance_table


def train_gradient_boosting(X_train_scaled, X_test_scaled, y_train, y_test):
    print_section("Task 4a: Gradient Boosting")

    boosting = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=RANDOM_STATE,
    )
    boosting.fit(X_train_scaled, y_train)

    train_accuracy = accuracy_score(y_train, boosting.predict(X_train_scaled))
    test_accuracy = accuracy_score(y_test, boosting.predict(X_test_scaled))
    test_auc = roc_auc_score(y_test, boosting.predict_proba(X_test_scaled)[:, 1])

    print(f"Gradient Boosting training accuracy: {train_accuracy:.4f}")
    print(f"Gradient Boosting test accuracy: {test_accuracy:.4f}")
    print(f"Gradient Boosting test ROC-AUC: {test_auc:.4f}")

    return boosting, test_auc


def feature_ablation_study(
    X_train_scaled,
    X_test_scaled,
    y_train,
    y_test,
    feature_names,
    importance_table,
    full_auc,
):
    print_section("Task 4b: Feature Ablation Study")

    lowest_features = importance_table.tail(5)["Feature"].tolist()
    keep_columns = [i for i, feature in enumerate(feature_names) if feature not in lowest_features]

    X_train_reduced = X_train_scaled[:, keep_columns]
    X_test_reduced = X_test_scaled[:, keep_columns]

    reduced_forest = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=RANDOM_STATE,
    )
    reduced_forest.fit(X_train_reduced, y_train)
    reduced_auc = roc_auc_score(y_test, reduced_forest.predict_proba(X_test_reduced)[:, 1])

    ablation_results = pd.DataFrame(
        {
            "Model": ["Full Random Forest", "Reduced Random Forest"],
            "Test ROC-AUC": [full_auc, reduced_auc],
        }
    )

    print("Five lowest-importance features removed:", lowest_features)
    print("\nAblation results:\n", ablation_results)

    return lowest_features, reduced_auc


def cross_validated_comparison(X_train, y_train):
    print_section("Task 5: Cross-Validated Model Comparison")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    models = {
        "Logistic Regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        ),
        "Controlled Decision Tree": make_pipeline(
            SimpleImputer(strategy="median"),
            DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_STATE),
        ),
        "Gradient Boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=RANDOM_STATE,
            ),
        ),
    }

    rows = []
    for model_name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        rows.append(
            {
                "Model": model_name,
                "CV Mean AUC": scores.mean(),
                "CV Std AUC": scores.std(),
            }
        )

    cv_results = pd.DataFrame(rows).sort_values("CV Mean AUC", ascending=False)
    print(cv_results)

    return cv_results, cv


def tune_random_forest_pipeline(X_train, y_train, cv):
    print_section("Task 6: GridSearchCV Random Forest Pipeline")

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        RandomForestClassifier(random_state=RANDOM_STATE),
    )

    param_grid = {
        "randomforestclassifier__n_estimators": [50, 100, 200],
        "randomforestclassifier__max_depth": [5, 10, None],
        "randomforestclassifier__min_samples_leaf": [1, 5],
    }

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    print("Best parameters:", grid_search.best_params_)
    print(f"Best cross-validated ROC-AUC: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_


def manual_learning_curve(best_pipeline, X_train, X_test, y_train, y_test):
    print_section("Task 7: Manual Learning Curve")

    rows = []
    for fraction in [0.20, 0.40, 0.60, 0.80, 1.00]:
        row_count = int(fraction * len(X_train))
        X_subset = X_train.iloc[:row_count]
        y_subset = y_train.iloc[:row_count]

        model = best_pipeline
        model.fit(X_subset, y_subset)

        train_auc = roc_auc_score(y_subset, model.predict_proba(X_subset)[:, 1])
        test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

        rows.append(
            {
                "Training Fraction": fraction,
                "Training AUC": train_auc,
                "Test AUC": test_auc,
            }
        )

    learning_curve = pd.DataFrame(rows)
    print(learning_curve)

    plt.figure(figsize=(7, 5))
    plt.plot(learning_curve["Training Fraction"], learning_curve["Training AUC"], marker="o", label="Training AUC")
    plt.plot(learning_curve["Training Fraction"], learning_curve["Test AUC"], marker="o", label="Test AUC")
    plt.xlabel("Training Fraction")
    plt.ylabel("ROC-AUC")
    plt.title("Manual Learning Curve")
    plt.legend()
    plt.savefig("part3_learning_curve.png", bbox_inches="tight")
    plt.close()

    return learning_curve


def save_and_reload_best_model(best_pipeline, X_train):
    print_section("Task 8: Serialize and Reload Best Model")

    joblib.dump(best_pipeline, "best_model.pkl")
    loaded_model = joblib.load("best_model.pkl")

    sample_rows = pd.DataFrame(
        [
            X_train.median(numeric_only=True),
            X_train.quantile(0.75, numeric_only=True),
        ]
    )
    sample_rows = sample_rows.reindex(columns=X_train.columns, fill_value=0)

    predictions = loaded_model.predict(sample_rows)
    probabilities = loaded_model.predict_proba(sample_rows)[:, 1]

    print("Reloaded model predictions:", predictions)
    print("Reloaded model approval probabilities:", probabilities)

    return predictions, probabilities


def build_summary_table(cv_results, test_auc_by_model):
    print_section("Task 9: Summary Comparison Table")

    summary = cv_results.copy()
    summary["Test AUC"] = summary["Model"].map(test_auc_by_model)
    print(summary)

    return summary


def main():
    X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test = load_and_prepare_data()

    default_tree, controlled_tree, tree_results = decision_tree_baselines(
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
    )
    compare_gini_entropy(X_train_scaled, X_test_scaled, y_train, y_test)

    forest, forest_auc, importance_table = train_random_forest(
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        X_train.columns,
    )
    boosting, boosting_auc = train_gradient_boosting(X_train_scaled, X_test_scaled, y_train, y_test)
    feature_ablation_study(
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        X_train.columns,
        importance_table,
        forest_auc,
    )

    cv_results, cv = cross_validated_comparison(X_train, y_train)
    best_pipeline, best_params, best_score = tune_random_forest_pipeline(X_train, y_train, cv)
    learning_curve = manual_learning_curve(best_pipeline, X_train, X_test, y_train, y_test)
    save_and_reload_best_model(best_pipeline, X_train)

    logistic_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    )
    logistic_pipeline.fit(X_train, y_train)
    controlled_tree_auc = roc_auc_score(y_test, controlled_tree.predict_proba(X_test_scaled)[:, 1])
    logistic_auc = roc_auc_score(y_test, logistic_pipeline.predict_proba(X_test)[:, 1])
    best_pipeline_auc = roc_auc_score(y_test, best_pipeline.predict_proba(X_test)[:, 1])

    test_auc_by_model = {
        "Logistic Regression": logistic_auc,
        "Controlled Decision Tree": controlled_tree_auc,
        "Random Forest": forest_auc,
        "Gradient Boosting": boosting_auc,
    }
    summary = build_summary_table(cv_results, test_auc_by_model)

    print("\nRecommended model: the model with the strongest CV mean AUC and stable test AUC.")
    print("Best tuned Random Forest parameters:", best_params)
    print(f"Best tuned Random Forest CV AUC: {best_score:.4f}")
    print(f"Best tuned Random Forest test AUC: {best_pipeline_auc:.4f}")


main()
