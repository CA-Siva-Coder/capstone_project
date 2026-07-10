# Part 3: Advanced Modeling, Tuning, and Full ML Pipeline

## Objective

Part 3 builds more advanced classification models to predict loan approval status using the cleaned dataset from Part 1. The target variable is:

```python
loan_status
```

The values are mapped as:

- `Rejected = 0`
- `Approved = 1`

The regression target from Part 2, `loan_amount`, is removed from the feature matrix to avoid leakage.

## 1. Decision Tree Baseline

The first model is an unconstrained `DecisionTreeClassifier` with default settings, meaning `max_depth=None`.

The script reports:

- training accuracy,
- test accuracy,
- and the train-test gap.

If the training accuracy is very high but the test accuracy is much lower, the model shows signs of overfitting. Decision trees are high-variance models because they fit the training data greedily at each split and do not revisit earlier split decisions. This can make them very sensitive to the exact training sample.

## 2. Controlled Decision Tree

The second decision tree uses:

```python
max_depth=5
min_samples_split=20
```

`max_depth` limits how deep the tree can grow. This reduces variance but may increase bias.

`min_samples_split` prevents the model from splitting very small groups of observations. This helps avoid splits that are based on noise.

The controlled tree should usually have a smaller train-test gap than the unconstrained tree, even if its training accuracy is slightly lower.

## 3. Gini vs Entropy

Two decision trees are trained with `max_depth=5`:

- one using `criterion="gini"`,
- one using `criterion="entropy"`.

Gini impurity formula:

```text
Gini = 1 - sum(pi^2)
```

Entropy formula:

```text
Entropy = -sum(pi * log2(pi))
```

A node with `Gini = 0` is pure, meaning all samples in that node belong to the same class.

## 4. Random Forest

The Random Forest model uses:

```python
n_estimators=100
max_depth=10
random_state=42
```

The script reports:

- training accuracy,
- test accuracy,
- ROC-AUC,
- and the top 5 features by importance.

Random Forest feature importance is based on the average reduction in impurity caused by splits on each feature across all trees. This is different from a linear regression coefficient. A coefficient gives the direction and size of a linear relationship, while Random Forest importance shows how useful a feature was for making tree splits.

Random Forest uses bagging. Each tree is trained on a bootstrap sample, meaning rows are sampled with replacement from the training data. At each split, the tree also considers a random subset of features. This randomness makes the trees different from each other, and averaging their predictions reduces variance compared to a single deep decision tree.

## 4a. Gradient Boosting

The Gradient Boosting model uses:

```python
n_estimators=100
learning_rate=0.1
max_depth=3
random_state=42
```

It is evaluated using:

- training accuracy,
- test accuracy,
- ROC-AUC.

Gradient Boosting is also included in the cross-validated model comparison.

## 4b. Feature Ablation Study

The script identifies the 5 lowest-importance features from the Random Forest model.

Then it trains a second Random Forest with the same hyperparameters after removing those 5 features.

The script compares:

- full Random Forest test ROC-AUC,
- reduced Random Forest test ROC-AUC.

If the reduced model has similar or higher AUC, the removed features were likely uninformative or noisy. If AUC drops meaningfully, the removed features were contributing to prediction.

In production, a lower-dimensional model can be easier and cheaper to maintain, but simplification is only acceptable if the performance loss is small.

## 5. Cross-Validated Model Comparison

The script uses:

```python
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

and evaluates four models with ROC-AUC:

- Logistic Regression,
- Controlled Decision Tree,
- Random Forest,
- Gradient Boosting.

Cross-validation gives a more reliable estimate of model performance than a single train-test split because each model is tested across multiple validation folds instead of one fixed test split.

The cross-validation results are printed by the script.

## 6. Hyperparameter Tuning with GridSearchCV

The tuned model is a Random Forest inside a full sklearn pipeline:

```python
SimpleImputer(strategy="median")
StandardScaler()
RandomForestClassifier(random_state=42)
```

The parameter grid is:

```python
{
    "randomforestclassifier__n_estimators": [50, 100, 200],
    "randomforestclassifier__max_depth": [5, 10, None],
    "randomforestclassifier__min_samples_leaf": [1, 5],
}
```

This gives:

```text
3 x 3 x 2 = 18 configurations
```

With 5-fold cross-validation:

```text
18 x 5 = 90 model fits
```

Grid Search is exhaustive, so it tries every combination in the grid. This is thorough, but it can be slow. Randomized Search is faster for large search spaces because it tests only a sample of possible combinations.

The best GridSearchCV parameters and score are printed by the script.

## 7. Manual Learning Curve

The best pipeline from GridSearchCV is trained on five training-set fractions:

- 20%
- 40%
- 60%
- 80%
- 100%

For each training fraction, the script reports:

- training AUC,
- test AUC.

If training AUC decreases as the training set grows, that is common for high-variance models because small datasets are easier to overfit.

If test AUC increases as more data is added, the model may still be data-limited. If test AUC plateaus, the model may be limited more by model capacity or feature quality.

The learning curve plot is saved as:

```text
part3_learning_curve.png
```

## 8. Model Serialization

The best model pipeline is saved as:

```text
best_model.pkl
```

using:

```python
joblib.dump(best_pipeline, "best_model.pkl")
```

The script then reloads the model and predicts on two hand-crafted sample rows:

```python
loaded_model = joblib.load("best_model.pkl")
sample_rows = pd.DataFrame([
    X_train.median(numeric_only=True),
    X_train.quantile(0.75, numeric_only=True),
])
sample_rows = sample_rows.reindex(columns=X_train.columns, fill_value=0)
predictions = loaded_model.predict(sample_rows)
probabilities = loaded_model.predict_proba(sample_rows)[:, 1]
print(predictions)
print(probabilities)
```

This confirms that the saved model can be loaded and used again without retraining.

## 9. Summary Comparison Table

The script creates a summary table comparing:

- 5-fold CV mean AUC,
- 5-fold CV standard deviation,
- test-set AUC.

The summary table is printed by the script.

The recommended model should be the one with the strongest cross-validated AUC and stable test-set AUC. If two models perform similarly, the simpler or more explainable model may be preferred. For a banking-related project, model reliability and interpretability are important because loan decisions can have financial and compliance implications.

## Files Produced

Running the script produces:

- `best_model.pkl`
- `part3_learning_curve.png`

After running the script, use the printed values to fill in final numeric results in your main README.
