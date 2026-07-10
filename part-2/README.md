# Part 2: Supervised Machine Learning Model

## Dataset and Label Definitions

The cleaned dataset from Part 1, `cleaned_data.csv`, is used for supervised machine learning.

For the regression model, the target variable is:

```python
y_reg = loan_amount
```

This is a continuous numeric variable, so it is suitable for Linear Regression and Ridge Regression.

For the classification model, the target variable is:

```python
y_clf = loan_status
```

The values are mapped as:

- `Rejected = 0`
- `Approved = 1`

I used `loan_status` as the classification target because it is a natural binary banking outcome and is more meaningful than creating an artificial class from the loan amount.

The feature matrix `X` excludes both `loan_amount` and `loan_status` to avoid target leakage.

## Encoding Categorical Variables

Categorical columns are encoded using one-hot encoding with `drop_first=True`.

This is suitable because columns such as `education` and `self_employed` do not have a reliable numeric order for modeling. One-hot encoding avoids creating a false ranking between categories. For example, label encoding could accidentally make a model treat one education category as mathematically greater than another, even when that relationship is not intended.

## Train-Test Split and Scaling

The dataset is split into training and test sets using:

```python
train_test_split(..., test_size=0.2, random_state=42)
```

The `StandardScaler` is fitted only on the training features:

```python
scaler.fit(X_train)
```

Then the same fitted scaler is used to transform both the training and test features.

This avoids data leakage. If the scaler were fitted on the full dataset, it would use information from the test set, such as its mean and standard deviation, during training. That would make the model evaluation less realistic.

## Regression Model: Linear Regression and Ridge Regression

The script trains:

- Linear Regression
- Ridge Regression with `alpha=1.0`

Both models are evaluated using:

- Mean Squared Error (MSE)
- R-squared (R2)

The script prints the regression comparison table and the Linear Regression coefficients.

The three features with the largest absolute coefficient values are identified. A large positive coefficient means that, after scaling, an increase in that feature is associated with an increase in the predicted loan amount. A large negative coefficient means that an increase in that feature is associated with a decrease in the predicted loan amount.

Ridge Regression can produce a different coefficient profile because it adds an L2 penalty. This penalty discourages very large coefficients and can make the model more stable when features are correlated. The `alpha` parameter controls the strength of this penalty. A higher alpha means stronger regularization.

## Classification Model: Logistic Regression

The script trains a Logistic Regression model to predict whether a loan is approved or rejected.

Before training, the script checks class balance using:

```python
y_clf_train.value_counts()
```

If one class is below 35% of the training data, SMOTE is applied only to the training set. This is important because applying SMOTE before the train-test split would leak synthetic information into the test set.

The model is evaluated using:

- confusion matrix,
- accuracy,
- precision,
- recall,
- F1 score,
- classification report,
- ROC curve,
- AUC score.

The ROC curve is saved as:

```text
part2_roc_curve.png
```

## Precision and Recall

Precision formula:

```text
Precision = TP / (TP + FP)
```

Recall formula:

```text
Recall = TP / (TP + FN)
```

In this loan approval context, recall for approved loans can be important because a false negative means a potentially eligible applicant is rejected. However, precision is also important because a false positive means approving a risky applicant. From a bank audit and risk-control perspective, precision may be slightly more important because incorrect approvals can lead to credit risk and possible loan defaults.

## AUC Interpretation

AUC measures how well the model separates the two classes across different decision thresholds.

An AUC close to 1 means the model separates approved and rejected loans very well. An AUC close to 0.5 means the model is not much better than random guessing.

## Decision Threshold Sensitivity

The script tests thresholds from 0.30 to 0.70:

```text
0.30, 0.40, 0.50, 0.60, 0.70
```

For each threshold, it calculates:

- precision,
- recall,
- F1 score.

The threshold with the highest F1 score is printed by the script. If the goal is to reduce risky approvals, the threshold can be raised to improve precision, but this may reduce recall. If the goal is to avoid rejecting eligible applicants, the threshold can be lowered to improve recall, but this may reduce precision.

## Regularization Experiment

A second Logistic Regression model is trained with:

```python
C = 0.01
```

This represents stronger regularization than the default `C=1.0`.

The script compares the two logistic models using:

- precision,
- recall,
- F1,
- AUC.

The comparison table is printed by the script.

In Logistic Regression, `C` controls the inverse strength of regularization. A smaller `C` means stronger regularization. Stronger regularization can reduce overfitting, but if it is too strong, it can also make the model underfit.

## Bootstrap Confidence Interval for AUC Difference

The script draws 500 bootstrap samples from the test set using replacement.

For each sample, it calculates:

```text
AUC difference = AUC of C=1.0 model - AUC of C=0.01 model
```

It then reports:

- mean AUC difference,
- 2.5th percentile,
- 97.5th percentile.

If the 95% confidence interval excludes zero, the difference between the two models is likely reliable. If the interval includes zero, the difference may not be stable across different samples.

## Files Produced

Running the script produces the required plots:

- `part2_roc_curve.png`
- `part2_threshold_tradeoff.png`

The remaining results are printed in the output window and can be copied into the final README after running the script.
