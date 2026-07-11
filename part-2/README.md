# Part 2: Supervised Machine Learning

In Part 2, I used the cleaned dataset from Part 1 to build both regression and classification models.

For regression, I selected `loan_amount` as the target because it is a continuous numeric value. For classification, I used `loan_status` because it is a natural binary outcome in this dataset. I mapped rejected loans to `0` and approved loans to `1`.

I removed both target columns from the feature data to avoid leakage. Categorical columns were handled using one-hot encoding with `drop_first=True`. I used one-hot encoding because columns like education and self-employment do not have a proper numeric order. If label encoding was used, the model might wrongly assume that one category is greater than another.

The data was split into training and testing sets using an 80:20 split. I fitted `StandardScaler` only on the training data and then used it to transform both training and test data. This is important because fitting the scaler on the full dataset would leak test-data information into training.

For regression, I trained Linear Regression and Ridge Regression. I evaluated both using MSE and R2. I also printed the Linear Regression coefficients and identified the features with the largest absolute coefficients. A large positive coefficient means that an increase in that scaled feature increases the predicted loan amount. A large negative coefficient means it reduces the predicted loan amount.

Ridge Regression was added because it controls large coefficients using regularization. The `alpha` value decides how strong that regularization is. Ridge can be useful when features are related to each other and the plain linear model becomes unstable.

For classification, I trained Logistic Regression. Before training, I checked class balance in the training data. If one class was below 35%, SMOTE was applied only on the training set. This avoids data leakage and helps the model learn from both classes.

The classification model was evaluated using confusion matrix, accuracy, precision, recall, F1 score, ROC curve, and AUC. Precision means how many predicted approvals were actually correct. Recall means how many actual approvals were correctly found.

In a loan approval case, both precision and recall matter. From a banking risk point of view, precision is important because wrongly approving risky applicants can lead to credit loss. Recall is also useful because rejecting good applicants is not ideal.

I also checked different decision thresholds from 0.30 to 0.70. This shows how precision, recall, and F1 change when the approval cutoff is moved. A lower threshold usually increases recall, while a higher threshold can improve precision.

Finally, I compared Logistic Regression with normal regularization (`C=1.0`) and stronger regularization (`C=0.01`). I also used bootstrapping to compare their AUC values and understand whether the difference between the two models is reliable.

The required plots produced in this part are:

```text
part2_roc_curve.png
part2_threshold_tradeoff.png
```
