# Part 3: Advanced Modeling

In Part 3, I built more advanced classification models to predict `loan_status`, where rejected loans are coded as `0` and approved loans are coded as `1`.

I first trained an unconstrained Decision Tree. This type of tree can easily overfit because it keeps splitting the training data until it captures too much detail. If training accuracy is very high but test accuracy is much lower, that is a sign of overfitting.

Then I trained a controlled Decision Tree using `max_depth=5` and `min_samples_split=20`. The depth limit stops the tree from becoming too deep, and `min_samples_split` avoids making splits on very small groups. This usually reduces overfitting, though it may slightly reduce training accuracy.

I also compared Gini and Entropy as splitting criteria. Gini is calculated as `1 - sum(pi^2)`, while Entropy is calculated as `-sum(pi * log2(pi))`. If Gini is 0, it means the node is pure and all records in that node belong to one class.

Next, I trained a Random Forest with 100 trees. Random Forest works by building many decision trees on different bootstrap samples and averaging their results. This reduces the high variance problem of a single decision tree. I also printed the top 5 important features. Feature importance in Random Forest shows how much a feature helped reduce impurity across the trees.

I then trained a Gradient Boosting model. Unlike Random Forest, boosting builds trees one after another, where each new tree tries to correct the mistakes of the previous ones.

For the feature ablation study, I removed the five least important features based on Random Forest importance and trained another Random Forest. I compared the full model AUC with the reduced model AUC. If the reduced model performs almost the same, those removed features may not be very useful. If the AUC drops, they were still contributing.

I compared Logistic Regression, Controlled Decision Tree, Random Forest, and Gradient Boosting using 5-fold cross-validation with ROC-AUC. Cross-validation is better than relying only on one train-test split because the model is tested on different parts of the data.

After that, I used GridSearchCV to tune the Random Forest inside a pipeline. The pipeline included median imputation, scaling, and Random Forest. The grid tested different values for number of trees, maximum depth, and minimum samples per leaf.

I also created a manual learning curve by training the best pipeline on 20%, 40%, 60%, 80%, and 100% of the training data. This helps show whether adding more data improves test AUC or whether the model has already reached a plateau.

Finally, I saved the best model pipeline using:

```python
joblib.dump(best_pipeline, "best_model.pkl")
```

I also reloaded the saved model and tested predictions on two sample rows to confirm that the saved file works properly.

The main files produced in this part are:

```text
best_model.pkl
part3_learning_curve.png
```
