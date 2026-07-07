**Project Overview**

As a CA Final student, I modeled this credit risk analysis to simulate how banks identify non-performing assets (NPAs). My goal was to create a system that flags high-risk loans before they become a problem.

**How I Prepared the Data**

1. **Data Cleaning:** I prepared the data and defined "High Risk" loans as those with a value higher than the median.

2. **Smart Encoding:** For categories like cities, I used "One-Hot Encoding." This stops the model from mistakenly thinking that one city is "greater than" another city, which would confuse the math.

3. **Avoiding Cheating:** I split the data into training and test sets before scaling. If I had scaled the whole dataset at once, the model would have "peeked" at the test data, leading to fake, unrealistic results.

**Predicting Loan Values (Regression)**

I tested two models to predict loan amounts: a standard Linear Regression and a "Ridge" model. Both performed well with an R² score of 0.85, showing that the models are reliable and the data is stable. Ridge regression is a safer choice here as it adds a penalty to prevent the model from becoming too complex.

**Predicting Loan Risk (Classification)**

Balancing the Data: Since bank defaults are rare, I used SMOTE to generate balanced data. This ensures the model learns to identify risky loans effectively rather than just ignoring them.

Why Recall Matters: In banking, missing a risky loan (a "False Negative") is very expensive. Therefore, I prioritized Recall over Precision. I chose a threshold of 0.4, which makes the model more cautious and ensures we catch as many potential defaults as possible.

**Performance Check**

**Model Stability:** I ran a statistical test (Bootstrap) 500 times to see if the model's performance was just luck. The results show the model’s advantage is consistent and statistically reliable.

**Threshold Choice:** By setting the threshold at 0.4, I achieved an F1-score of 0.92, which is the best balance for this audit task.

**Conclusion**

The model successfully separates high-value and low-value loans with an AUC of 0.85. The results prove that the model is robust and ready for use in a real-world audit environment.