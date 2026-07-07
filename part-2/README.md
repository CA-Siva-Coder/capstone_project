**Project Overview:**
As a CA Final student, I have modeled this credit risk analysis to reflect concurrent bank audit procedures. By predicting loan defaults, we can proactively identify non-performing assets (NPAs).

**Key Decisions:**

1. **Data Prep:** I separated the data into a training set and a test set before scaling. This is critical because if the computer "sees" the test data while learning, it cheats (data leakage), leading to unrealistic results.

2. **Encoding:** I used "One-Hot Encoding" for non-numeric categories. This prevents the model from thinking categories like "City A" or "City B" have a numeric rank (like 1 vs 2), which would confuse the math.

3. **Balancing:** I used SMOTE to balance the data. In banking, defaults are rare, so without this, the model would be biased and ignore the risk cases we need to catch.

**Results Summary:**
**Regression (Loan Amount Prediction):** The models performed well with an R² of 0.85. Comparing Linear Regression to Ridge Regression showed no major difference, indicating the data is stable and doesn't require extreme penalty adjustments.

**Classification (Risk Prediction):**

1. **Priority:** For a bank audit, Recall is my priority. It is much better to double-check a safe loan (False Positive) than to accidentally ignore a loan that might default (False Negative).

2. **Threshold:** I chose a threshold of 0.4. This makes the model more "cautious," flagging more loans for review so we don't miss potential risks.

**Final Metrics Table:**

| Metric | Result |
| :--- | :--- |
| **MSE** | 11,761,020,351,994.63 |
| **R²** | 0.85 |
| **F1-Max Threshold** | 0.4 |
| **Mean AUC Diff** | 0.4788 |
