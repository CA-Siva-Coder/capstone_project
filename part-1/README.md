This document outlines the data preparation and exploratory analysis for the loan approval prediction project, recorded on 09/11/25. As a CA Final student, I chose this dataset to model real-world bank audits and non-performing asset (NPA) prediction.

During the analysis of missing values, I compared the mean and median for the top two skewed columns before applying any imputation. Because the financial data exhibits positive skewness—meaning a long tail of high-value outliers pulls the mean artificially upward—the median proved to be a much more accurate representation of the central tendency. Therefore, I used median imputation for the missing values. I also retained the extreme outliers identified via IQR, since these edge cases are critical signals for default risk.

Exploratory visualizations confirmed the long-tailed distributions of the financial variables and highlighted distinct risk profiles across different applicant groups. The scatter plot showed a positive relationship between top financial metrics, and the correlation heatmap revealed strong links between applicant income and loan amounts (though this could also be explained by a third variable like career seniority). Comparing the correlation matrices, I identified three pairs with significant differences; I selected the Spearman rank correlation to guide the next phase's feature selection because it handles non-linear relationships and extreme financial outliers much better than the standard Pearson method. Finally, grouped aggregations showed high within-group standard deviation, meaning a single category isn't enough to predict outcomes, but the ratio of the highest to lowest group mean confirms the category still holds valuable predictive signal.

A) **Scope:**

1. Preparing a structured financial dataset for credit risk modeling
2. Handling missing data through median imputation and exploring edge cases
3. Visualizing data distributions and computing correlation metrics

B) **Limitations:**

1. Median imputation may over-smooth certain financial variations
2. Retaining extreme outliers might slow the convergence of some linear models
3. Pairwise correlation does not account for complex multi-variable interactions

C) **Others:**

1. All generated plots are saved directly to the repository folder
2. Terminal logs and workspace outputs are cleared for submission
3. The scripts remain entirely original to comply with academic standards