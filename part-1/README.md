# Part 1: Data Cleaning and Exploratory Analysis

I chose this loan approval dataset because, as a CA student, I have been exposed to banking and loan-related data through bank audits. The dataset is suitable for this project because it contains applicant details like income, loan amount, loan term, CIBIL score, asset values, education, employment status, and loan approval status.

First, I loaded the dataset using `pd.read_csv()` and checked the first five rows, data types, and shape of the data. This helped me understand the structure of the file before doing any cleaning.

Next, I checked missing values using `isnull().sum()` and also calculated the missing percentage for every column. For numeric columns with less than 20% missing values, I used the median for filling missing values. I chose the median because financial columns like income, loan amount, and asset values can have extreme values, and the median is less affected by such outliers than the mean.

I then checked duplicate rows using `duplicated().sum()` and removed duplicates using `drop_duplicates()`. I also compared the null percentages before and after duplicate removal to see whether removing duplicates changed the missing-value picture.

For data type correction, I checked whether important numeric columns were stored properly. I also converted repeated text columns like `education`, `self_employed`, and `loan_status` into category type. This helps reduce memory usage and represents repeated labels more clearly.

After cleaning, I studied the numeric columns using descriptive statistics and skewness. Skewness shows whether the data is stretched more to the left or right. If a column is positively skewed, the mean can be pulled upward by large values. If it is negatively skewed, the mean can be pulled downward. This is another reason why median is safer for missing-value treatment.

I used the IQR method to detect outliers in `income_annum` and `loan_amount`. I did not remove the outliers in Part 1 because high income or high loan amounts may still be valid in a loan dataset. These can be handled later during modelling if needed.

I created the required visualizations: a line plot, bar chart, histogram, scatter plot, box plot, and correlation heatmap. The scatter plot helps compare income and loan amount, while the box plot helps compare CIBIL score across loan status. The heatmap helps identify strongly related numeric variables.

I also compared Pearson and Spearman correlations. Pearson is useful for linear relationships, while Spearman is useful when the relationship is monotonic but not perfectly linear.

Finally, I grouped the data by `loan_status` and summarized `cibil_score` using mean, standard deviation, and count. This helps show whether approved and rejected applicants have different credit-score patterns.

The cleaned dataset is saved as:

```text
cleaned_data.csv
```

This file will be used in the next parts of the project.
