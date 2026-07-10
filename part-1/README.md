# Loan Approval Dataset: Data Cleaning and Exploratory Analysis

I chose this loan approval dataset because, as a CA student, I have been exposed to banking and loan-related data through bank audits.

## Dataset Description

This project uses a loan approval dataset containing applicant and loan-related details such as number of dependents, education, self-employment status, annual income, requested loan amount, loan term, CIBIL score, asset values, and final loan approval status.

The goal of Part 1 is to inspect the raw dataset, clean it, understand missing values and duplicates, explore the distribution of important variables, and prepare a clean `cleaned_data.csv` file for later modeling work.

## 1. Data Loading and Basic Inspection

The dataset is loaded using:

```python
pd.read_csv("loan_approval_dataset.csv")
```

The script prints:

- the first five rows,
- the data type of each column,
- and the shape of the DataFrame.

This gives an initial understanding of the number of rows, number of columns, and whether any columns appear to have unsuitable data types.

## 2. Null Value Analysis

The script calculates both the count and percentage of missing values for every column using:

```python
df.isnull().sum()
(df.isnull().sum() / df.shape[0]) * 100
```

Columns with more than 20% missing values are reported. For numeric columns with 20% or fewer missing values, missing values are filled using the column median.

### Why Median Instead of Mean?

The median is used because financial variables such as income, loan amount, and asset values can be skewed. In a skewed distribution, the mean can be pulled toward extreme values, while the median remains more stable and usually represents the typical value better.

## 3. Duplicate Detection and Removal

Duplicate rows are counted using:

```python
df.duplicated().sum()
```

The script removes duplicate rows with:

```python
df.drop_duplicates()
```

It also reports how many rows were removed and compares the null percentages before and after duplicate removal. This is useful because removing duplicate rows can slightly change the missing-value percentage in each column.

## 4. Data Type Correction

The script checks important numeric columns and converts them with `pd.to_numeric()` if they were incorrectly stored as object columns.

It also converts repetitive string columns such as `education`, `self_employed`, and `loan_status` into category data type. This is useful because category columns usually consume less memory and better represent repeated labels.

Memory usage is printed before and after conversion using:

```python
df.memory_usage(deep=True).sum()
```

## 5. Descriptive Statistics and Skewness

The script calls:

```python
df[numeric_columns].describe()
```

It also calculates skewness for every numeric column.

Positive skew means the distribution has a longer right tail, often caused by a few unusually high values. Negative skew means the distribution has a longer left tail, often caused by a few unusually low values.

For imputation, skewness matters because:

- in a positively skewed column, the mean is pulled upward by extreme high values;
- in a negatively skewed column, the mean is pulled downward by extreme low values;
- in both cases, the median is usually a better central value than the mean.

## 6. Outlier Detection with IQR

The script performs IQR-based outlier detection for:

- `income_annum`
- `loan_amount`

For each column, it calculates Q1, Q3, IQR, lower bound, upper bound, and the number of rows outside the bounds.

Outliers are not removed in Part 1. They are only documented. This is because high income or large loan amounts may be valid real-world values, especially in a financial dataset. In Part 2, these values can be reviewed again and possibly capped or transformed if they negatively affect model performance.

## 7. Visualizations

The script produces all five required visualizations.

### Line Plot

The line plot shows `loan_amount` by row index. It helps show how loan amounts vary across records.

### Bar Chart

The bar chart compares the mean `loan_amount` across `loan_status` categories. This helps check whether approved and rejected loans differ in average loan amount.

### Histogram

The histogram is created for the most skewed numeric column identified in the skewness analysis. Its shape helps confirm whether the column is symmetric, positively skewed, or negatively skewed.

### Scatter Plot

The scatter plot compares `income_annum` and `loan_amount`, colored by `loan_status`. These two variables are expected to be related because applicants with higher annual income may qualify for higher loan amounts. The plot helps judge whether the relationship is positive, weak, strong, linear, or non-linear.

### Box Plot

The box plot compares `cibil_score` across `loan_status`. This is useful because CIBIL score is likely to be an important factor in loan approval. A visible difference in median CIBIL score between approved and rejected applicants would suggest that credit score carries predictive signal.

## 8. Correlation Heatmap

The script computes the Pearson correlation matrix using:

```python
df.corr()
```

It then visualizes the matrix using `sns.heatmap()` with annotations enabled.

The script also identifies the pair of numeric variables with the highest absolute correlation. A high correlation does not automatically mean one variable causes the other. For example, income and loan amount may be highly correlated because higher-income applicants are eligible for larger loans, but other factors such as employment type, asset value, bank policies, or credit score may also explain the relationship.

## 9a. Imputation Strategy Comparison

For the two numeric columns with the highest absolute skewness, the script prints the mean and median before imputation.

The median is chosen for imputation because skewed data can make the mean misleading:

- for positively skewed columns, the mean is pulled upward by extreme high values;
- for negatively skewed columns, the mean is pulled downward by extreme low values.

After applying median imputation, the script confirms that no null values remain in those two columns using `isnull().sum()`.

## 9b. Spearman Rank Correlation

The script computes Spearman correlation using:

```python
df.corr(method="spearman")
```

It prints:

- the Pearson correlation matrix,
- the Spearman correlation matrix,
- the absolute difference table `|Spearman - Pearson|`,
- and the three column pairs with the largest differences.

If Spearman correlation is stronger than Pearson correlation, the relationship may be monotonic but not perfectly linear. If Pearson is similar to or stronger than Spearman, the relationship is likely closer to linear.

For Part 2 feature-selection guidance, both measures should be considered. Pearson is useful for linear relationships, while Spearman is helpful when the relationship is consistent but non-linear.

## 9c. Grouped Aggregation

The script groups the data by `loan_status` and summarizes `cibil_score` using:

```python
df.groupby("loan_status")["cibil_score"].agg(["mean", "std", "count"])
```

It prints:

- the group with the highest mean,
- the group with the highest standard deviation,
- and the ratio of highest group mean to lowest group mean.

High within-group standard deviation can be a concern because it means the categorical feature alone may not predict the target reliably. The mean ratio helps judge whether the categorical grouping carries useful predictive signal.

## 10. Clean Dataset

The cleaned dataset is saved as:

```python
cleaned_data.csv
```

using:

```python
df.to_csv("cleaned_data.csv", index=False)
```

This cleaned file can be used in Parts 2 and 3 of the project.

## Files Produced

- `cleaned_data.csv`
- `1_line_plot.png`
- `2_bar_chart.png`
- `3_histogram.png`
- `4_scatter_plot.png`
- `5_box_plot.png`
- `6_correlation_heatmap.png`

## Submission Notes

The repository should contain:

- the Python script or notebook,
- the original dataset or instructions to download it,
- the generated `cleaned_data.csv`,
- all plot outputs,
- and this README file explaining each step and finding.
