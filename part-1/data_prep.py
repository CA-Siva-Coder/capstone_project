import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# Task 1: Data Acquisition
# ==========================================
print("--- Task 1: Basic Inspection ---")
df = pd.read_csv('loan_approval_dataset.csv')
df_original = df.copy() # Saving a raw copy specifically for Task 9a calculations later

print("First 5 rows:\n", df.head())
print("\nData Types:\n", df.dtypes)
print("\nDataFrame Shape:", df.shape)

# ==========================================
# Task 2: Null Value Analysis
# ==========================================
print("\n--- Task 2: Null Value Analysis ---")
null_counts = df.isnull().sum()
null_percentages = (null_counts / df.shape[0]) * 100
print("Null Percentages:\n", null_percentages)

columns_over_20 = null_percentages[null_percentages > 20].index.tolist()
print("\nColumns exceeding 20% null rate:", columns_over_20)

# Fill numeric columns below 20% nulls with median
numeric_cols_raw = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols_raw:
    if null_percentages[col] <= 20:
        df[col] = df[col].fillna(df[col].median())

# ==========================================
# Task 3: Duplicate Detection and Removal
# ==========================================
print("\n--- Task 3: Duplicate Detection ---")
duplicate_count = df.duplicated().sum()
print(f"Number of duplicate rows found: {duplicate_count}")
df = df.drop_duplicates()
print(f"Shape after duplicate removal: {df.shape}")

# ==========================================
# Task 4: Data Type Correction
# ==========================================
print("\n--- Task 4: Data Type Correction ---")
memory_before = df.memory_usage(deep=True).sum()

# Convert object/string column to category
# Automatically finding a categorical column (like employment_type)
cat_cols = df.select_dtypes(include=['object']).columns
if len(cat_cols) > 0:
    cat_col = cat_cols[0]
    df[cat_col] = df[cat_col].astype('category')
else:
    cat_col = None # Fallback if no string columns exist

memory_after = df.memory_usage(deep=True).sum()
print(f"Memory usage before conversion: {memory_before} bytes")
print(f"Memory usage after conversion:  {memory_after} bytes")

# ==========================================
# Task 5: Descriptive Statistics & Skewness
# ==========================================
print("\n--- Task 5: Descriptive Statistics ---")
numeric_cols = df.select_dtypes(include=[np.number]).columns
print(df[numeric_cols].describe())

skewness = df[numeric_cols].skew()
highest_skew_col = skewness.abs().idxmax()
print(f"\nColumn with highest absolute skewness: {highest_skew_col} (Skew: {skewness[highest_skew_col]:.4f})")

# ==========================================
# Task 6: Outlier Detection with IQR
# ==========================================
print("\n--- Task 6: Outlier Detection (IQR) ---")
cols_for_iqr = numeric_cols[:2] if len(numeric_cols) >= 2 else numeric_cols
for col in cols_for_iqr:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers_count = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
    print(f"{col}: {outliers_count} rows fall outside bounds")

# ==========================================
# Task 7: Visualizations
# ==========================================
print("\n--- Task 7: Generating Visualizations (Check your folder for images) ---")

# 1. Line plot
plt.figure(figsize=(10, 4))
plt.plot(df.index, df[numeric_cols[0]], alpha=0.7)
plt.title(f"Line Plot of {numeric_cols[0]}")
plt.xlabel("Index")
plt.ylabel(numeric_cols[0])
plt.savefig('1_line_plot.png', bbox_inches='tight')
plt.close()

# 2. Bar chart
if cat_col:
    plt.figure(figsize=(8, 5))
    df.groupby(cat_col)[numeric_cols[0]].mean().plot.bar(color='skyblue')
    plt.title(f"Mean of {numeric_cols[0]} by {cat_col}")
    plt.xlabel(cat_col)
    plt.ylabel(f"Mean {numeric_cols[0]}")
    plt.xticks(rotation=45)
    plt.savefig('2_bar_chart.png', bbox_inches='tight')
    plt.close()

# 3. Histogram of most skewed column
plt.figure(figsize=(8, 5))
sns.histplot(df[highest_skew_col], bins=20, kde=True)
plt.title(f"Histogram of {highest_skew_col}")
plt.xlabel(highest_skew_col)
plt.ylabel("Frequency")
plt.savefig('3_histogram.png', bbox_inches='tight')
plt.close()

# 4. Scatter plot
plt.figure(figsize=(8, 5))
if len(numeric_cols) > 1:
    sns.scatterplot(x=df[numeric_cols[0]], y=df[numeric_cols[1]], alpha=0.5)
    plt.title(f"Scatter Plot: {numeric_cols[0]} vs {numeric_cols[1]}")
    plt.xlabel(numeric_cols[0])
    plt.ylabel(numeric_cols[1])
    plt.savefig('4_scatter_plot.png', bbox_inches='tight')
    plt.close()

# 5. Box plot
if cat_col:
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df[cat_col], y=df[numeric_cols[0]])
    plt.title(f"Box Plot of {numeric_cols[0]} by {cat_col}")
    plt.xlabel(cat_col)
    plt.ylabel(numeric_cols[0])
    plt.xticks(rotation=45)
    plt.savefig('5_box_plot.png', bbox_inches='tight')
    plt.close()

# ==========================================
# Task 8: Correlation Heat Map
# ==========================================
print("\n--- Task 8: Correlation Heat Map ---")
plt.figure(figsize=(10, 8))
pearson_corr = df[numeric_cols].corr()
sns.heatmap(pearson_corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt='.2f')
plt.title("Pearson Correlation Heatmap")
plt.savefig('6_correlation_heatmap.png', bbox_inches='tight')
plt.close()

# ==========================================
# Task 9a: Imputation Strategy Comparison
# ==========================================
print("\n--- Task 9a: Imputation Strategy Comparison ---")
# Get top 2 highest absolute skewness columns
top_2_skewed = skewness.abs().sort_values(ascending=False).index[:2]

# Compute mean and median BEFORE imputation (using our original raw copy)
for col in top_2_skewed:
    raw_mean = df_original[col].mean()
    raw_median = df_original[col].median()
    print(f"{col} (Pre-Imputation) - Mean: {raw_mean:.2f} | Median: {raw_median:.2f}")

# Re-apply median imputation specifically for these two columns to ensure compliance
for col in top_2_skewed:
    df[col] = df[col].fillna(df[col].median())

# Confirm no nulls remain in these two columns
print("\nNulls remaining in top 2 skewed columns after imputation:")
print(df[top_2_skewed].isnull().sum())

# ==========================================
# Task 9b: Spearman Rank Correlation
# ==========================================
print("\n--- Task 9b: Spearman Rank Correlation ---")
spearman_corr = df[numeric_cols].corr(method='spearman')

# Compute absolute difference
diff_matrix = (spearman_corr - pearson_corr).abs()
# Extract upper triangle to avoid self-correlations and duplicates
upper_tri = diff_matrix.where(np.triu(np.ones(diff_matrix.shape), k=1).astype(bool))
top_3_diffs = upper_tri.unstack().dropna().sort_values(ascending=False).head(3)

print("Top 3 Column Pairs with Largest |Spearman - Pearson| Difference:")
print(top_3_diffs)

# ==========================================
# Task 9c: Grouped Aggregation
# ==========================================
print("\n--- Task 9c: Grouped Aggregation ---")
if cat_col:
    grouped_agg = df.groupby(cat_col)[numeric_cols[0]].agg(['mean', 'std', 'count'])
    print(f"Grouped Aggregation of {numeric_cols[0]} by {cat_col}:\n")
    print(grouped_agg)

# ==========================================
# Task 10: Save Cleaned Dataset
# ==========================================
print("\n--- Task 10: Saving Data ---")
df.to_csv('cleaned_data.csv', index=False)
print("Dataset successfully saved as 'cleaned_data.csv'")