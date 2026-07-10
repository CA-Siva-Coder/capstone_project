import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


DATASET_FILE = "loan_approval_dataset.csv"
CLEANED_FILE = "cleaned_data.csv"

ID_COLUMNS = ["loan_id"]
PREFERRED_NUMERIC_COLUMNS = [
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]
PREFERRED_CATEGORY_COLUMNS = ["education", "self_employed", "loan_status"]


def print_section(title):
    print(f"\n--- {title} ---")


def load_dataset():
    print_section("Task 1: Basic Inspection")

    df = pd.read_csv(DATASET_FILE)
    original_df = df.copy()

    print("First 5 rows:\n", df.head())
    print("\nData Types:\n", df.dtypes)
    print("\nDataFrame Shape:", df.shape)

    return df, original_df


def clean_column_names(df):
    df.columns = df.columns.str.strip()
    return df


def handle_missing_values(df):
    print_section("Task 2: Null Value Analysis")

    null_counts = df.isnull().sum()
    null_percent = (null_counts / df.shape[0]) * 100

    print("Null Counts:\n", null_counts)
    print("\nNull Percentages:\n", null_percent)

    high_null_columns = null_percent[null_percent > 20].index.tolist()
    print("\nColumns exceeding 20% null rate:", high_null_columns)

    numeric_columns = df.select_dtypes(include=[np.number]).columns
    for column in numeric_columns:
        if null_percent[column] <= 20:
            df[column] = df[column].fillna(df[column].median())

    return df, null_percent


def remove_duplicates(df, null_percent_before):
    print_section("Task 3: Duplicate Detection")

    rows_before = df.shape[0]
    duplicate_count = df.duplicated().sum()

    df = df.drop_duplicates()
    rows_removed = rows_before - df.shape[0]

    null_percent_after = (df.isnull().sum() / df.shape[0]) * 100
    null_percent_change = null_percent_after - null_percent_before

    print(f"Number of duplicate rows found: {duplicate_count}")
    print(f"Rows removed: {rows_removed}")
    print(f"Shape after duplicate removal: {df.shape}")
    print("\nChange in null percentages after duplicate removal:\n", null_percent_change)

    return df


def correct_data_types(df):
    print_section("Task 4: Data Type Correction")

    memory_before = df.memory_usage(deep=True).sum()

    for column in PREFERRED_NUMERIC_COLUMNS:
        if column in df.columns and df[column].dtype == "object":
            df[column] = pd.to_numeric(df[column], errors="coerce")
            print(f"Converted {column} from object to numeric.")

    category_columns = [column for column in PREFERRED_CATEGORY_COLUMNS if column in df.columns]
    for column in category_columns:
        df[column] = df[column].astype("category")

    memory_after = df.memory_usage(deep=True).sum()

    print(f"Categorical columns converted: {category_columns}")
    print(f"Memory usage before conversion: {memory_before} bytes")
    print(f"Memory usage after conversion:  {memory_after} bytes")

    return df, category_columns


def get_analysis_columns(df, category_columns):
    numeric_columns = [
        column
        for column in PREFERRED_NUMERIC_COLUMNS
        if column in df.columns and pd.api.types.is_numeric_dtype(df[column])
    ]

    if not numeric_columns:
        numeric_columns = [
            column
            for column in df.select_dtypes(include=[np.number]).columns
            if column not in ID_COLUMNS
        ]

    category_column = "loan_status" if "loan_status" in category_columns else category_columns[0]

    return numeric_columns, category_column


def describe_numeric_data(df, numeric_columns):
    print_section("Task 5: Descriptive Statistics")

    print(df[numeric_columns].describe())

    skewness = df[numeric_columns].skew()
    most_skewed_column = skewness.abs().idxmax()

    print("\nSkewness by numeric column:\n", skewness)
    print(
        f"\nColumn with highest absolute skewness: {most_skewed_column} "
        f"(Skew: {skewness[most_skewed_column]:.4f})"
    )

    return skewness, most_skewed_column


def check_outliers(df):
    print_section("Task 6: Outlier Detection (IQR)")

    columns_to_check = ["income_annum", "loan_amount"]
    outlier_summary = {}

    for column in columns_to_check:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_count = ((df[column] < lower_bound) | (df[column] > upper_bound)).sum()

        outlier_summary[column] = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": outlier_count,
        }

        print(f"{column}")
        print(f"  Q1: {q1}")
        print(f"  Q3: {q3}")
        print(f"  IQR: {iqr}")
        print(f"  Lower bound: {lower_bound}")
        print(f"  Upper bound: {upper_bound}")
        print(f"  Outlier rows: {outlier_count}")

    return outlier_summary


def create_visualizations(df, most_skewed_column):
    print_section("Task 7: Generating Visualizations")

    plt.figure(figsize=(10, 4))
    plt.plot(df.index, df["loan_amount"], alpha=0.7)
    plt.title("Line Plot of Loan Amount by Row Index")
    plt.xlabel("Row Index")
    plt.ylabel("Loan Amount")
    plt.savefig("1_line_plot.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    df.groupby("loan_status")["loan_amount"].mean().plot.bar(color="skyblue")
    plt.title("Mean Loan Amount by Loan Status")
    plt.xlabel("Loan Status")
    plt.ylabel("Mean Loan Amount")
    plt.xticks(rotation=0)
    plt.savefig("2_bar_chart.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(df[most_skewed_column], bins=20, kde=True)
    plt.title(f"Histogram of {most_skewed_column}")
    plt.xlabel(most_skewed_column)
    plt.ylabel("Frequency")
    plt.savefig("3_histogram.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="income_annum", y="loan_amount", hue="loan_status", alpha=0.6)
    plt.title("Income vs Loan Amount")
    plt.xlabel("Annual Income")
    plt.ylabel("Loan Amount")
    plt.savefig("4_scatter_plot.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="loan_status", y="cibil_score")
    plt.title("CIBIL Score by Loan Status")
    plt.xlabel("Loan Status")
    plt.ylabel("CIBIL Score")
    plt.savefig("5_box_plot.png", bbox_inches="tight")
    plt.close()

    print("All five charts were saved in the current folder.")


def create_correlation_heatmap(df, numeric_columns):
    print_section("Task 8: Correlation Heat Map")

    pearson_corr = df[numeric_columns].corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(pearson_corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f")
    plt.title("Pearson Correlation Heatmap")
    plt.savefig("6_correlation_heatmap.png", bbox_inches="tight")
    plt.close()

    corr_pairs = pearson_corr.abs().where(
        np.triu(np.ones(pearson_corr.shape), k=1).astype(bool)
    )
    strongest_pair = corr_pairs.stack().idxmax()
    strongest_value = pearson_corr.loc[strongest_pair[0], strongest_pair[1]]

    print("Pearson correlation matrix:\n", pearson_corr)
    print(
        f"\nHighest absolute correlation pair: {strongest_pair[0]} and "
        f"{strongest_pair[1]} ({strongest_value:.4f})"
    )

    return pearson_corr, strongest_pair, strongest_value


def compare_imputation_strategy(df, original_df, skewness):
    print_section("Task 9a: Imputation Strategy Comparison")

    top_skewed_columns = skewness.abs().sort_values(ascending=False).index[:2]

    for column in top_skewed_columns:
        raw_mean = original_df[column].mean()
        raw_median = original_df[column].median()
        print(f"{column} (Pre-Imputation) - Mean: {raw_mean:.2f} | Median: {raw_median:.2f}")

    for column in top_skewed_columns:
        df[column] = df[column].fillna(df[column].median())

    print("\nNulls remaining in top 2 skewed columns after imputation:")
    print(df[top_skewed_columns].isnull().sum())

    return df, top_skewed_columns


def compare_correlation_methods(df, numeric_columns, pearson_corr):
    print_section("Task 9b: Spearman Rank Correlation")

    spearman_corr = df[numeric_columns].corr(method="spearman")
    difference_matrix = (spearman_corr - pearson_corr).abs()

    upper_triangle = difference_matrix.where(
        np.triu(np.ones(difference_matrix.shape), k=1).astype(bool)
    )
    top_differences = upper_triangle.stack().sort_values(ascending=False).head(3)

    print("Spearman correlation matrix:\n", spearman_corr)
    print("\nAbsolute difference table |Spearman - Pearson|:\n", difference_matrix)
    print("\nTop 3 Column Pairs with Largest |Spearman - Pearson| Difference:")
    print(top_differences)

    return spearman_corr, difference_matrix, top_differences


def summarize_by_category(df):
    print_section("Task 9c: Grouped Aggregation")

    grouped_summary = df.groupby("loan_status")["cibil_score"].agg(["mean", "std", "count"])

    highest_mean_group = grouped_summary["mean"].idxmax()
    highest_std_group = grouped_summary["std"].idxmax()
    mean_ratio = grouped_summary["mean"].max() / grouped_summary["mean"].min()

    print("Grouped Aggregation of CIBIL Score by Loan Status:\n")
    print(grouped_summary)
    print(f"\nGroup with highest mean: {highest_mean_group}")
    print(f"Group with highest standard deviation: {highest_std_group}")
    print(f"Highest mean / lowest mean ratio: {mean_ratio:.4f}")

    return grouped_summary, highest_mean_group, highest_std_group, mean_ratio


def save_cleaned_data(df):
    print_section("Task 10: Saving Data")

    df.to_csv(CLEANED_FILE, index=False)
    print(f"Dataset successfully saved as '{CLEANED_FILE}'")


def main():
    df, original_df = load_dataset()
    df = clean_column_names(df)
    original_df = clean_column_names(original_df)

    df, null_percent_before_duplicates = handle_missing_values(df)
    df = remove_duplicates(df, null_percent_before_duplicates)
    df, category_columns = correct_data_types(df)

    numeric_columns, category_column = get_analysis_columns(df, category_columns)
    print(f"\nNumeric columns used for analysis: {numeric_columns}")
    print(f"Categorical column selected for analysis: {category_column}")

    skewness, most_skewed_column = describe_numeric_data(df, numeric_columns)
    check_outliers(df)
    create_visualizations(df, most_skewed_column)

    pearson_corr, strongest_pair, strongest_value = create_correlation_heatmap(df, numeric_columns)
    compare_imputation_strategy(df, original_df, skewness)
    compare_correlation_methods(df, numeric_columns, pearson_corr)
    summarize_by_category(df)
    save_cleaned_data(df)


if __name__ == "__main__":
    main()
