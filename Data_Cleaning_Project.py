# ============================================
# DATA CLEANING AND VISUALIZATION PROJECT
# ============================================

# STEP 1: Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("Libraries imported successfully!")


# STEP 2: Create Output Folder

os.makedirs("output", exist_ok=True)


# STEP 3: Load Dataset

df = pd.read_csv("dataset/student_data.csv")

original_rows = len(df)

print("\nOriginal Dataset:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nDataset Shape:")
print(df.shape)

print("\nStatistical Description:")
print(df.describe())


# STEP 4: Check Missing Values

print("\nMissing Values:")
print(df.isnull().sum())

missing_before = df.isnull().sum().sum()


# STEP 5: Handle Missing Values

# Fill numerical columns with mean

numeric_columns = df.select_dtypes(
    include=np.number
).columns

for column in numeric_columns:
    if df[column].notna().any():
        df[column] = df[column].fillna(
            df[column].mean()
        )

# Fill categorical columns with mode

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns

for column in categorical_columns:
    if df[column].notna().any():
        df[column] = df[column].fillna(
            df[column].mode()[0]
        )

print("\nMissing values handled successfully!")


# STEP 6: Remove Duplicate Records

duplicates = df.duplicated().sum()

print("\nDuplicate Records:", duplicates)

df.drop_duplicates(inplace=True)

print("Duplicate records removed!")


# STEP 7: Detect and Handle Outliers Using IQR

numeric_columns = df.select_dtypes(
    include=np.number
).columns

if len(numeric_columns) > 0:

    Q1 = df[numeric_columns].quantile(0.25)
    Q3 = df[numeric_columns].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outlier_condition = (
        (df[numeric_columns] < lower_limit) |
        (df[numeric_columns] > upper_limit)
    ).any(axis=1)

    outlier_count = outlier_condition.sum()

    print("\nOutliers Detected:", outlier_count)

    df = df[~outlier_condition].copy()

    print("Outliers handled successfully!")

else:
    outlier_count = 0
    print("No numerical columns available.")


# STEP 8: Display Cleaned Dataset

print("\nCleaned Dataset:")
print(df.head())

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:")
print(df.shape)


# STEP 9: Create Bar Chart

if "Gender" in df.columns and "Marks" in df.columns:

    plt.figure(figsize=(8, 5))

    sns.barplot(
        data=df,
        x="Gender",
        y="Marks"
    )

    plt.title("Student Marks by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Average Marks")

    plt.tight_layout()
    plt.savefig("output/bar_chart.png")
    plt.show()


# STEP 10: Create Histogram

if len(numeric_columns) > 0:

    column = "Marks"

    plt.figure(figsize=(8, 5))

    plt.hist(df[column].dropna(), bins=10)

    plt.title("Distribution of " + column)
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig("output/histogram.png")
    plt.show()


# STEP 11: Create Boxplot

if len(numeric_columns) > 0:

    plt.figure(figsize=(8, 5))

    sns.boxplot(data=df[numeric_columns])

    plt.title("Boxplot of Numerical Data")
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.savefig("output/boxplot.png")
    plt.show()


# STEP 12: Create Correlation Heatmap

if len(numeric_columns) > 1:

    plt.figure(figsize=(8, 6))

    correlation = df[numeric_columns].corr()

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm"
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()
    plt.savefig("output/heatmap.png")
    plt.show()


# STEP 13: Save Cleaned Dataset

df.to_csv(
    "output/cleaned_student_data.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")


# STEP 14: Generate Project Summary

with open("output/project_summary.txt", "w") as file:

    file.write("DATA CLEANING AND VISUALIZATION PROJECT\n")

    file.write(
        "\nOriginal Dataset Rows: " + str(original_rows)
    )

    file.write(
        "\nCleaned Dataset Rows: " + str(len(df))
    )

    file.write(
        "\nMissing Values Initially: " + str(missing_before)
    )

    file.write(
        "\nDuplicate Records Found: " + str(duplicates)
    )

    file.write(
        "\nOutliers Detected: " + str(outlier_count)
    )

    file.write(
        "\nRemaining Missing Values: " +
        str(df.isnull().sum().sum())
    )

    file.write("\n\nProject Completed Successfully!")


# STEP 15: Final Message

print("\n===================================")
print("PROJECT COMPLETED SUCCESSFULLY!")
print("===================================")

print("\nCheck the OUTPUT folder for:")

print("1. Cleaned Dataset")
print("2. Bar Chart")
print("3. Histogram")
print("4. Boxplot")
print("5. Heatmap")
print("6. Project Summary")