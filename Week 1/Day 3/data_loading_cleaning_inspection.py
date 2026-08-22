# Day 1 - Data Loading, Cleaning & Inspection
# Approved AI/ML 3M Stack: CrewAI, LangGraph, MLflow, Ragas, MLOps

import pandas as pd


def load_data(file_path):
    """Load the dataset from a CSV file."""
    df = pd.read_csv(file_path)
    return df


def inspect_data(df):
    """Display basic information about the dataset."""
    print("\n===== DATASET SHAPE =====")
    print(df.shape)

    print("\n===== COLUMN NAMES =====")
    print(df.columns.tolist())

    print("\n===== DATA TYPES =====")
    print(df.dtypes)

    print("\n===== FIRST 10 ROWS =====")
    print(df.head(10))

    print("\n===== MISSING VALUES =====")
    print(df.isnull().sum())

    print("\n===== DUPLICATE ROWS =====")
    print(df.duplicated().sum())


def clean_data(df):
    """Clean missing values and duplicate records."""
    cleaned_df = df.copy()

    # Remove duplicate rows
    cleaned_df = cleaned_df.drop_duplicates()

    # Fill missing numeric values with the column median
    numeric_columns = cleaned_df.select_dtypes(include="number").columns

    for column in numeric_columns:
        cleaned_df[column] = cleaned_df[column].fillna(
            cleaned_df[column].median()
        )

    # Fill missing text values with the most frequent value
    categorical_columns = cleaned_df.select_dtypes(
        include="object"
    ).columns

    for column in categorical_columns:
        if cleaned_df[column].isnull().any():
            mode_value = cleaned_df[column].mode()

            if not mode_value.empty:
                cleaned_df[column] = cleaned_df[column].fillna(
                    mode_value[0]
                )

    return cleaned_df


def validate_data(df):
    """Run basic validation checks on the cleaned dataset."""
    print("\n===== VALIDATION =====")

    print("Remaining missing values:")
    print(df.isnull().sum())

    print("\nRemaining duplicate rows:")
    print(df.duplicated().sum())

    print("\nCleaned dataset shape:")
    print(df.shape)


def main():
    # Change this filename to your actual CSV file
    file_path = "indian_students.csv"

    # Step 1: Load data
    df = load_data(file_path)

    # Step 2: Inspect the original dataset
    inspect_data(df)

    # Step 3: Clean the dataset
    cleaned_df = clean_data(df)

    # Step 4: Validate the cleaned dataset
    validate_data(cleaned_df)

    # Save the cleaned dataset
    cleaned_df.to_csv("indian_students_cleaned.csv", index=False)

    print("\nCleaned dataset saved as: indian_students_cleaned.csv")


if __name__ == "__main__":
    main()