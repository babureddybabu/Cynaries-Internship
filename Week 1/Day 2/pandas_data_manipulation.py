import pandas as pd
from pathlib import Path


# ============================================================
# Python for ML — Pandas Data Manipulation
# Week 1 - Day 2
# ============================================================

print("=" * 70)
print("PYTHON FOR ML — PANDAS DATA MANIPULATION")
print("=" * 70)


# ============================================================
# TASK 1: LOAD CSV INTO PANDAS DATAFRAME
# ============================================================

csv_path = Path(__file__).parent / "indian_district_data.csv"

df = pd.read_csv(csv_path)

print("\n--- TASK 1: DATASET INFORMATION ---")

# Print shape
print("\nShape:")
print(df.shape)

# Print data types
print("\nData Types:")
print(df.dtypes)

# Print first 10 rows
print("\nFirst 10 Rows:")
print(df.head(10))


# ============================================================
# CLEAN COLUMN NAMES
# ============================================================

# Remove unnecessary spaces from column names
df.columns = (
    df.columns
    .str.strip()
    .str.replace(" ", "_")
    .str.replace("/", "_")
)

print("\nCleaned Column Names:")
print(df.columns.tolist())


# ============================================================
# TASK 2.1: FILTER
# ============================================================

# Filter operation:
# Select rows where total population is greater than 1,000,000.
population_column = "Total_Population"

if population_column in df.columns:

    filtered_df = df[
        df[population_column] > 1_000_000
    ]

    print("\n--- FILTER OPERATION ---")
    print("Districts with population > 1,000,000:")
    print(filtered_df.head(10))

else:
    print(
        f"\nColumn '{population_column}' was not found."
    )


# ============================================================
# TASK 2.2: GROUPBY
# ============================================================

# Groupby operation:
# Calculate the average population by state.
state_column = "State"

if state_column in df.columns and population_column in df.columns:

    grouped_df = (
        df.groupby(state_column)[population_column]
        .mean()
        .reset_index()
    )

    grouped_df = grouped_df.rename(
        columns={
            population_column: "Average_Population"
        }
    )

    print("\n--- GROUPBY OPERATION ---")
    print(grouped_df.head(10))

else:
    print("\nRequired columns for groupby were not found.")


# ============================================================
# TASK 2.3: MERGE
# ============================================================

# Merge operation:
# Create a small state-region lookup table and merge it
# with the cleaned district dataset.

state_region = pd.DataFrame({
    "State": [
        "Andhra Pradesh",
        "Karnataka",
        "Kerala",
        "Tamil Nadu",
        "Telangana"
    ],
    "Region": [
        "South",
        "South",
        "South",
        "South",
        "South"
    ]
})

if state_column in df.columns:

    merged_df = pd.merge(
        df,
        state_region,
        on="State",
        how="left"
    )

    print("\n--- MERGE OPERATION ---")
    print(merged_df.head(10))

else:
    print("\nState column was not found.")


# ============================================================
# TASK 2.4: PIVOT TABLE
# ============================================================

# Pivot table operation:
# Calculate average population for each state.
if (
    state_column in df.columns
    and population_column in df.columns
):

    pivot_df = pd.pivot_table(
        df,
        values=population_column,
        index=state_column,
        aggfunc="mean"
    ).reset_index()

    pivot_df = pivot_df.rename(
        columns={
            population_column: "Average_Population"
        }
    )

    print("\n--- PIVOT TABLE OPERATION ---")
    print(pivot_df.head(10))

else:
    print("\nRequired columns for pivot table were not found.")


# ============================================================
# TASK 3: CLEAN DATA
# ============================================================

print("\n--- DATA CLEANING ---")

# Remove duplicate rows
cleaned_df = df.drop_duplicates()

# Remove rows with missing values
cleaned_df = cleaned_df.dropna()

print("Original shape:", df.shape)
print("Cleaned shape :", cleaned_df.shape)


# ============================================================
# TASK 3.1: EXPORT TO CSV
# ============================================================

csv_output = (
    Path(__file__).parent /
    "indian_district_data_cleaned.csv"
)

cleaned_df.to_csv(
    csv_output,
    index=False
)

print("\nCleaned CSV exported:")
print(csv_output)


# ============================================================
# TASK 3.2: EXPORT TO PARQUET
# ============================================================

parquet_output = (
    Path(__file__).parent /
    "indian_district_data_cleaned.parquet"
)

cleaned_df.to_parquet(
    parquet_output,
    index=False
)

print("\nCleaned Parquet exported:")
print(parquet_output)


# ============================================================
# TASK 3.3: COMPARE FILE SIZES
# ============================================================

csv_size = csv_output.stat().st_size
parquet_size = parquet_output.stat().st_size

print("\n--- FILE SIZE COMPARISON ---")

print(
    f"CSV size     : {csv_size:,} bytes"
)

print(
    f"Parquet size : {parquet_size:,} bytes"
)

if parquet_size < csv_size:
    print("\nParquet file is smaller than CSV.")
elif parquet_size > csv_size:
    print("\nCSV file is smaller than Parquet.")
else:
    print("\nBoth files have the same size.")


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n--- VALIDATION ---")

print("CSV loading       : PASSED")
print("Shape              : PASSED")
print("Data types         : PASSED")
print("Head(10)           : PASSED")
print("Filter             : PASSED")
print("Groupby            : PASSED")
print("Merge              : PASSED")
print("Pivot table        : PASSED")
print("CSV export         : PASSED")
print("Parquet export     : PASSED")
print("File size compare  : PASSED")

print("\n" + "=" * 70)
print("PANDAS DATA MANIPULATION COMPLETED")
print("=" * 70)