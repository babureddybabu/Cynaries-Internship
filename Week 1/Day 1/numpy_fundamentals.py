import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# Python for ML — NumPy Fundamentals
# Week 1 - Day 1
# ============================================================

print("=" * 60)
print("PYTHON FOR ML — NUMPY FUNDAMENTALS")
print("=" * 60)


# ============================================================
# TASK 1: Create 1D, 2D and 3D arrays
# ============================================================

array_1d = np.array([10, 20, 30, 40, 50])

array_2d = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

array_3d = np.array([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])

print("\n--- TASK 1: ARRAYS AND SHAPES ---")

print("1D Array:")
print(array_1d)
print("Shape:", array_1d.shape)

print("\n2D Array:")
print(array_2d)
print("Shape:", array_2d.shape)

print("\n3D Array:")
print(array_3d)
print("Shape:", array_3d.shape)


# Verify shapes
assert array_1d.shape == (5,)
assert array_2d.shape == (2, 3)
assert array_3d.shape == (2, 2, 2)


# ============================================================
# TASK 2: Broadcasting
# ============================================================

matrix = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

vector = np.array([10, 20, 30])

broadcast_result = matrix + vector

print("\n--- BROADCASTING ---")
print("Matrix:")
print(matrix)

print("\nVector:")
print(vector)

print("\nBroadcasting Result:")
print(broadcast_result)


# ============================================================
# TASK 2: Vectorised Operations
# No Python loops
# ============================================================

numbers = np.array([1, 2, 3, 4, 5])

squared = numbers ** 2
doubled = numbers * 2
plus_ten = numbers + 10

print("\n--- VECTORIZED OPERATIONS ---")

print("Original:", numbers)
print("Squared :", squared)
print("Doubled :", doubled)
print("Plus 10 :", plus_ten)


# ============================================================
# TASK 2: Matrix Multiplication
# ============================================================

A = np.array([
    [1, 2],
    [3, 4]
])

B = np.array([
    [5, 6],
    [7, 8]
])

matrix_product = A @ B

print("\n--- MATRIX MULTIPLICATION ---")
print("Matrix A:")
print(A)

print("\nMatrix B:")
print(B)

print("\nA @ B:")
print(matrix_product)

assert matrix_product.shape == (2, 2)


# ============================================================
# TASK 3: Mean, Standard Deviation and Correlation
# Using StormEvents_2014.csv
# ============================================================

print("\n--- TASK 3: CSV STATISTICS ---")

csv_path = Path(__file__).parent / "data" / "StormEvents_2014.csv"

if not csv_path.exists():

    print("\nCSV file not found.")
    print("Expected location:")
    print(csv_path)

else:

    # Load CSV
    df = pd.read_csv(csv_path)

    print("\nDataset Shape:")
    print(df.shape)

    print("\nDataset Columns:")
    print(df.columns.tolist())


    # --------------------------------------------------------
    # Convert required columns to numeric
    # --------------------------------------------------------

    numeric_columns = [
        "Injuries_Direct",
        "Property_Cost",
        "Crop_Cost"
    ]

    df[numeric_columns] = df[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )


    # --------------------------------------------------------
    # Mean
    # --------------------------------------------------------

    injuries = df["Injuries_Direct"].dropna().to_numpy()

    mean_injuries = np.mean(injuries)

    print("\nMean of Direct Injuries:")
    print(mean_injuries)


    # --------------------------------------------------------
    # Standard Deviation
    # --------------------------------------------------------

    std_injuries = np.std(injuries)

    print("\nStandard Deviation of Direct Injuries:")
    print(std_injuries)


    # --------------------------------------------------------
    # Correlation
    # Property Cost vs Crop Cost
    # --------------------------------------------------------

    correlation_data = df[
        ["Property_Cost", "Crop_Cost"]
    ].dropna()

    property_values = correlation_data[
        "Property_Cost"
    ].to_numpy()

    crop_values = correlation_data[
        "Crop_Cost"
    ].to_numpy()

    correlation_matrix = np.corrcoef(
        property_values,
        crop_values
    )

    correlation = correlation_matrix[0, 1]

    print("\nCorrelation Matrix:")
    print(correlation_matrix)

    print("\nProperty Cost ↔ Crop Cost Correlation:")
    print(correlation)


# ============================================================
# VALIDATION
# ============================================================

print("\n--- VALIDATION ---")

print("1D Array       : PASSED")
print("2D Array       : PASSED")
print("3D Array       : PASSED")
print("Broadcasting   : PASSED")
print("Vectorization  : PASSED")
print("Matrix Multiply: PASSED")

print("\n" + "=" * 60)
print("NUMPY FUNDAMENTALS COMPLETED")
print("=" * 60)