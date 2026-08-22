import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)

from sklearn.feature_selection import SelectKBest, f_regression


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("indian_students.csv")

# Clean column names
df.columns = (
    df.columns
    .str.strip()
    .str.replace(" ", "_", regex=False)
)

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print("\nColumns:")
print(df.columns.tolist())

print("\nShape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)


# ============================================================
# 2. IDENTIFY CATEGORICAL AND NUMERICAL COLUMNS
# ============================================================

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

print("\n" + "=" * 60)
print("COLUMN TYPES")
print("=" * 60)

print("\nCategorical columns:")
print(categorical_columns)

print("\nNumerical columns:")
print(numerical_columns)


# ============================================================
# 3. LABEL ENCODER
# ============================================================

print("\n" + "=" * 60)
print("LABEL ENCODER")
print("=" * 60)

if len(categorical_columns) > 0:

    label_column = categorical_columns[0]

    le = LabelEncoder()

    df["LabelEncoded_" + label_column] = le.fit_transform(
        df[label_column].astype(str)
    )

    print(f"\nOriginal column: {label_column}")
    print("Classes:")
    print(le.classes_)

    print("\nEncoded values:")
    print(
        df[[label_column, "LabelEncoded_" + label_column]].head(10)
    )

else:
    print("No categorical columns found.")


# ============================================================
# 4. ONE HOT ENCODER
# ============================================================

print("\n" + "=" * 60)
print("ONE HOT ENCODER")
print("=" * 60)

if len(categorical_columns) > 0:

    onehot_column = categorical_columns[0]

    ohe = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    encoded_array = ohe.fit_transform(
        df[[onehot_column]].astype(str)
    )

    encoded_columns = ohe.get_feature_names_out(
        [onehot_column]
    )

    onehot_df = pd.DataFrame(
        encoded_array,
        columns=encoded_columns,
        index=df.index
    )

    print("\nOne-hot encoded columns:")
    print(encoded_columns)

    print("\nEncoded data:")
    print(onehot_df.head())


# ============================================================
# 5. ORDINAL ENCODER
# ============================================================

print("\n" + "=" * 60)
print("ORDINAL ENCODER")
print("=" * 60)

if len(categorical_columns) > 0:

    ordinal_column = categorical_columns[0]

    oe = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    ordinal_values = oe.fit_transform(
        df[[ordinal_column]].astype(str)
    )

    ordinal_df = pd.DataFrame(
        ordinal_values,
        columns=["OrdinalEncoded_" + ordinal_column],
        index=df.index
    )

    print("\nOrdinal encoded data:")
    print(ordinal_df.head(10))


# ============================================================
# 6. PREPARE NUMERICAL DATA FOR SCALING
# ============================================================

print("\n" + "=" * 60)
print("NUMERICAL FEATURES")
print("=" * 60)

# Remove columns with no usable numeric values
numeric_df = df[numerical_columns].copy()

numeric_df = numeric_df.replace(
    [np.inf, -np.inf],
    np.nan
)

numeric_df = numeric_df.fillna(
    numeric_df.median(numeric_only=True)
)

print(numeric_df.head())


# ============================================================
# 7. STANDARD SCALER
# ============================================================

standard_scaler = StandardScaler()

standard_scaled = standard_scaler.fit_transform(
    numeric_df
)

standard_df = pd.DataFrame(
    standard_scaled,
    columns=numeric_df.columns
)

print("\n" + "=" * 60)
print("STANDARD SCALER")
print("=" * 60)

print(standard_df.head())

print("\nMeans after StandardScaler:")
print(standard_df.mean().round(4))

print("\nStandard deviations:")
print(standard_df.std().round(4))


# ============================================================
# 8. MIN MAX SCALER
# ============================================================

minmax_scaler = MinMaxScaler()

minmax_scaled = minmax_scaler.fit_transform(
    numeric_df
)

minmax_df = pd.DataFrame(
    minmax_scaled,
    columns=numeric_df.columns
)

print("\n" + "=" * 60)
print("MIN MAX SCALER")
print("=" * 60)

print(minmax_df.head())

print("\nMinimum values:")
print(minmax_df.min().round(4))

print("\nMaximum values:")
print(minmax_df.max().round(4))


# ============================================================
# 9. ROBUST SCALER
# ============================================================

robust_scaler = RobustScaler()

robust_scaled = robust_scaler.fit_transform(
    numeric_df
)

robust_df = pd.DataFrame(
    robust_scaled,
    columns=numeric_df.columns
)

print("\n" + "=" * 60)
print("ROBUST SCALER")
print("=" * 60)

print(robust_df.head())


# ============================================================
# 10. DISTRIBUTION BEFORE SCALING
# ============================================================

if len(numeric_df.columns) > 0:

    feature_to_plot = numeric_df.columns[0]

    plt.figure(figsize=(8, 5))

    plt.hist(
        numeric_df[feature_to_plot],
        bins=15
    )

    plt.title(
        f"Before Scaling - {feature_to_plot}"
    )

    plt.xlabel(feature_to_plot)
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.show()


# ============================================================
# 11. STANDARD SCALER DISTRIBUTION
# ============================================================

if len(standard_df.columns) > 0:

    plt.figure(figsize=(8, 5))

    plt.hist(
        standard_df[feature_to_plot],
        bins=15
    )

    plt.title(
        f"StandardScaler - {feature_to_plot}"
    )

    plt.xlabel("Scaled Value")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.show()


# ============================================================
# 12. MIN MAX SCALER DISTRIBUTION
# ============================================================

if len(minmax_df.columns) > 0:

    plt.figure(figsize=(8, 5))

    plt.hist(
        minmax_df[feature_to_plot],
        bins=15
    )

    plt.title(
        f"MinMaxScaler - {feature_to_plot}"
    )

    plt.xlabel("Scaled Value")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.show()


# ============================================================
# 13. ROBUST SCALER DISTRIBUTION
# ============================================================

if len(robust_df.columns) > 0:

    plt.figure(figsize=(8, 5))

    plt.hist(
        robust_df[feature_to_plot],
        bins=15
    )

    plt.title(
        f"RobustScaler - {feature_to_plot}"
    )

    plt.xlabel("Scaled Value")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.show()


# ============================================================
# 14. SELECT K BEST — TOP 5 FEATURES
# ============================================================

print("\n" + "=" * 60)
print("SELECT K BEST — TOP 5 FEATURES")
print("=" * 60)

if len(numerical_columns) >= 6:

    # Choose a target column.
    # CGPA is preferred if available.
    possible_targets = [
        "CGPA",
        "Cgpa",
        "cgpa",
        "Final_Score",
        "Marks",
        "Score"
    ]

    target_column = None

    for column in possible_targets:
        if column in df.columns:
            target_column = column
            break

    if target_column is None:
        target_column = numerical_columns[-1]

    print(f"\nTarget column: {target_column}")

    feature_columns = [
        col for col in numerical_columns
        if col != target_column
    ]

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.fillna(
        X.median(numeric_only=True)
    )

    y = y.replace(
        [np.inf, -np.inf],
        np.nan
    )

    y = y.fillna(y.median())

    # Select top 5
    k = min(5, X.shape[1])

    selector = SelectKBest(
        score_func=f_regression,
        k=k
    )

    X_selected = selector.fit_transform(X, y)

    selected_features = X.columns[
        selector.get_support()
    ]

    scores = selector.scores_

    feature_scores = pd.DataFrame({
        "Feature": X.columns,
        "F_Score": scores
    })

    feature_scores = feature_scores.sort_values(
        by="F_Score",
        ascending=False
    )

    print("\nFeature scores:")
    print(feature_scores)

    print("\nTop 5 features:")
    print(selected_features.tolist())

    print("\nSelected feature matrix:")
    print(
        pd.DataFrame(
            X_selected,
            columns=selected_features
        ).head()
    )

else:
    print(
        "At least 6 numerical columns are recommended "
        "for selecting 5 features plus a target."
    )


# ============================================================
# 15. SAVE RESULTS
# ============================================================

standard_df.to_csv(
    "standard_scaled.csv",
    index=False
)

minmax_df.to_csv(
    "minmax_scaled.csv",
    index=False
)

robust_df.to_csv(
    "robust_scaled.csv",
    index=False
)

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)

print("\nGenerated files:")
print("- standard_scaled.csv")
print("- minmax_scaled.csv")
print("- robust_scaled.csv")