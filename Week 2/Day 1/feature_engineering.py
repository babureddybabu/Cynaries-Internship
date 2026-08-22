import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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
    .str.lower()
    .str.replace(" ", "_")
)

print("=" * 60)
print("COLUMN NAMES")
print("=" * 60)
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())


# ============================================================
# 2. IDENTIFY CATEGORICAL AND NUMERICAL COLUMNS
# ============================================================

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

print("\nCategorical columns:")
print(categorical_columns)

print("\nNumerical columns:")
print(numerical_columns)


# ============================================================
# 3. LABEL ENCODER
# ============================================================

if len(categorical_columns) > 0:

    label_column = categorical_columns[0]

    le = LabelEncoder()

    df["label_encoded_" + label_column] = le.fit_transform(
        df[label_column].astype(str)
    )

    print("\n" + "=" * 60)
    print("LABEL ENCODER")
    print("=" * 60)

    print("Original column:", label_column)
    print("Classes:", list(le.classes_))

    print(
        df[
            [
                label_column,
                "label_encoded_" + label_column
            ]
        ].head(10)
    )


# ============================================================
# 4. ONE HOT ENCODER
# ============================================================

if len(categorical_columns) > 0:

    onehot_column = categorical_columns[0]

    ohe = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore"
    )

    encoded_data = ohe.fit_transform(
        df[[onehot_column]].astype(str)
    )

    encoded_columns = ohe.get_feature_names_out(
        [onehot_column]
    )

    onehot_df = pd.DataFrame(
        encoded_data,
        columns=encoded_columns,
        index=df.index
    )

    print("\n" + "=" * 60)
    print("ONE HOT ENCODER")
    print("=" * 60)

    print(onehot_df.head())


# ============================================================
# 5. ORDINAL ENCODER
# ============================================================

if len(categorical_columns) > 0:

    ordinal_column = categorical_columns[0]

    oe = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    ordinal_data = oe.fit_transform(
        df[[ordinal_column]].astype(str)
    )

    df["ordinal_encoded_" + ordinal_column] = ordinal_data

    print("\n" + "=" * 60)
    print("ORDINAL ENCODER")
    print("=" * 60)

    print(
        df[
            [
                ordinal_column,
                "ordinal_encoded_" + ordinal_column
            ]
        ].head(10)
    )


# ============================================================
# 6. ENCODING TRADE-OFFS
# ============================================================

print("\n" + "=" * 60)
print("ENCODING TRADE-OFFS")
print("=" * 60)

print("""
LabelEncoder:
- Converts categories into integer labels.
- Simple and memory efficient.
- Can incorrectly suggest an order between categories.
- Mainly suitable for target labels.

OneHotEncoder:
- Creates separate binary columns for categories.
- Does not create artificial ordering.
- Can create many columns when cardinality is high.
- Very useful for nominal categorical variables.

OrdinalEncoder:
- Converts categories into integer values.
- Useful when categories have a meaningful order.
- Can introduce artificial ordering if categories are nominal.
""")


# ============================================================
# 7. SCALING
# ============================================================

if len(numerical_columns) >= 1:

    scale_column = numerical_columns[0]

    data_to_scale = df[[scale_column]].dropna()

    standard_scaler = StandardScaler()
    minmax_scaler = MinMaxScaler()
    robust_scaler = RobustScaler()

    standard_values = standard_scaler.fit_transform(
        data_to_scale
    )

    minmax_values = minmax_scaler.fit_transform(
        data_to_scale
    )

    robust_values = robust_scaler.fit_transform(
        data_to_scale
    )

    scaled_df = pd.DataFrame(
        {
            "Original": data_to_scale[scale_column].values,
            "StandardScaler": standard_values.flatten(),
            "MinMaxScaler": minmax_values.flatten(),
            "RobustScaler": robust_values.flatten()
        }
    )

    print("\n" + "=" * 60)
    print("SCALING RESULTS")
    print("=" * 60)

    print(scaled_df.head(10))


# ============================================================
# 8. DISTRIBUTION BEFORE SCALING
# ============================================================

if len(numerical_columns) >= 1:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        data_to_scale[scale_column],
        kde=True
    )

    plt.title(
        f"Distribution Before Scaling - {scale_column}"
    )

    plt.xlabel(scale_column)
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig("distribution_before_scaling.png")
    plt.show()


# ============================================================
# 9. STANDARD SCALER DISTRIBUTION
# ============================================================

if len(numerical_columns) >= 1:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        standard_values.flatten(),
        kde=True
    )

    plt.title(
        f"StandardScaler Distribution - {scale_column}"
    )

    plt.xlabel("StandardScaler value")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig("standard_scaler_distribution.png")
    plt.show()


# ============================================================
# 10. MINMAX SCALER DISTRIBUTION
# ============================================================

if len(numerical_columns) >= 1:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        minmax_values.flatten(),
        kde=True
    )

    plt.title(
        f"MinMaxScaler Distribution - {scale_column}"
    )

    plt.xlabel("MinMaxScaler value")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig("minmax_scaler_distribution.png")
    plt.show()


# ============================================================
# 11. ROBUST SCALER DISTRIBUTION
# ============================================================

if len(numerical_columns) >= 1:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        robust_values.flatten(),
        kde=True
    )

    plt.title(
        f"RobustScaler Distribution - {scale_column}"
    )

    plt.xlabel("RobustScaler value")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig("robust_scaler_distribution.png")
    plt.show()


# ============================================================
# 12. SELECT K BEST - TOP 5 FEATURES
# ============================================================

print("\n" + "=" * 60)
print("SELECT K BEST - TOP 5 FEATURES")
print("=" * 60)

numeric_df = df.select_dtypes(include=np.number).copy()

# Remove rows with missing numeric values
numeric_df = numeric_df.dropna()

if numeric_df.shape[1] >= 6:

    # Use the last numerical column as target
    target_column = numeric_df.columns[-1]

    X = numeric_df.drop(columns=[target_column])
    y = numeric_df[target_column]

    # Select up to 5 features
    k = min(5, X.shape[1])

    selector = SelectKBest(
        score_func=f_regression,
        k=k
    )

    X_selected = selector.fit_transform(X, y)

    selected_features = X.columns[
        selector.get_support()
    ]

    scores = selector.scores_[
        selector.get_support()
    ]

    feature_scores = pd.DataFrame(
        {
            "Feature": selected_features,
            "Score": scores
        }
    ).sort_values(
        by="Score",
        ascending=False
    )

    print("Target column:", target_column)

    print("\nTop features:")
    print(feature_scores)

    feature_scores.to_csv(
        "top_5_features.csv",
        index=False
    )

else:

    print(
        "Not enough numerical columns available "
        "to perform SelectKBest."
    )


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 60)

print("""
Completed:
1. LabelEncoder
2. OneHotEncoder
3. OrdinalEncoder
4. StandardScaler
5. MinMaxScaler
6. RobustScaler
7. Distribution plots before/after scaling
8. SelectKBest
9. Top 5 feature selection
10. Feature scores saved to top_5_features.csv
""")