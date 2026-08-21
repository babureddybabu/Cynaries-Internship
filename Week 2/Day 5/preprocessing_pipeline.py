import pandas as pd
import mlflow

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


# ============================================================
# Configuration
# ============================================================

DATA_FILE = "indian_students.csv"
OUTPUT_FILE = "processed_students.csv"

# Your actual CSV contains Marks, so Marks is used as target.
TARGET_COLUMN = "Marks"


# ============================================================
# Load Dataset
# ============================================================

def load_data(file_path):
    """Load the dataset and clean column names."""

    df = pd.read_csv(file_path)

    # Clean column names.
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(" ", "_", regex=False)
    )

    return df


# ============================================================
# Build Preprocessing Pipeline
# ============================================================

def build_preprocessor(X):
    """Create preprocessing pipelines for numerical
    and categorical columns."""

    # Find numerical columns.
    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    # Find categorical columns.
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Numerical preprocessing.
    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # Categorical preprocessing.
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    # Combine numerical and categorical pipelines.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ]
    )

    return preprocessor


# ============================================================
# Main Preprocessing Function
# ============================================================

def run_preprocessing():
    """Run the complete end-to-end preprocessing workflow."""

    print("=" * 60)
    print("END-TO-END PREPROCESSING PIPELINE")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Load dataset
    # --------------------------------------------------------

    df = load_data(DATA_FILE)

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    # --------------------------------------------------------
    # 2. Check target column
    # --------------------------------------------------------

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' was not found.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    # --------------------------------------------------------
    # 3. Separate features and target
    # --------------------------------------------------------

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    print("\nTarget column:")
    print(TARGET_COLUMN)

    # --------------------------------------------------------
    # 4. Train/Test Split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # --------------------------------------------------------
    # 5. Create preprocessing pipeline
    # --------------------------------------------------------

    preprocessor = build_preprocessor(X_train)

    # --------------------------------------------------------
    # 6. Fit preprocessing ONLY on training data
    # --------------------------------------------------------

    X_train_processed = preprocessor.fit_transform(X_train)

    # --------------------------------------------------------
    # 7. Transform test data
    # --------------------------------------------------------

    X_test_processed = preprocessor.transform(X_test)

    # --------------------------------------------------------
    # 8. Get processed feature names
    # --------------------------------------------------------

    feature_names = preprocessor.get_feature_names_out()

    # Convert processed data to DataFrames.
    X_train_processed = pd.DataFrame(
        X_train_processed,
        columns=feature_names
    )

    X_test_processed = pd.DataFrame(
        X_test_processed,
        columns=feature_names
    )

    # --------------------------------------------------------
    # 9. Save processed training dataset
    # --------------------------------------------------------

    processed_data = X_train_processed.copy()

    processed_data[TARGET_COLUMN] = (
        y_train.reset_index(drop=True)
    )

    processed_data.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------------
    # 10. MLflow tracking
    # --------------------------------------------------------

    mlflow.set_experiment(
        "Week_2_Day_5_Preprocessing"
    )

    with mlflow.start_run():

        mlflow.log_param(
            "test_size",
            0.20
        )

        mlflow.log_param(
            "random_state",
            42
        )

        mlflow.log_param(
            "target_column",
            TARGET_COLUMN
        )

        mlflow.log_param(
            "numerical_scaler",
            "StandardScaler"
        )

        mlflow.log_param(
            "categorical_encoder",
            "OneHotEncoder"
        )

        mlflow.log_param(
            "missing_value_strategy",
            "median / most_frequent"
        )

        mlflow.log_metric(
            "original_rows",
            len(df)
        )

        mlflow.log_metric(
            "training_rows",
            len(X_train)
        )

        mlflow.log_metric(
            "testing_rows",
            len(X_test)
        )

        mlflow.log_metric(
            "processed_features",
            X_train_processed.shape[1]
        )

        mlflow.log_artifact(
            OUTPUT_FILE
        )

    # --------------------------------------------------------
    # 11. Display results
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nOriginal shape:")
    print(df.shape)

    print("\nProcessed training shape:")
    print(X_train_processed.shape)

    print("\nProcessed testing shape:")
    print(X_test_processed.shape)

    print("\nProcessed file created:")
    print(OUTPUT_FILE)

    print("\nFirst 5 processed rows:")
    print(processed_data.head())


# ============================================================
# Run Program
# ============================================================

if __name__ == "__main__":
    run_preprocessing()