"""
Day 5 - Handling Imbalanced Data using SMOTE

Approved AI/ML 3M Stack:
CrewAI · LangGraph · MLflow · Ragas · MLOps

This script demonstrates:
1. Creation of an imbalanced classification dataset
2. Train/test split
3. Class distribution before SMOTE
4. Applying SMOTE only to training data
5. Training a Logistic Regression model
6. Evaluation using precision, recall, F1-score and ROC-AUC
7. MLflow experiment tracking
"""

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from imblearn.over_sampling import SMOTE


RANDOM_STATE = 42


def create_dataset():
    """Create an intentionally imbalanced binary classification dataset."""

    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_classes=2,
        weights=[0.90, 0.10],
        random_state=RANDOM_STATE,
    )

    feature_names = [f"feature_{i}" for i in range(X.shape[1])]

    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y

    return df


def main():
    """Run the complete SMOTE workflow."""

    print("=" * 60)
    print("HANDLING IMBALANCED DATA - SMOTE")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Create dataset
    # ---------------------------------------------------------
    df = create_dataset()

    print("\nDataset shape:")
    print(df.shape)

    print("\nOriginal class distribution:")
    print(df["target"].value_counts())

    # ---------------------------------------------------------
    # 2. Separate features and target
    # ---------------------------------------------------------
    X = df.drop("target", axis=1)
    y = df["target"]

    # ---------------------------------------------------------
    # 3. Train/test split
    # ---------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("\nTraining distribution BEFORE SMOTE:")
    print(y_train.value_counts())

    print("\nTesting distribution:")
    print(y_test.value_counts())

    # ---------------------------------------------------------
    # 4. Scale features
    # ---------------------------------------------------------
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ---------------------------------------------------------
    # 5. Apply SMOTE ONLY to training data
    # ---------------------------------------------------------
    smote = SMOTE(random_state=RANDOM_STATE)

    X_train_smote, y_train_smote = smote.fit_resample(
        X_train_scaled,
        y_train,
    )

    print("\nTraining distribution AFTER SMOTE:")
    print(pd.Series(y_train_smote).value_counts())

    # ---------------------------------------------------------
    # 6. Start MLflow experiment
    # ---------------------------------------------------------
    mlflow.set_experiment("SMOTE_Imbalanced_Data")

    with mlflow.start_run():

        # -----------------------------------------------------
        # 7. Train Logistic Regression
        # -----------------------------------------------------
        model = LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        )

        model.fit(X_train_smote, y_train_smote)

        # -----------------------------------------------------
        # 8. Predictions
        # -----------------------------------------------------
        y_pred = model.predict(X_test_scaled)
        y_probability = model.predict_proba(X_test_scaled)[:, 1]

        # -----------------------------------------------------
        # 9. Evaluation
        # -----------------------------------------------------
        roc_auc = roc_auc_score(y_test, y_probability)

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        print(f"\nROC-AUC Score: {roc_auc:.4f}")

        # -----------------------------------------------------
        # 10. MLflow tracking
        # -----------------------------------------------------
        mlflow.log_param("sampling_method", "SMOTE")
        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_param("test_size", 0.20)
        mlflow.log_param("random_state", RANDOM_STATE)

        mlflow.log_metric("roc_auc", roc_auc)

        mlflow.sklearn.log_model(
            model,
            "logistic_regression_smote_model",
        )

        print("\nMLflow tracking completed.")

    print("\nSMOTE workflow completed successfully.")


if __name__ == "__main__":
    main()