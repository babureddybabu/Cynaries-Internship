"""
Train/Test Split & Cross-Validation
Week 2 - Day 3

Tasks:
1. Perform Train/Test Split
2. Compare model performance using Cross-Validation
3. Use Stratified K-Fold Cross-Validation
4. Track experiment results using MLflow
"""

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


def load_data():
    """Load the breast cancer classification dataset."""
    data = load_breast_cancer()

    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")

    return X, y


def train_test_split_model(X, y):
    """Train and evaluate a model using train/test split."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n========== TRAIN / TEST SPLIT ==========")
    print(f"Training samples : {len(X_train)}")
    print(f"Testing samples  : {len(X_test)}")
    print(f"Test Accuracy    : {accuracy:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    return pipeline, accuracy


def cross_validation_model(X, y):
    """Evaluate the model using Stratified K-Fold Cross-Validation."""

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )

    print("\n========== CROSS-VALIDATION ==========")
    print("Fold Accuracies:")

    for fold, score in enumerate(scores, start=1):
        print(f"Fold {fold}: {score:.4f}")

    print(f"\nMean CV Accuracy: {scores.mean():.4f}")
    print(f"Std CV Accuracy : {scores.std():.4f}")

    return scores


def track_with_mlflow(test_accuracy, cv_scores):
    """Track experiment metrics using MLflow."""

    mlflow.set_experiment("train_test_cross_validation")

    with mlflow.start_run():

        mlflow.log_param("test_size", 0.20)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("model", "LogisticRegression")

        mlflow.log_metric(
            "test_accuracy",
            test_accuracy
        )

        mlflow.log_metric(
            "cv_mean_accuracy",
            cv_scores.mean()
        )

        mlflow.log_metric(
            "cv_std_accuracy",
            cv_scores.std()
        )

        print("\n========== MLFLOW ==========")
        print("Experiment metrics logged successfully.")


def main():
    """Run the complete Train/Test and Cross-Validation workflow."""

    X, y = load_data()

    print("Dataset Shape:", X.shape)
    print("Number of Classes:", y.nunique())

    model, test_accuracy = train_test_split_model(X, y)

    cv_scores = cross_validation_model(X, y)

    track_with_mlflow(
        test_accuracy,
        cv_scores
    )

    print("\n========== TASK COMPLETED ==========")


if __name__ == "__main__":
    main()