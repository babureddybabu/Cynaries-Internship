"""
Day 6 - Hyperparameter Tuning
GridSearchCV and RandomizedSearchCV

Approved AI/ML 3M Stack:
- MLflow: experiment tracking
- MLOps: reproducible training and evaluation
- Scikit-learn: model training and hyperparameter tuning

Dataset:
Breast Cancer dataset from scikit-learn
"""

import mlflow
import mlflow.sklearn

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import numpy as np


# ============================================================
# 1. Load Dataset
# ============================================================

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

data = load_breast_cancer()

X = data.data
y = data.target

print(f"Number of samples : {X.shape[0]}")
print(f"Number of features: {X.shape[1]}")


# ============================================================
# 2. Train-Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples : {X_test.shape[0]}")


# ============================================================
# 3. Create ML Pipeline
# ============================================================

pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("classifier", SVC())
    ]
)


# ============================================================
# 4. GridSearchCV
# ============================================================

print("\n" + "=" * 60)
print("GRID SEARCH")
print("=" * 60)

grid_params = {
    "classifier__C": [0.1, 1, 10, 100],
    "classifier__kernel": ["linear", "rbf"],
    "classifier__gamma": ["scale", "auto"]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=grid_params,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)


# Start MLflow experiment
mlflow.set_experiment("Day6_Hyperparameter_Tuning")


with mlflow.start_run(run_name="GridSearchCV"):

    grid_search.fit(X_train, y_train)

    best_grid_model = grid_search.best_estimator_

    y_pred = best_grid_model.predict(X_test)

    grid_accuracy = accuracy_score(y_test, y_pred)
    grid_precision = precision_score(y_test, y_pred)
    grid_recall = recall_score(y_test, y_pred)
    grid_f1 = f1_score(y_test, y_pred)

    print("\nBest GridSearch Parameters:")
    print(grid_search.best_params_)

    print(f"\nBest CV Score: {grid_search.best_score_:.4f}")

    print("\nTest Set Metrics:")
    print(f"Accuracy : {grid_accuracy:.4f}")
    print(f"Precision: {grid_precision:.4f}")
    print(f"Recall   : {grid_recall:.4f}")
    print(f"F1 Score : {grid_f1:.4f}")

    # Log parameters
    for parameter, value in grid_search.best_params_.items():
        mlflow.log_param(parameter, value)

    # Log metrics
    mlflow.log_metric("cv_accuracy", grid_search.best_score_)
    mlflow.log_metric("test_accuracy", grid_accuracy)
    mlflow.log_metric("test_precision", grid_precision)
    mlflow.log_metric("test_recall", grid_recall)
    mlflow.log_metric("test_f1", grid_f1)

    # Log model
    mlflow.sklearn.log_model(
        best_grid_model,
        "gridsearch_svm_model"
    )


# ============================================================
# 5. RandomizedSearchCV
# ============================================================

print("\n" + "=" * 60)
print("RANDOMIZED SEARCH")
print("=" * 60)

random_params = {
    "classifier__C": np.logspace(-3, 3, 20),
    "classifier__kernel": ["linear", "rbf", "poly", "sigmoid"],
    "classifier__gamma": ["scale", "auto"],
    "classifier__degree": [2, 3, 4, 5]
}

random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=random_params,
    n_iter=20,
    cv=5,
    scoring="accuracy",
    random_state=42,
    n_jobs=-1
)


with mlflow.start_run(run_name="RandomizedSearchCV"):

    random_search.fit(X_train, y_train)

    best_random_model = random_search.best_estimator_

    y_pred_random = best_random_model.predict(X_test)

    random_accuracy = accuracy_score(y_test, y_pred_random)
    random_precision = precision_score(y_test, y_pred_random)
    random_recall = recall_score(y_test, y_pred_random)
    random_f1 = f1_score(y_test, y_pred_random)

    print("\nBest RandomizedSearch Parameters:")
    print(random_search.best_params_)

    print(f"\nBest CV Score: {random_search.best_score_:.4f}")

    print("\nTest Set Metrics:")
    print(f"Accuracy : {random_accuracy:.4f}")
    print(f"Precision: {random_precision:.4f}")
    print(f"Recall   : {random_recall:.4f}")
    print(f"F1 Score : {random_f1:.4f}")

    # Log parameters
    for parameter, value in random_search.best_params_.items():
        mlflow.log_param(parameter, value)

    # Log metrics
    mlflow.log_metric("cv_accuracy", random_search.best_score_)
    mlflow.log_metric("test_accuracy", random_accuracy)
    mlflow.log_metric("test_precision", random_precision)
    mlflow.log_metric("test_recall", random_recall)
    mlflow.log_metric("test_f1", random_f1)

    # Log model
    mlflow.sklearn.log_model(
        best_random_model,
        "randomsearch_svm_model"
    )


# ============================================================
# 6. Compare Results
# ============================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(f"GridSearchCV Accuracy    : {grid_accuracy:.4f}")
print(f"RandomizedSearch Accuracy: {random_accuracy:.4f}")

if grid_accuracy > random_accuracy:
    print("\nGridSearchCV performed better on the test set.")
elif random_accuracy > grid_accuracy:
    print("\nRandomizedSearchCV performed better on the test set.")
else:
    print("\nBoth methods achieved the same test accuracy.")


print("\nHyperparameter tuning completed successfully!")