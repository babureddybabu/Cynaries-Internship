# Week 3 - Day 4
# SVM & KNN — When to Use What
# AI/ML 3M Stack: Scikit-Learn + MLflow + MLOps

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("=" * 60)
print("SVM & KNN — WHEN TO USE WHAT")
print("=" * 60)

data = load_breast_cancer(as_frame=True)

X = data.data
y = data.target

print("\nDataset shape:", X.shape)

print("\nClasses:")
print(data.target_names)


# ============================================================
# 2. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 3. CREATE MODELS
# ============================================================

# SVM benefits from feature scaling.
svm_model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        random_state=42
    ))
])


# KNN is distance-based, so scaling is important.
knn_model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(
        n_neighbors=5
    ))
])


# ============================================================
# 4. TRAIN SVM
# ============================================================

svm_model.fit(X_train, y_train)

svm_predictions = svm_model.predict(X_test)

print("\nSVM trained successfully!")


# ============================================================
# 5. TRAIN KNN
# ============================================================

knn_model.fit(X_train, y_train)

knn_predictions = knn_model.predict(X_test)

print("KNN trained successfully!")


# ============================================================
# 6. EVALUATION FUNCTION
# ============================================================

def evaluate_model(model_name, y_true, predictions):

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        average="weighted"
    )

    recall = recall_score(
        y_true,
        predictions,
        average="weighted"
    )

    f1 = f1_score(
        y_true,
        predictions,
        average="weighted"
    )

    print("\n" + "=" * 50)
    print(model_name)
    print("=" * 50)

    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1 Score :", f1)

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            predictions,
            target_names=data.target_names
        )
    )

    return accuracy, precision, recall, f1


# ============================================================
# 7. EVALUATE MODELS
# ============================================================

svm_metrics = evaluate_model(
    "Support Vector Machine",
    y_test,
    svm_predictions
)

knn_metrics = evaluate_model(
    "K-Nearest Neighbors",
    y_test,
    knn_predictions
)


# ============================================================
# 8. MODEL COMPARISON
# ============================================================

results = pd.DataFrame({
    "Model": [
        "SVM",
        "KNN"
    ],
    "Accuracy": [
        svm_metrics[0],
        knn_metrics[0]
    ],
    "Precision": [
        svm_metrics[1],
        knn_metrics[1]
    ],
    "Recall": [
        svm_metrics[2],
        knn_metrics[2]
    ],
    "F1 Score": [
        svm_metrics[3],
        knn_metrics[3]
    ]
})

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results.to_string(index=False))

results.to_csv(
    "svm_knn_comparison.csv",
    index=False
)


# ============================================================
# 9. SVM CONFUSION MATRIX
# ============================================================

svm_cm = confusion_matrix(
    y_test,
    svm_predictions
)

plt.figure(figsize=(6, 5))

plt.imshow(svm_cm)

plt.title("SVM - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.colorbar()

plt.tight_layout()

plt.savefig(
    "svm_confusion_matrix.png"
)

plt.close()


# ============================================================
# 10. KNN CONFUSION MATRIX
# ============================================================

knn_cm = confusion_matrix(
    y_test,
    knn_predictions
)

plt.figure(figsize=(6, 5))

plt.imshow(knn_cm)

plt.title("KNN - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.colorbar()

plt.tight_layout()

plt.savefig(
    "knn_confusion_matrix.png"
)

plt.close()


# ============================================================
# 11. MLflow EXPERIMENT
# ============================================================

mlflow.set_experiment(
    "Week_3_Day_4_SVM_KNN"
)


# -------------------------
# SVM MLflow Run
# -------------------------

with mlflow.start_run(
    run_name="SVM"
):

    mlflow.log_param(
        "model",
        "SVM"
    )

    mlflow.log_param(
        "kernel",
        "rbf"
    )

    mlflow.log_param(
        "C",
        1.0
    )

    mlflow.log_metric(
        "accuracy",
        svm_metrics[0]
    )

    mlflow.log_metric(
        "precision",
        svm_metrics[1]
    )

    mlflow.log_metric(
        "recall",
        svm_metrics[2]
    )

    mlflow.log_metric(
        "f1_score",
        svm_metrics[3]
    )

    mlflow.sklearn.log_model(
        svm_model,
        "svm_model"
    )


# -------------------------
# KNN MLflow Run
# -------------------------

with mlflow.start_run(
    run_name="KNN"
):

    mlflow.log_param(
        "model",
        "KNN"
    )

    mlflow.log_param(
        "n_neighbors",
        5
    )

    mlflow.log_metric(
        "accuracy",
        knn_metrics[0]
    )

    mlflow.log_metric(
        "precision",
        knn_metrics[1]
    )

    mlflow.log_metric(
        "recall",
        knn_metrics[2]
    )

    mlflow.log_metric(
        "f1_score",
        knn_metrics[3]
    )

    mlflow.sklearn.log_model(
        knn_model,
        "knn_model"
    )


print("\n" + "=" * 60)
print("ALL TASKS COMPLETED SUCCESSFULLY!")
print("=" * 60)