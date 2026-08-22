# Week 3 - Day 3
# Decision Trees & Random Forests
# AI/ML 3M Stack: Scikit-Learn + MLflow + MLOps

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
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
print("DECISION TREES & RANDOM FORESTS")
print("=" * 60)

data = load_breast_cancer(as_frame=True)

X = data.data
y = data.target

print("\nDataset shape:", X.shape)
print("\nTarget classes:")
print(data.target_names)

print("\nFirst 5 rows:")
print(X.head())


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

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# ============================================================
# 3. CREATE MODELS
# ============================================================

decision_tree = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

random_forest = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)


# ============================================================
# 4. TRAIN DECISION TREE
# ============================================================

decision_tree.fit(X_train, y_train)

dt_predictions = decision_tree.predict(X_test)

print("\nDecision Tree trained successfully!")


# ============================================================
# 5. TRAIN RANDOM FOREST
# ============================================================

random_forest.fit(X_train, y_train)

rf_predictions = random_forest.predict(X_test)

print("Random Forest trained successfully!")


# ============================================================
# 6. EVALUATION FUNCTION
# ============================================================

def evaluate_model(model_name, y_true, predictions):

    accuracy = accuracy_score(y_true, predictions)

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
# 7. EVALUATE BOTH MODELS
# ============================================================

dt_metrics = evaluate_model(
    "Decision Tree",
    y_test,
    dt_predictions
)

rf_metrics = evaluate_model(
    "Random Forest",
    y_test,
    rf_predictions
)


# ============================================================
# 8. MODEL COMPARISON
# ============================================================

results = pd.DataFrame({
    "Model": [
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [
        dt_metrics[0],
        rf_metrics[0]
    ],
    "Precision": [
        dt_metrics[1],
        rf_metrics[1]
    ],
    "Recall": [
        dt_metrics[2],
        rf_metrics[2]
    ],
    "F1 Score": [
        dt_metrics[3],
        rf_metrics[3]
    ]
})

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results.to_string(index=False))

results.to_csv(
    "model_comparison.csv",
    index=False
)

print("\nComparison saved to model_comparison.csv")


# ============================================================
# 9. CONFUSION MATRIX - DECISION TREE
# ============================================================

dt_cm = confusion_matrix(
    y_test,
    dt_predictions
)

plt.figure(figsize=(6, 5))

plt.imshow(dt_cm)

plt.title("Decision Tree - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.colorbar()

plt.tight_layout()

plt.savefig(
    "decision_tree_confusion_matrix.png"
)

plt.close()


# ============================================================
# 10. CONFUSION MATRIX - RANDOM FOREST
# ============================================================

rf_cm = confusion_matrix(
    y_test,
    rf_predictions
)

plt.figure(figsize=(6, 5))

plt.imshow(rf_cm)

plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.colorbar()

plt.tight_layout()

plt.savefig(
    "random_forest_confusion_matrix.png"
)

plt.close()


# ============================================================
# 11. DECISION TREE VISUALIZATION
# ============================================================

plt.figure(figsize=(20, 10))

plot_tree(
    decision_tree,
    feature_names=X.columns,
    class_names=data.target_names,
    filled=True,
    max_depth=3,
    fontsize=7
)

plt.title("Decision Tree Visualization")

plt.tight_layout()

plt.savefig(
    "decision_tree_visualization.png"
)

plt.close()


# ============================================================
# 12. RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": random_forest.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Random Forest Features:")
print(feature_importance.head(10))

feature_importance.to_csv(
    "feature_importance.csv",
    index=False
)


# ============================================================
# 13. MLflow TRACKING
# ============================================================

mlflow.set_experiment(
    "Week_3_Day_3_Decision_Trees_Random_Forests"
)


# Decision Tree MLflow run
with mlflow.start_run(
    run_name="Decision_Tree"
):

    mlflow.log_param(
        "model",
        "Decision Tree"
    )

    mlflow.log_param(
        "max_depth",
        4
    )

    mlflow.log_metric(
        "accuracy",
        dt_metrics[0]
    )

    mlflow.log_metric(
        "precision",
        dt_metrics[1]
    )

    mlflow.log_metric(
        "recall",
        dt_metrics[2]
    )

    mlflow.log_metric(
        "f1_score",
        dt_metrics[3]
    )

    mlflow.sklearn.log_model(
        decision_tree,
        "decision_tree_model"
    )


# Random Forest MLflow run
with mlflow.start_run(
    run_name="Random_Forest"
):

    mlflow.log_param(
        "model",
        "Random Forest"
    )

    mlflow.log_param(
        "n_estimators",
        100
    )

    mlflow.log_param(
        "max_depth",
        5
    )

    mlflow.log_metric(
        "accuracy",
        rf_metrics[0]
    )

    mlflow.log_metric(
        "precision",
        rf_metrics[1]
    )

    mlflow.log_metric(
        "recall",
        rf_metrics[2]
    )

    mlflow.log_metric(
        "f1_score",
        rf_metrics[3]
    )

    mlflow.sklearn.log_model(
        random_forest,
        "random_forest_model"
    )


print("\n" + "=" * 60)
print("ALL TASKS COMPLETED SUCCESSFULLY!")
print("=" * 60)