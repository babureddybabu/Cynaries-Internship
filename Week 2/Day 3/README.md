# Day 5 - Handling Imbalanced Data using SMOTE

## Objective

Handle imbalanced classification data using SMOTE
(Synthetic Minority Over-sampling Technique).

## Tasks Completed

- Created an imbalanced binary classification dataset.
- Split data into training and testing sets.
- Applied StandardScaler.
- Applied SMOTE only to the training data.
- Trained Logistic Regression.
- Evaluated using:
  - Precision
  - Recall
  - F1-score
  - ROC-AUC
  - Confusion Matrix
- Added MLflow experiment tracking.
- Added automated tests using pytest.

## Why SMOTE?

SMOTE creates synthetic minority-class samples to reduce class imbalance.

## Important Practice

SMOTE must be applied only to the training data.

Applying SMOTE before train/test splitting can cause data leakage.

## Trade-off

Advantages:
- Improves minority-class representation.
- Can improve recall for the minority class.
- Useful for imbalanced classification problems.

Disadvantages:
- Synthetic samples may introduce noise.
- Can increase training time.
- Should not be blindly applied to every dataset.

## Approved AI/ML 3M Stack

- CrewAI
- LangGraph
- MLflow
- Ragas
- MLOps