# Week 3 - Day 4: SVM & KNN

## Objective

Implemented and compared Support Vector Machine (SVM) and K-Nearest Neighbors (KNN) classification models.

## Dataset

Breast Cancer Wisconsin dataset provided by Scikit-Learn.

## Models

- Support Vector Machine
- K-Nearest Neighbors

## Preprocessing

StandardScaler was used because both SVM and KNN can benefit from features being on similar scales.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score

## Visualizations

- SVM confusion matrix
- KNN confusion matrix

## MLOps

MLflow was used to track model parameters, metrics, and trained models.

## Comparison

SVM and KNN were compared using standard classification metrics.

## Key Learning

SVM is useful for finding a strong decision boundary, especially in high-dimensional feature spaces.

KNN is simple and intuitive, but prediction can become more expensive as the dataset grows because it relies on distances to neighboring samples.

## Result

Both models were successfully trained, evaluated, and compared.

## Commit

feat: svm and knn classification