# Day 5 - Hyperparameter Tuning

## Objective

Implement hyperparameter tuning using:

- GridSearchCV
- RandomizedSearchCV
- SVM
- Scikit-learn Pipeline
- MLflow experiment tracking

## Dataset

The Breast Cancer dataset from scikit-learn was used.

The dataset contains:

- 569 samples
- 30 numerical features
- Binary classification target

## Techniques Used

### GridSearchCV

GridSearchCV evaluates every combination of the specified hyperparameter values.

Parameters tuned:

- C
- kernel
- gamma

### RandomizedSearchCV

RandomizedSearchCV samples a fixed number of parameter combinations instead of testing every possible combination.

Parameters tuned:

- C
- kernel
- gamma
- degree

## Why Hyperparameter Tuning?

Hyperparameters control how a machine learning model learns.

Tuning them can improve:

- Model accuracy
- Generalization
- Precision
- Recall
- F1 score

## Grid Search vs Random Search

| Feature | GridSearchCV | RandomizedSearchCV |
|---|---|---|
| Search strategy | Exhaustive | Random sampling |
| Computation | Higher | Usually lower |
| Number of combinations | All combinations | Selected combinations |
| Best for | Small search spaces | Large search spaces |

## MLOps / MLflow

MLflow was used to track:

- Hyperparameters
- Cross-validation score
- Test metrics
- Trained models

This makes experiments reproducible and easier to compare.

## Result

Both GridSearchCV and RandomizedSearchCV were evaluated using the same train/test split and 5-fold cross-validation.

The final models were compared using:

- Accuracy
- Precision
- Recall
- F1 Score

## Conclusion

GridSearchCV is useful when the hyperparameter search space is small and exhaustive evaluation is affordable.

RandomizedSearchCV is useful when the search space is large and we want to explore many possibilities with less computation.