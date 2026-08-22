# Week 2 - Day 4: Train/Test Split & Cross-Validation

## Objective

Understand how to split a dataset into training and testing sets and evaluate machine learning models using cross-validation.

## Tasks Completed

- Train/Test Split
- Stratified Train/Test Split
- Logistic Regression
- StandardScaler
- Scikit-learn Pipeline
- 5-Fold Stratified Cross-Validation
- Cross-validation accuracy and standard deviation
- MLflow experiment tracking
- Pytest testing

## Dataset

Breast Cancer Wisconsin dataset available through scikit-learn.

Dataset shape:

- 569 samples
- 30 features
- 2 target classes

## Train/Test Split

The dataset was divided into:

- 80% training data
- 20% testing data

`random_state=42` was used for reproducibility.

## Cross-Validation

5-Fold Stratified Cross-Validation was used.

Stratification maintains a similar class distribution across folds.

## Why Cross-Validation?

A single train/test split can give a performance estimate that depends on the particular split.

Cross-validation evaluates the model across multiple splits and provides:

- Mean accuracy
- Standard deviation
- More reliable performance estimation

## MLOps / 3M Stack

### MLflow

MLflow tracks:

- Model parameters
- Test accuracy
- Mean cross-validation accuracy
- Cross-validation standard deviation

### MLOps

The workflow follows reproducibility and testing practices.

### LangGraph / CrewAI / Ragas

These frameworks are part of the approved AI/ML stack. This particular classical ML exercise focuses primarily on the model training, evaluation, experiment tracking, and testing components because orchestration and RAG evaluation are not required for a train/test split exercise.

## Result

The Logistic Regression model was evaluated using both:

1. Train/Test Split
2. 5-Fold Stratified Cross-Validation

The two approaches can be compared to understand model stability and generalization.