# Week 2 Day 5 - End-to-End Preprocessing Pipeline

## Objective

Build an end-to-end preprocessing pipeline for the Indian Students dataset.

## Tasks Completed

- Loaded the dataset using Pandas.
- Cleaned column names.
- Separated features and target.
- Performed train/test split.
- Identified numerical and categorical features.
- Handled missing numerical values using median imputation.
- Handled missing categorical values using most-frequent imputation.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Used ColumnTransformer to combine preprocessing steps.
- Used Pipeline to create a reproducible preprocessing workflow.
- Prevented data leakage by fitting preprocessing only on training data.
- Saved the processed dataset.
- Added automated tests using Pytest.
- Added MLflow experiment tracking.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- MLflow
- Pytest
- MLOps practices

## Project Files

```text
Week 2/
└── Day 5/
    ├── indian_students.csv
    ├── preprocessing_pipeline.py
    ├── test_preprocessing.py
    ├── processed_students.csv
    ├── requirements.txt
    └── README.md