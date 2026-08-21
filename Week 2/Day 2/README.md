# Feature Engineering — Encoding, Scaling & Selection

## Objective

Perform categorical encoding, numerical feature scaling,
and feature selection using scikit-learn.

## Encoding Techniques

### LabelEncoder
Used to convert categorical labels into integer values.

Trade-off:
Simple and compact, but integer values can imply ordering.

### OneHotEncoder
Converts categories into binary columns.

Trade-off:
Avoids artificial ordering but increases dimensionality.

### OrdinalEncoder
Converts categories into ordered numerical values.

Trade-off:
Useful when categories have a genuine order.

## Scaling Techniques

### StandardScaler
Standardizes features using mean and standard deviation.

### MinMaxScaler
Scales features into a bounded range.

### RobustScaler
Uses median and interquartile range and is more resistant
to outliers.

## Feature Selection

SelectKBest with f_regression was used to identify the
five highest-scoring numerical features.

The selected features are documented based on their
F-scores and relationship with the target.

## Approved AI/ML 3M Stack

- CrewAI
- LangGraph
- MLflow
- Ragas
- MLOps

## Conclusion

Encoding converts categorical data into numerical representations,
scaling puts numerical features on comparable scales, and
SelectKBest removes less informative features.