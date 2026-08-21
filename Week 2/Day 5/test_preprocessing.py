import pandas as pd

from preprocessing_pipeline import (
    load_data,
    build_preprocessor
)


def test_load_data():
    """Check that the CSV loads successfully."""

    df = load_data("indian_students.csv")

    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert len(df.columns) > 0


def test_column_names_are_cleaned():
    """Check that column names are cleaned."""

    df = load_data("indian_students.csv")

    for column in df.columns:
        assert column == column.strip()
        assert " " not in column


def test_target_column_exists():
    """Check that Marks exists as the target."""

    df = load_data("indian_students.csv")

    assert "Marks" in df.columns


def test_preprocessor_creation():
    """Check that the preprocessing pipeline is created."""

    df = load_data("indian_students.csv")

    X = df.drop(columns=["Marks"])

    preprocessor = build_preprocessor(X)

    assert preprocessor is not None


def test_preprocessor_transform():
    """Check that the data can be transformed."""

    df = load_data("indian_students.csv")

    X = df.drop(columns=["Marks"])

    preprocessor = build_preprocessor(X)

    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > 0