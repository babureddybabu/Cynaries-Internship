import pandas as pd

from smote_imbalanced_data import create_dataset


def test_dataset_is_created():
    """Verify that the dataset is generated correctly."""

    df = create_dataset()

    assert isinstance(df, pd.DataFrame)
    assert "target" in df.columns
    assert len(df) == 1000


def test_dataset_is_imbalanced():
    """Verify that the initial dataset is actually imbalanced."""

    df = create_dataset()

    class_counts = df["target"].value_counts()

    assert class_counts.min() < class_counts.max()


def test_target_is_binary():
    """Verify that the target contains two classes."""

    df = create_dataset()

    assert df["target"].nunique() == 2