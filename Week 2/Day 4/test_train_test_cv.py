"""
Tests for Train/Test Split & Cross-Validation.
"""

from train_test_cv import (
    load_data,
    train_test_split_model,
    cross_validation_model
)


def test_load_data():
    """Verify that the dataset loads correctly."""

    X, y = load_data()

    assert X.shape[0] == 569
    assert X.shape[1] == 30
    assert len(y) == 569


def test_train_test_split_model():
    """Verify that the train/test model runs successfully."""

    X, y = load_data()

    model, accuracy = train_test_split_model(X, y)

    assert model is not None
    assert 0 <= accuracy <= 1


def test_cross_validation_model():
    """Verify that five CV scores are produced."""

    X, y = load_data()

    scores = cross_validation_model(X, y)

    assert len(scores) == 5
    assert all(0 <= score <= 1 for score in scores)