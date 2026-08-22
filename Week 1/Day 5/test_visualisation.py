import pandas as pd


def test_dataset_is_not_empty():
    df = pd.read_csv("indian_students.csv")

    assert not df.empty


def test_required_columns_exist():
    df = pd.read_csv("indian_students.csv")

    required_columns = [
        "Student_ID",
        "Name",
        "Age",
        "Gender",
        "State",
        "Marks",
        "Attendance",
        "Study_Hours"
    ]

    for column in required_columns:
        assert column in df.columns


def test_numeric_columns():
    df = pd.read_csv("indian_students.csv")

    assert pd.api.types.is_numeric_dtype(df["Age"])
    assert pd.api.types.is_numeric_dtype(df["Marks"])
    assert pd.api.types.is_numeric_dtype(df["Attendance"])
    assert pd.api.types.is_numeric_dtype(df["Study_Hours"])


def test_marks_range():
    df = pd.read_csv("indian_students.csv")

    assert df["Marks"].between(0, 100).all()


def test_attendance_range():
    df = pd.read_csv("indian_students.csv")

    assert df["Attendance"].between(0, 100).all()


def test_study_hours_are_non_negative():
    df = pd.read_csv("indian_students.csv")

    assert (df["Study_Hours"] >= 0).all()