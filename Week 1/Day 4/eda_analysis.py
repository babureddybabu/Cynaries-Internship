import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# DAY 4 - EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("=" * 60)
print("DAY 4 - EXPLORATORY DATA ANALYSIS")
print("=" * 60)


# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------

df = pd.read_csv("indian_students.csv")

print("\n========== DATASET LOADED ==========")
print("Dataset loaded successfully!")


# ------------------------------------------------------------
# 2. DISPLAY ACTUAL COLUMN NAMES
# ------------------------------------------------------------

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())


# ------------------------------------------------------------
# 3. FIRST 10 ROWS
# ------------------------------------------------------------

print("\n========== FIRST 10 ROWS ==========")
print(df.head(10))


# ------------------------------------------------------------
# 4. DATASET SHAPE
# ------------------------------------------------------------

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])


# ------------------------------------------------------------
# 5. DATA TYPES
# ------------------------------------------------------------

print("\n========== DATA TYPES ==========")
print(df.dtypes)


# ------------------------------------------------------------
# 6. DATASET INFORMATION
# ------------------------------------------------------------

print("\n========== DATASET INFO ==========")
df.info()


# ------------------------------------------------------------
# 7. STATISTICAL SUMMARY
# ------------------------------------------------------------

print("\n========== DESCRIPTIVE STATISTICS ==========")
print(df.describe())


# ------------------------------------------------------------
# 8. MISSING VALUES
# ------------------------------------------------------------

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())


# ------------------------------------------------------------
# 9. DUPLICATE VALUES
# ------------------------------------------------------------

print("\n========== DUPLICATE ROWS ==========")
print("Number of duplicate rows:", df.duplicated().sum())


# ------------------------------------------------------------
# 10. UNIQUE VALUES
# ------------------------------------------------------------

print("\n========== UNIQUE STATES ==========")
print(df["State"].unique())

print("\nNumber of unique states:")
print(df["State"].nunique())


# ------------------------------------------------------------
# 11. VALUE COUNTS
# ------------------------------------------------------------

print("\n========== STUDENTS BY GENDER ==========")
print(df["Gender"].value_counts())


print("\n========== STUDENTS BY STATE ==========")
print(df["State"].value_counts())


# ------------------------------------------------------------
# 12. AVERAGE MARKS
# ------------------------------------------------------------

print("\n========== AVERAGE MARKS ==========")

average_marks = df["Marks"].mean()

print("Average Marks:", round(average_marks, 2))


# ------------------------------------------------------------
# 13. HIGHEST AND LOWEST MARKS
# ------------------------------------------------------------

print("\n========== MARK ANALYSIS ==========")

print("Highest Marks:", df["Marks"].max())
print("Lowest Marks:", df["Marks"].min())


# ------------------------------------------------------------
# 14. STUDENT WITH HIGHEST MARKS
# ------------------------------------------------------------

print("\n========== TOP PERFORMING STUDENT ==========")

top_student = df.loc[df["Marks"].idxmax()]

print(top_student)


# ------------------------------------------------------------
# 15. AVERAGE ATTENDANCE
# ------------------------------------------------------------

print("\n========== ATTENDANCE ANALYSIS ==========")

average_attendance = df["Attendance"].mean()

print("Average Attendance:", round(average_attendance, 2))


# ------------------------------------------------------------
# 16. AVERAGE STUDY HOURS
# ------------------------------------------------------------

print("\n========== STUDY HOURS ANALYSIS ==========")

average_study_hours = df["Study_Hours"].mean()

print("Average Study Hours:", round(average_study_hours, 2))


# ------------------------------------------------------------
# 17. GROUPBY - AVERAGE MARKS BY STATE
# ------------------------------------------------------------

print("\n========== AVERAGE MARKS BY STATE ==========")

state_marks = df.groupby("State")["Marks"].mean()

print(state_marks)


# ------------------------------------------------------------
# 18. GROUPBY - AVERAGE MARKS BY GENDER
# ------------------------------------------------------------

print("\n========== AVERAGE MARKS BY GENDER ==========")

gender_marks = df.groupby("Gender")["Marks"].mean()

print(gender_marks)


# ------------------------------------------------------------
# 19. FILTER STUDENTS WITH MARKS ABOVE 80
# ------------------------------------------------------------

print("\n========== STUDENTS WITH MARKS ABOVE 80 ==========")

high_scorers = df[df["Marks"] > 80]

print(high_scorers)


# ------------------------------------------------------------
# 20. FILTER STUDENTS WITH ATTENDANCE ABOVE 90
# ------------------------------------------------------------

print("\n========== STUDENTS WITH ATTENDANCE ABOVE 90 ==========")

high_attendance = df[df["Attendance"] > 90]

print(high_attendance)


# ------------------------------------------------------------
# 21. CORRELATION
# ------------------------------------------------------------

print("\n========== CORRELATION MATRIX ==========")

numeric_columns = [
    "Age",
    "Marks",
    "Attendance",
    "Study_Hours"
]

print(df[numeric_columns].corr())


# ------------------------------------------------------------
# 22. SORT STUDENTS BY MARKS
# ------------------------------------------------------------

print("\n========== STUDENTS SORTED BY MARKS ==========")

sorted_students = df.sort_values(
    by="Marks",
    ascending=False
)

print(sorted_students[["Student_ID", "Name", "Marks"]])


# ------------------------------------------------------------
# 23. HISTOGRAM - MARKS
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.hist(df["Marks"], bins=5)

plt.title("Distribution of Student Marks")
plt.xlabel("Marks")
plt.ylabel("Number of Students")

plt.tight_layout()

plt.savefig("marks_distribution.png")

plt.show()


# ------------------------------------------------------------
# 24. BAR CHART - STUDENTS BY STATE
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

df["State"].value_counts().plot(kind="bar")

plt.title("Number of Students by State")
plt.xlabel("State")
plt.ylabel("Number of Students")

plt.tight_layout()

plt.savefig("students_by_state.png")

plt.show()


# ------------------------------------------------------------
# 25. SCATTER PLOT - STUDY HOURS VS MARKS
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.scatter(
    df["Study_Hours"],
    df["Marks"]
)

plt.title("Study Hours vs Marks")
plt.xlabel("Study Hours")
plt.ylabel("Marks")

plt.tight_layout()

plt.savefig("study_hours_vs_marks.png")

plt.show()


# ------------------------------------------------------------
# 26. SAVE EDA SUMMARY
# ------------------------------------------------------------

summary = {
    "Rows": df.shape[0],
    "Columns": df.shape[1],
    "Average Marks": round(df["Marks"].mean(), 2),
    "Highest Marks": df["Marks"].max(),
    "Lowest Marks": df["Marks"].min(),
    "Average Attendance": round(df["Attendance"].mean(), 2),
    "Average Study Hours": round(df["Study_Hours"].mean(), 2),
    "Duplicate Rows": df.duplicated().sum(),
    "Missing Values": df.isnull().sum().sum()
}

summary_df = pd.DataFrame(
    summary.items(),
    columns=["Metric", "Value"]
)

summary_df.to_csv(
    "eda_summary.csv",
    index=False
)


# ------------------------------------------------------------
# 27. FINAL MESSAGE
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nFiles created:")
print("1. marks_distribution.png")
print("2. students_by_state.png")
print("3. study_hours_vs_marks.png")
print("4. eda_summary.csv")