import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# Day 5 - Data Visualisation
# Matplotlib & Seaborn
# ---------------------------------------------------------

# Load dataset
df = pd.read_csv("indian_students.csv")

# Clean column names
df.columns = (
    df.columns
    .str.strip()
    .str.replace(" ", "_")
)

print("========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATASET SHAPE ==========")
print(df.shape)


# ---------------------------------------------------------
# 1. MATPLOTLIB - STUDY HOURS DISTRIBUTION
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.hist(
    df["Study_Hours"],
    bins=8,
    edgecolor="black"
)

plt.title("Distribution of Study Hours")
plt.xlabel("Study Hours")
plt.ylabel("Number of Students")
plt.tight_layout()

plt.savefig("study_hours_distribution.png")
plt.close()


# ---------------------------------------------------------
# 2. MATPLOTLIB - MARKS BY STUDENT
# ---------------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    df["Student_ID"],
    df["Marks"],
    marker="o"
)

plt.title("Marks by Student")
plt.xlabel("Student ID")
plt.ylabel("Marks")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("marks_by_student.png")
plt.close()


# ---------------------------------------------------------
# 3. SEABORN - GENDER DISTRIBUTION
# ---------------------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Gender"
)

plt.title("Student Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Students")
plt.tight_layout()

plt.savefig("gender_distribution.png")
plt.close()


# ---------------------------------------------------------
# 4. SEABORN - STUDY HOURS VS MARKS
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Study_Hours",
    y="Marks",
    hue="Gender",
    s=100
)

plt.title("Study Hours vs Marks")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.tight_layout()

plt.savefig("study_hours_vs_marks.png")
plt.close()


# ---------------------------------------------------------
# 5. SEABORN - ATTENDANCE VS MARKS
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Attendance",
    y="Marks",
    hue="Gender",
    s=100
)

plt.title("Attendance vs Marks")
plt.xlabel("Attendance")
plt.ylabel("Marks")
plt.tight_layout()

plt.savefig("attendance_vs_marks.png")
plt.close()


# ---------------------------------------------------------
# 6. SEABORN - MARKS DISTRIBUTION BY GENDER
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Gender",
    y="Marks"
)

plt.title("Marks Distribution by Gender")
plt.xlabel("Gender")
plt.ylabel("Marks")
plt.tight_layout()

plt.savefig("marks_gender_boxplot.png")
plt.close()


print("\n======================================")
print("ALL 6 VISUALISATIONS CREATED!")
print("======================================")