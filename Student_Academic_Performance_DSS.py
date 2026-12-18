# Student Academic Performance Prediction
# Decision Support System using Decision Tree

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
from io import BytesIO

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 2. Load Dataset

print("=" * 60)
print("STUDENT ACADEMIC PERFORMANCE DSS")
print("=" * 60)

url = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

print("Downloading dataset...")

request = Request(url, headers={"User-Agent": "Mozilla/5.0"})

with urlopen(request, timeout=30) as response:
    zip_data = response.read()

with ZipFile(BytesIO(zip_data)) as outer_zip:

    inner_zip_data = outer_zip.read("student.zip")

    with ZipFile(BytesIO(inner_zip_data)) as inner_zip:

        with inner_zip.open("student-mat.csv") as file:
            df = pd.read_csv(file, sep=";")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("Dataset shape:", df.shape)
print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 3. Understand the Dataset

print("\n--- Dataset Information ---")
print("Dataset shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe())

# 4. Exploratory Data Analysis (EDA)

print("\n--- Exploratory Data Analysis ---")

# Distribution of final grades
plt.figure(figsize=(8, 5))
sns.histplot(df["G3"], bins=15, kde=True)
plt.title("Distribution of Final Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.show()

# Students' study time
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="studytime")
plt.title("Students' Weekly Study Time")
plt.xlabel("Study Time Category")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.show()

# Absences and final grades
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="absences", y="G3")
plt.title("Absences vs Final Grade")
plt.xlabel("Number of Absences")
plt.ylabel("Final Grade")
plt.tight_layout()
plt.show()

# 5. Define the Target Variable

# Students with G3 below 10 are considered At Risk.
# This is an academic support indicator, not a final judgment.

df["Risk"] = np.where(df["G3"] < 10, 1, 0)

print("\n--- Student Risk Distribution ---")
print(df["Risk"].value_counts())
print("\nRisk labels:")
print("1 = At Risk")
print("0 = Not At Risk")

# 6. Prepare Features and Target

# Remove final and previous period grades to simulate
# early prediction before exam results are available.

X = df.drop(columns=["G3", "G1", "G2", "Risk"])
y = df["Risk"]

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical features:", numeric_features)
print("\nCategorical features:", categorical_features)

# 7. Preprocessing

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# 8. Split the Data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("\n--- Model Improvement ---")

depths = [2, 3, 4, 5, 6]

for depth in depths:
    test_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    test_model.fit(X_train, y_train)
    predictions = test_model.predict(X_test)

    print(f"\nMax Depth: {depth}")
    print(f"Accuracy:  {accuracy_score(y_test, predictions):.3f}")
    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.3f}")
    print(f"Recall:    {recall_score(y_test, predictions, zero_division=0):.3f}")
    print(f"F1-Score:  {f1_score(y_test, predictions, zero_division=0):.3f}")

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 9. Build the Decision Tree Model

decision_tree = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        max_depth=2,
        random_state=42,
        class_weight="balanced"
    ))
])

decision_tree.fit(X_train, y_train)

# Make predictions
y_pred = decision_tree.predict(X_test)

print("\nDecision Tree Model trained successfully!")

# 10. Evaluate the Model

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

print("\n--- Decision Tree Evaluation ---")
print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1-Score:  {f1:.3f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Not At Risk", "At Risk"],
    zero_division=0
))

# 11. Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not At Risk", "At Risk"],
    yticklabels=["Not At Risk", "At Risk"]
)

plt.title("Decision Tree - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.show()

# 12. Compare with Baseline Model

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test, baseline_pred
)

baseline_recall = recall_score(
    y_test, baseline_pred, zero_division=0
)

print("\n--- Baseline Comparison ---")
print(f"Baseline Accuracy: {baseline_accuracy:.3f}")
print(f"Baseline Recall:   {baseline_recall:.3f}")

print(f"\nDecision Tree Accuracy: {accuracy:.3f}")
print(f"Decision Tree Recall:   {recall:.3f}")

# 13. Visualize the Decision Tree

feature_names = (
    decision_tree.named_steps["preprocessor"]
    .get_feature_names_out()
)

tree_model = decision_tree.named_steps["classifier"]

plt.figure(figsize=(22, 10))

plot_tree(
    tree_model,
    feature_names=feature_names,
    class_names=["Not At Risk", "At Risk"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Student Academic Performance - Decision Tree")
plt.tight_layout()
plt.show()

# 14. Feature Importance

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": tree_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
).head(10)

print("\n--- Top 10 Important Features ---")
print(importance)

plt.figure(figsize=(9, 6))
sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features")
plt.tight_layout()
plt.show()

# 15. Decision Support Recommendations

print("\n" + "=" * 60)
print("DECISION SUPPORT RECOMMENDATIONS")
print("=" * 60)

at_risk_count = int((y_pred == 1).sum())

print(f"\nStudents predicted to be At Risk: {at_risk_count}")

print("\nSuggested actions:")

if at_risk_count > 0:
    print("- Identify students who may need additional support.")
    print("- Offer extra academic tutoring.")
    print("- Monitor attendance and study habits.")
    print("- Follow up on students' academic progress.")
else:
    print("- Continue monitoring student performance.")
    print("- Maintain existing academic support programs.")

print("\nImportant:")
print("This model supports educational decisions.")
print("It should not be used to punish or label students.")
print("Human review is necessary before taking action.")

print("\nProject completed successfully!")