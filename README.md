# Student Academic Performance Prediction – A Decision Support System (DSS)

> Course project · Decision Support Systems · Classification with a Decision Tree

A small Decision Support System that flags students who may be **at academic risk**, so an academic advisor can consider offering support **early** – before final grades are known.

---

## 1. Problem

Advisors can't personally follow every student. This project asks:

> *Using only background and study-habit information (no grades), can we identify students who are likely to finish the course with a failing grade?*

- **Target:** `At Risk` (1) if final grade `G3 < 10` (scale 0–20), otherwise `Not At Risk` (0).
- **Goal:** an *early-support indicator*, not a final judgment about any student.

## 2. Dataset

- **Source:** [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance) – Mathematics file `student-mat.csv`.
- **Size:** 395 students, 33 columns, no missing values.
- **Origin:** two Portuguese secondary schools (historical data).
- **Class balance:** 265 Not At Risk (67%) vs 130 At Risk (33%).

**Excluded features:** `G1`, `G2` (earlier period grades) and `G3` (final grade) are **not** model inputs. They would not be available in an early-warning scenario. `G3` is used only to build the target. This leaves 30 input features (13 numeric, 17 categorical).

> Citation: P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance.* Proceedings of the 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008), pp. 5–12, Porto, Portugal, April 2008.

## 3. Method

1. **Load & explore** the data: shape, types, missing values, and three charts (final-grade distribution, weekly study time, absences vs final grade).
2. **Create the target** and drop `G1`, `G2`, `G3` from the features.
3. **Split** 80% train (316) / 20% test (79), stratified (`random_state=42`).
4. **Preprocess** with a `ColumnTransformer`: median imputation for numeric columns; most-frequent imputation + One-Hot Encoding for categorical columns.
5. **Compare tree depths** (2–6) to see how complexity affects performance.
6. **Train the final model:** `DecisionTreeClassifier(max_depth=2, class_weight="balanced")` in a scikit-learn `Pipeline`.
7. **Evaluate** against a majority-class baseline (accuracy, precision, recall, F1, confusion matrix).
8. **Interpret** the tree and the feature importances.

**Why a shallow tree?** A tree with two levels is easy to read and explain to a non-technical advisor, which matters in decision support. It also gave the best accuracy and F1 among the depths tried.

**Why `class_weight="balanced"`?** Students at risk are the minority class. Balancing makes the model pay more attention to them.

## 4. Results

| Max depth | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **2 (final)** | **0.722** | **0.577** | **0.577** | **0.577** |
| 3 | 0.608 | 0.432 | 0.615 | 0.508 |
| 4 | 0.658 | 0.481 | 0.500 | 0.491 |
| 5 | 0.658 | 0.474 | 0.346 | 0.400 |
| 6 | 0.658 | 0.474 | 0.346 | 0.400 |

**Final model vs baseline (test set, 79 students; precision/recall/F1 are for the At Risk class)**

| Model | Accuracy | Recall (At Risk) |
|---|---|---|
| Decision Tree (depth 2) | 0.722 | 0.577 |
| Majority-class baseline | 0.671 | 0.000 |

**Confusion matrix (depth 2):** 42 correctly cleared, 15 at-risk students caught, 11 false alarms, 11 at-risk students missed.

**What drives the prediction:** the number of past class failures is the dominant factor (≈82% importance), followed by whether the student receives extra school support (≈18%). Note that school support is likely a *consequence* of struggling, not a cause.

**How to read them**
- The baseline always predicts `Not At Risk`: it looks decent on accuracy but catches **no** at-risk student.
- **Recall (At Risk):** of all students truly at risk, how many did we catch? Missing a student is the costliest mistake.
- **Precision (At Risk):** of all students we flagged, how many were truly at risk?

## 5. How the DSS is used

| Model output | Suggested action |
|---|---|
| **At Risk** | Private academic check-in, tutoring options, study-planning and attendance follow-up |
| **Not At Risk** | Continue normal monitoring (not a guarantee of future success) |

An advisor must always review the context and talk with the student **before** any intervention.

## 6. Limitations & responsible use

1. Small, historical dataset from two Portuguese schools – may not generalize to other institutions.
2. The `G3 < 10` threshold is a project assumption and should be confirmed with the institution.
3. The tree depth was compared on the same test set used for the final evaluation, so the reported performance may be slightly optimistic. Cross-validation would give a fairer estimate.
4. With 79 test students the numbers are noisy: a few students change the metrics noticeably.
5. Some features may reflect socioeconomic circumstances, so predictions can reproduce existing inequalities.
6. This is a **classroom prototype**, not a production student-monitoring system. It must never be used to punish, exclude, or permanently label students.

## 7. How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python Student_Academic_Performance_DSS.py
```

The script downloads the dataset from UCI automatically (internet connection required).

## 8. Project structure

```
├── Student_Academic_Performance_DSS.py   # full analysis & model
└── README.md
```

## 9. Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn

## 10. Author

**Alaa Osama**
