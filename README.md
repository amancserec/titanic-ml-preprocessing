# 🚢 Titanic — Data Cleaning & Preprocessing

Complete data preprocessing pipeline for the Titanic dataset, built as part of an AI/ML internship task.

## What This Project Covers

1. **Exploratory Data Analysis (EDA)** — data types, distributions, missing values
2. **Handling Missing Values** — median imputation (Age), mode imputation (Embarked), column drop (Cabin)
3. **Encoding Categorical Features** — Label Encoding (Sex), One-Hot Encoding (Embarked)
4. **Outlier Detection & Removal** — IQR method with boxplot visualization
5. **Feature Scaling** — Standardization (Z-score) and Normalization (Min-Max)
6. **Train/Test Split** — 80/20 stratified split

## Project Structure

```
titanic-ml-preprocessing/
├── titanic.csv                        # Dataset (891 passengers)
├── titanic_preprocessing.ipynb        # Full Jupyter notebook with visualizations
├── titanic_preprocessing.py           # Standalone Python script version
├── README.md                          # This file
└── *.png                              # Generated visualizations (after running)
```

## Quick Start

### Run the Jupyter Notebook
```bash
jupyter notebook titanic_preprocessing.ipynb
```

### Or run the Python script
```bash
python3 titanic_preprocessing.py
```

## Dataset

**Source:** [Titanic Dataset](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv) — 891 rows × 12 columns

| Column | Type | Description |
|--------|------|-------------|
| PassengerId | int | Unique ID |
| Survived | int | 0 = No, 1 = Yes (target) |
| Pclass | int | Ticket class (1, 2, 3) |
| Name | str | Passenger name |
| Sex | str | male/female |
| Age | float | Age in years |
| SibSp | int | # of siblings/spouses aboard |
| Parch | int | # of parents/children aboard |
| Ticket | str | Ticket number |
| Fare | float | Passenger fare |
| Cabin | str | Cabin number |
| Embarked | str | Port of embarkation (C, Q, S) |

## Pipeline Summary

```
Raw Data (891 × 12)
    │
    ▼
EDA — Explore distributions, missing values, correlations
    │
    ▼
Handle Missing Values
  ├── Age:     median imputation (28.0)
  ├── Cabin:   dropped (77% missing)
  └── Embarked: mode imputation ("S")
    │
    ▼
Drop Non-Useful Columns (Name, Ticket)
    │
    ▼
Encode Categoricals
  ├── Sex:     Label Encoding (male=1, female=0)
  └── Embarked: One-Hot Encoding (3 columns)
    │
    ▼
Remove Outliers (IQR method on Age, Fare)
    │
    ▼
Feature Scaling
  ├── StandardScaler (Z-score: mean=0, std=1)
  └── MinMaxScaler (range: [0, 1])
    │
    ▼
Train/Test Split (80/20, stratified)
```

## Interview Questions Answered

**1. What are the different types of missing data?**
- **MCAR** (Missing Completely At Random): no pattern, e.g., random data entry error
- **MAR** (Missing At Random): missingness depends on observed data, e.g., younger passengers less likely to have age recorded
- **MNAR** (Missing Not At Random): missingness depends on the missing value itself, e.g., people with very high income refuse to disclose

**2. How do you handle categorical variables?**
- **Label Encoding**: assign integer labels (0, 1, 2...). Good for binary/ordinal data (e.g., Sex)
- **One-Hot Encoding**: create binary columns per category. Good for nominal data (e.g., Embarked)
- **Target Encoding**: replace category with mean of target variable (risk of leakage)

**3. Difference between normalization and standardization?**
- **Normalization (Min-Max)**: scales to [0, 1]. Formula: `(x - min) / (max - min)`. Sensitive to outliers.
- **Standardization (Z-score)**: centers at 0 with std=1. Formula: `(x - mean) / std`. Less sensitive to outliers. Preferred for most ML algorithms.

**4. How do you detect outliers?**
- **IQR Method**: values below `Q1 - 1.5×IQR` or above `Q3 + 1.5×IQR` are outliers
- **Z-score**: values with |z| > 3 are outliers
- **Visual**: boxplots, scatter plots, histograms

**5. Why is preprocessing important in ML?**
- Garbage in → garbage out. Models assume clean, numerical, scaled data
- Missing values cause errors in most algorithms
- Unscaled features bias models toward larger-magnitude features
- Outliers skew statistical measures and model training

**6. One-hot encoding vs label encoding?**
- Label encoding implies ordinal relationship (0 < 1 < 2), which may mislead models
- One-hot avoids this but increases dimensionality (curse of dimensionality)
- Use label for binary/ordinal; one-hot for nominal with few categories

**7. How do you handle data imbalance?**
- **Oversampling**: SMOTE, random oversampling of minority class
- **Undersampling**: reduce majority class
- **Class weights**: penalize misclassification of minority class
- **Evaluation**: use F1, precision/recall instead of accuracy

**8. Can preprocessing affect model accuracy?**
- Absolutely. Wrong imputation can introduce bias. Over-aggressive outlier removal loses information. Wrong scaling hurts distance-based algorithms (KNN, SVM). Always validate with cross-validation.
