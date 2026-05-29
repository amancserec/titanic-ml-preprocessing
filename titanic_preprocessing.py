"""
Titanic Data Cleaning & Preprocessing Pipeline
AI/ML Internship Task 1
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder

# ── Setup ──
sns.set_style('whitegrid')
pd.set_option('display.max_columns', 20)

# ══════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════
df = pd.read_csv('titanic.csv')
print(f"Shape: {df.shape}")
print(f"\n=== Missing Values ===")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
print(pd.DataFrame({'Count': missing, '%': missing_pct})[missing > 0])
print(f"\nDuplicates: {df.duplicated().sum()}")

# ══════════════════════════════════════════
# 2. HANDLE MISSING VALUES
# ══════════════════════════════════════════
df_clean = df.copy()

# Age → median
age_median = df_clean['Age'].median()
df_clean['Age'].fillna(age_median, inplace=True)
print(f"\nAge: filled with median = {age_median}")

# Cabin → drop (77% missing)
df_clean.drop('Cabin', axis=1, inplace=True)
print("Cabin: dropped column")

# Embarked → mode
emb_mode = df_clean['Embarked'].mode()[0]
df_clean['Embarked'].fillna(emb_mode, inplace=True)
print(f"Embarked: filled with mode = '{emb_mode}'")

print(f"Remaining missing: {df_clean.isnull().sum().sum()}")

# ══════════════════════════════════════════
# 3. DROP NON-USEFUL COLUMNS
# ══════════════════════════════════════════
df_clean.drop(['Name', 'Ticket', 'PassengerId'], axis=1, inplace=True)
print(f"\nDropped Name, Ticket, PassengerId → Shape: {df_clean.shape}")

# ══════════════════════════════════════════
# 4. ENCODE CATEGORICALS
# ══════════════════════════════════════════
le = LabelEncoder()
df_clean['Sex'] = le.fit_transform(df_clean['Sex'])
print(f"Sex encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")

df_encoded = pd.get_dummies(df_clean, columns=['Embarked'], prefix='Embarked', dtype=int)
print(f"Embarked one-hot encoded → Shape: {df_encoded.shape}")

# ══════════════════════════════════════════
# 5. OUTLIER REMOVAL (IQR)
# ══════════════════════════════════════════
def remove_outliers_iqr(data, col):
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    before = len(data)
    data = data[(data[col] >= lower) & (data[col] <= upper)]
    print(f"  {col}: {before - len(data)} outliers removed (bounds [{lower:.1f}, {upper:.1f}])")
    return data

print(f"\nOutlier removal (IQR):")
for col in ['Age', 'Fare']:
    df_encoded = remove_outliers_iqr(df_encoded, col)

print(f"Shape after outlier removal: {df_encoded.shape}")

# ══════════════════════════════════════════
# 6. FEATURE SCALING
# ══════════════════════════════════════════
X = df_encoded.drop('Survived', axis=1)
y = df_encoded['Survived']

# Standardization
scaler_std = StandardScaler()
X_std = pd.DataFrame(scaler_std.fit_transform(X), columns=X.columns)

# Normalization
scaler_mm = MinMaxScaler()
X_norm = pd.DataFrame(scaler_mm.fit_transform(X), columns=X.columns)

print(f"\nStandardized → mean={X_std.mean().mean():.4f}, std={X_std.std().mean():.4f}")
print(f"Normalized   → min={X_norm.min().min():.4f}, max={X_norm.max().max():.4f}")

# ══════════════════════════════════════════
# 7. TRAIN/TEST SPLIT
# ══════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
    X_std, y, test_size=0.2, random_state=42, stratify=y
)

# ══════════════════════════════════════════
# 8. VISUALIZATIONS
# ══════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Missing values heatmap
sns.heatmap(df.isnull(), cbar=True, yticklabels=False, cmap='viridis', ax=axes[0][0])
axes[0][0].set_title('Missing Values (Original)')

# Age distribution before/after
df['Age'].hist(bins=30, ax=axes[0][1], color='red', alpha=0.7)
axes[0][1].set_title('Age — Before Imputation')
df_clean['Age'].hist(bins=30, ax=axes[0][2], color='green', alpha=0.7)
axes[0][2].set_title('Age — After Imputation')

# Fare boxplot before/after
sns.boxplot(data=df, y='Fare', ax=axes[1][0], color='red')
axes[1][0].set_title('Fare — Before Outlier Removal')
sns.boxplot(data=df_encoded, y='Fare', ax=axes[1][1], color='green')
axes[1][1].set_title('Fare — After Outlier Removal')

# Correlation heatmap
corr = X_std.copy()
corr['Survived'] = y.values
sns.heatmap(corr.corr(), annot=True, cmap='coolwarm', center=0, fmt='.2f',
            ax=axes[1][2], annot_kws={'size': 8})
axes[1][2].set_title('Correlation Heatmap')

plt.tight_layout()
plt.savefig('preprocessing_summary.png', dpi=150, bbox_inches='tight')
print("\nSaved: preprocessing_summary.png")

# ══════════════════════════════════════════
# 9. PRINT SUMMARY
# ══════════════════════════════════════════
print("\n" + "=" * 55)
print("PIPELINE COMPLETE")
print("=" * 55)
print(f"  Raw data:           {df.shape[0]} rows × {df.shape[1]} cols")
print(f"  After cleaning:     {df_clean.shape}")
print(f"  After outlier rem:  {df_encoded.shape}")
print(f"  Final features:     {X.shape[1]}")
print(f"  Train / Test:       {X_train.shape[0]} / {X_test.shape[0]}")
print(f"  Target balance:     {y.value_counts().to_dict()}")
print("=" * 55)
