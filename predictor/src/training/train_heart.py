import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

import os

# 1. Load Data
# Use absolute path relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, '../../data/heart_disease_uci.csv')

try:
    df = pd.read_csv(DATA_PATH)
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print(f"Error: {DATA_PATH} not found.")
    exit()

# Used for handling original dataset having different column names sometimes, 
# ensuring we map to the expected ones based on the spec.
# Spec: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
# The UCI dataset might have slightly different names or extra columns. 
# We'll assume standard columns or rename if necessary after inspection.
# For now, let's print columns to be sure.
print("Columns:", df.columns)

# Basic cleaning if needed (e.g., replace '?' with NaN)
df.replace('?', np.nan, inplace=True)

# Define features and target. 
# Assuming target is 'num' (0=no disease, 1-4=disease) or 'target'
if 'num' in df.columns:
    df['target'] = df['num'].apply(lambda x: 1 if x > 0 else 0)
    X = df.drop(['num', 'target', 'id', 'dataset'], axis=1, errors='ignore') # Drop 'id' and 'dataset' if they exist
    y = df['target']
elif 'target' in df.columns:
    X = df.drop('target', axis=1)
    y = df['target']
else:
    print("Target column not found!")
    exit()

# 2. Preprocessing
# Numeric features
numeric_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
# Categorical features
categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

# Check which of these are actually in X
numeric_features = [f for f in numeric_features if f in X.columns]
categorical_features = [f for f in categorical_features if f in X.columns]

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# 3. Model Pipeline
# Using class_weight='balanced' to handle potential class imbalance
clf = Pipeline(steps=[('preprocessor', preprocessor),
                      ('classifier', RandomForestClassifier(n_estimators=100, 
                                                            class_weight='balanced', 
                                                            random_state=42))])

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 5. Training
print("Training model...")
clf.fit(X_train, y_train)

# 6. Evaluation
print("Evaluating model...")
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 7. Save Model
MODEL_PATH = os.path.join(BASE_DIR, '../../models/heart_model.joblib')
joblib.dump(clf, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")
