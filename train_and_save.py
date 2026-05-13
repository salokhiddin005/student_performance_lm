"""
Train and save the best model (Random Forest) for Flask deployment.
Uses 200,000 rows sampled from the 1,000,000 row dataset.
Run this once before starting app.py.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib

DATA_PATH  = os.path.join('data', 'students.csv')
MODEL_PATH = os.path.join('models', 'student_model.pkl')
SAMPLE_SIZE = 200_000

FEATURES = ['weekly_self_study_hours', 'attendance_percentage', 'class_participation']
TARGET   = 'total_score'

print("=" * 55)
print("  Training model for deployment (Task 9)")
print("=" * 55)

if not os.path.exists(DATA_PATH):
    from download_dataset import download_and_prepare
    df_full = download_and_prepare()
else:
    df_full = pd.read_csv(DATA_PATH)
    print(f"Full dataset loaded : {len(df_full):,} rows")

df = df_full.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
print(f"Training sample     : {len(df):,} rows")

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline = Pipeline([
    ('model', RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1))
])

print("Training Random Forest...")
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print(f"\nModel evaluation on test set (20% of sample):")
print(f"  RMSE : {rmse:.4f}")
print(f"  MAE  : {mae:.4f}")
print(f"  R²   : {r2:.4f}")

os.makedirs('models', exist_ok=True)
joblib.dump(pipeline, MODEL_PATH)
print(f"\nModel saved  →  {MODEL_PATH}")
print("Ready to run:  python app.py")
