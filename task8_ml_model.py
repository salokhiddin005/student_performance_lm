"""
Task 8: Machine Learning Model — Student Performance Dataset (1,000,000 rows)
==============================================================================
Source  : kaggle.com/datasets/nabeelqureshitiii/student-performance-dataset
Rows    : 1,000,000  (sample of 200,000 used for training speed)
Target  : total_score (regression, 0 – 100)
Features: weekly_self_study_hours, attendance_percentage, class_participation
Models  : Linear Regression | Decision Tree | Random Forest
Metrics : RMSE, MAE, R²,  5-fold CV R²
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

warnings.filterwarnings('ignore')

SAMPLE_SIZE = 200_000   # use 200k of the 1M rows for training

print("=" * 70)
print("  TASK 8: MACHINE LEARNING MODEL — STUDENT PERFORMANCE (1M ROWS)")
print("=" * 70)

# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────
DATA_PATH = os.path.join('data', 'students.csv')

if not os.path.exists(DATA_PATH):
    from download_dataset import download_and_prepare
    df_full = download_and_prepare()
else:
    print(f"\n[1] DATA LOADING")
    print(f"    Reading full dataset (1,000,000 rows)...")
    df_full = pd.read_csv(DATA_PATH)

print(f"    Full dataset shape  : {df_full.shape[0]:>10,} rows  x  {df_full.shape[1]} columns")
print(f"    Missing values      : {df_full.isnull().sum().sum()}")
print(f"\n{df_full.head(5).to_string()}")

# ─────────────────────────────────────────────
# 2. DATA PREPROCESSING
# ─────────────────────────────────────────────
print(f"\n[2] DATA PREPROCESSING")

df_full = df_full.drop(columns=['student_id'], errors='ignore')

FEATURES = ['weekly_self_study_hours', 'attendance_percentage', 'class_participation']
TARGET   = 'total_score'

print(f"    Working sample      : {SAMPLE_SIZE:,} rows (random, seed=42)")
df = df_full.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)

X = df[FEATURES]
y = df[TARGET]

print(f"    Features : {FEATURES}")
print(f"    Target   : {TARGET}")
print(f"\n    Target distribution (sample):")
print(f"      Mean={y.mean():.2f}  Std={y.std():.2f}  Min={y.min():.1f}  Max={y.max():.1f}")

print(f"\n    Feature correlations with {TARGET}:")
corr = df[FEATURES + [TARGET]].corr()[TARGET].drop(TARGET)
for feat, val in corr.items():
    print(f"      {feat:<35} : {val:+.4f}")

print(f"\n    Grade distribution (full 1M rows):")
print(f"    {df_full['grade'].value_counts().sort_index().to_dict()}")

# ─────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT  (80 / 20)
# ─────────────────────────────────────────────
print(f"\n[3] TRAIN / TEST SPLIT")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"    Train : {len(X_train):>7,} rows  (80%)")
print(f"    Test  : {len(X_test):>7,} rows  (20%)")

# ─────────────────────────────────────────────
# 4. FEATURE SELECTION (importance from Random Forest)
# ─────────────────────────────────────────────
print(f"\n[4] FEATURE SELECTION")

rf_selector = Pipeline([
    ('model', RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1))
])
rf_selector.fit(X_train, y_train)

feat_df = (
    pd.DataFrame({'feature': FEATURES, 'importance': rf_selector.named_steps['model'].feature_importances_})
    .sort_values('importance', ascending=False)
)
print(f"    Feature importance (Random Forest):")
print(feat_df.to_string(index=False))

# ─────────────────────────────────────────────
# 5. MODEL TRAINING
# ─────────────────────────────────────────────
print(f"\n[5] MODEL TRAINING  (on {len(X_train):,} training rows)")

models = {
    'Linear Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model',  LinearRegression())
    ]),
    'Decision Tree': Pipeline([
        ('model', DecisionTreeRegressor(max_depth=10, random_state=42))
    ]),
    'Random Forest': Pipeline([
        ('model', RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1))
    ]),
}

results = {}
for name, pipe in models.items():
    print(f"\n    Training {name}...")
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
    cv   = cross_val_score(pipe, X, y, cv=5, scoring='r2', n_jobs=-1)

    results[name] = {
        'RMSE': rmse, 'MAE': mae, 'R2': r2,
        'CV_mean': cv.mean(), 'CV_std': cv.std(),
        'y_pred': y_pred
    }
    print(f"      RMSE           : {rmse:.4f}")
    print(f"      MAE            : {mae:.4f}")
    print(f"      R²             : {r2:.4f}")
    print(f"      CV R² (5-fold) : {cv.mean():.4f} ± {cv.std():.4f}")

# ─────────────────────────────────────────────
# 6. EVALUATION SUMMARY
# ─────────────────────────────────────────────
print(f"\n[6] EVALUATION SUMMARY")
print(f"\n  {'Model':<22} {'RMSE':>8} {'MAE':>8} {'R²':>8} {'CV R²':>10}")
print(f"  {'-' * 60}")
for name, r in results.items():
    print(f"  {name:<22} {r['RMSE']:>8.4f} {r['MAE']:>8.4f} {r['R2']:>8.4f} {r['CV_mean']:>10.4f}")

best_name = max(results, key=lambda k: results[k]['R2'])
print(f"\n  Best model : {best_name}  (R² = {results[best_name]['R2']:.4f})")

# ─────────────────────────────────────────────
# 7. VISUALISATIONS
# ─────────────────────────────────────────────
os.makedirs('outputs', exist_ok=True)

# 7a — Actual vs Predicted (3 panels)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(f'Task 8 — Actual vs Predicted Total Score  (test set: {len(y_test):,} rows)',
             fontsize=13, fontweight='bold')
colors = ['steelblue', 'darkorange', 'seagreen']

for ax, (name, r), color in zip(axes, results.items(), colors):
    sample_idx = np.random.choice(len(y_test), size=min(3000, len(y_test)), replace=False)
    ax.scatter(y_test.iloc[sample_idx], r['y_pred'][sample_idx],
               alpha=0.25, s=10, color=color)
    lo, hi = y_test.min(), y_test.max()
    ax.plot([lo, hi], [lo, hi], 'r--', lw=1.5, label='Perfect fit')
    ax.set_xlabel('Actual Score')
    ax.set_ylabel('Predicted Score')
    ax.set_title(f'{name}\nR²={r["R2"]:.4f}   RMSE={r["RMSE"]:.2f}')
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('outputs/task8_predictions.png', dpi=120, bbox_inches='tight')
print("\n  Saved: outputs/task8_predictions.png")

# 7b — Feature importance
fig2, ax2 = plt.subplots(figsize=(8, 4))
bars = ax2.barh(feat_df['feature'], feat_df['importance'], color=['steelblue', 'darkorange', 'seagreen'])
ax2.set_xlabel('Importance')
ax2.set_title('Random Forest — Feature Importances')
ax2.invert_yaxis()
for bar, val in zip(bars, feat_df['importance']):
    ax2.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
             f'{val:.3f}', va='center', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/task8_feature_importance.png', dpi=120, bbox_inches='tight')
print("  Saved: outputs/task8_feature_importance.png")

# 7c — Score distribution
fig3, ax3 = plt.subplots(figsize=(9, 4))
ax3.hist(y, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
ax3.axvline(y.mean(), color='red', linestyle='--', lw=1.5, label=f'Mean={y.mean():.1f}')
ax3.set_xlabel('Total Score')
ax3.set_ylabel('Count')
ax3.set_title(f'Distribution of Total Score  (sample: {SAMPLE_SIZE:,} rows)')
ax3.legend()
plt.tight_layout()
plt.savefig('outputs/task8_score_distribution.png', dpi=120, bbox_inches='tight')
print("  Saved: outputs/task8_score_distribution.png")

# 7d — Correlation heatmap
fig4, ax4 = plt.subplots(figsize=(6, 4))
corr_matrix = df[FEATURES + [TARGET]].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0,
            square=True, ax=ax4, linewidths=0.5)
ax4.set_title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('outputs/task8_correlation_heatmap.png', dpi=120, bbox_inches='tight')
print("  Saved: outputs/task8_correlation_heatmap.png")

print(f"\n{'=' * 70}")
print("  Task 8 Complete!")
print(f"{'=' * 70}\n")
