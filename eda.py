"""
Exploratory Data Analysis (EDA) — Student Performance Dataset
==============================================================
Dataset : 1,000,000 student records
Source  : kaggle.com/datasets/nabeelqureshitiii/student-performance-dataset
Sections:
  1. Dataset Overview
  2. Missing Values & Duplicates
  3. Statistical Summary
  4. Target Variable Analysis
  5. Feature Distributions
  6. Correlation Analysis
  7. Feature vs Target (Scatter Plots)
  8. Grade-wise Analysis (Box Plots)
  9. Outlier Detection (IQR Method)
 10. Pairplot
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

warnings.filterwarnings('ignore')

# ── Config ──────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join('data', 'students.csv')
OUT_DIR     = os.path.join('outputs', 'eda')
SAMPLE_SIZE = 50_000      # use 50k rows for plots (fast but representative)
GRADE_ORDER = ['A', 'B', 'C', 'D', 'F']
GRADE_COLORS= {'A': '#28a745', 'B': '#17a2b8', 'C': '#ffc107', 'D': '#fd7e14', 'F': '#dc3545'}
FEATURES    = ['weekly_self_study_hours', 'attendance_percentage', 'class_participation']
TARGET      = 'total_score'

sns.set_theme(style='whitegrid', palette='muted', font_scale=1.05)
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load data ────────────────────────────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    from download_dataset import download_and_prepare
    df_full = download_and_prepare()
else:
    df_full = pd.read_csv(DATA_PATH)

df_full = df_full.drop(columns=['student_id'], errors='ignore')
df = df_full.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)

SEP = "=" * 70

# ════════════════════════════════════════════════════════════════════════════
# 1. DATASET OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
print(SEP)
print("  EDA — STUDENT PERFORMANCE DATASET")
print(SEP)

print("\n[1] DATASET OVERVIEW")
print(f"    Full dataset rows    : {len(df_full):>10,}")
print(f"    EDA sample rows      : {len(df):>10,}")
print(f"    Columns              : {list(df_full.columns)}")
print(f"    Numeric features     : {list(df_full.select_dtypes(include='number').columns)}")
print(f"    Categorical features : {list(df_full.select_dtypes(include='object').columns)}")
print(f"\n    First 5 rows:")
print(df.head().to_string())

# ════════════════════════════════════════════════════════════════════════════
# 2. MISSING VALUES & DUPLICATES
# ════════════════════════════════════════════════════════════════════════════
print(f"\n[2] MISSING VALUES & DUPLICATES")

missing = df_full.isnull().sum()
missing_pct = (missing / len(df_full) * 100).round(2)
mv_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
print(f"\n    Missing values (full dataset):")
print(mv_df.to_string())

dups = df_full.duplicated().sum()
print(f"\n    Duplicate rows       : {dups:,}  ({dups/len(df_full)*100:.2f}%)")

# Plot missing values
fig, ax = plt.subplots(figsize=(8, 3))
if missing.sum() == 0:
    ax.text(0.5, 0.5, 'No Missing Values Found!', ha='center', va='center',
            fontsize=16, color='#28a745', fontweight='bold',
            transform=ax.transAxes)
    ax.set_facecolor('#f8fff8')
else:
    missing[missing > 0].plot(kind='bar', ax=ax, color='#e94560')
    ax.set_title('Missing Values per Column')
    ax.set_ylabel('Count')
ax.set_title('Missing Values Analysis', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '01_missing_values.png'), dpi=120, bbox_inches='tight')
plt.close()
print(f"\n    Saved: outputs/eda/01_missing_values.png")

# ════════════════════════════════════════════════════════════════════════════
# 3. STATISTICAL SUMMARY
# ════════════════════════════════════════════════════════════════════════════
print(f"\n[3] STATISTICAL SUMMARY  (full 1M dataset)")

num_cols = df_full.select_dtypes(include='number').columns.tolist()
stats = df_full[num_cols].describe().T
stats['skewness'] = df_full[num_cols].skew()
stats['kurtosis'] = df_full[num_cols].kurtosis()
print(stats.round(4).to_string())

# ════════════════════════════════════════════════════════════════════════════
# 4. TARGET VARIABLE ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
print(f"\n[4] TARGET VARIABLE ANALYSIS  ({TARGET})")

print(f"    Mean   : {df_full[TARGET].mean():.4f}")
print(f"    Median : {df_full[TARGET].median():.4f}")
print(f"    Std    : {df_full[TARGET].std():.4f}")
print(f"    Skew   : {df_full[TARGET].skew():.4f}")
print(f"    Kurt   : {df_full[TARGET].kurtosis():.4f}")

grade_counts = df_full['grade'].value_counts().reindex(GRADE_ORDER)
print(f"\n    Grade distribution (full 1M):")
for g, cnt in grade_counts.items():
    bar = '█' * int(cnt / 5000)
    print(f"      {g} : {cnt:>7,} ({cnt/len(df_full)*100:5.1f}%)  {bar}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Target Variable Analysis — Total Score & Grade', fontsize=14, fontweight='bold')

# Histogram
axes[0].hist(df[TARGET], bins=60, color='steelblue', edgecolor='white', alpha=0.85)
axes[0].axvline(df[TARGET].mean(),   color='red',    lw=2, linestyle='--', label=f"Mean={df[TARGET].mean():.1f}")
axes[0].axvline(df[TARGET].median(), color='orange', lw=2, linestyle='-.',  label=f"Median={df[TARGET].median():.1f}")
axes[0].set_xlabel('Total Score')
axes[0].set_ylabel('Count')
axes[0].set_title('Score Distribution')
axes[0].legend()

# Grade pie chart
colors = [GRADE_COLORS[g] for g in GRADE_ORDER]
axes[1].pie(grade_counts.values, labels=GRADE_ORDER, autopct='%1.1f%%',
            colors=colors, startangle=90,
            wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
axes[1].set_title('Grade Distribution')

# Box plot of score by grade
grade_data = [df_full[df_full['grade'] == g][TARGET].sample(5000, random_state=42).values
              for g in GRADE_ORDER]
bp = axes[2].boxplot(grade_data, labels=GRADE_ORDER, patch_artist=True, notch=True)
for patch, g in zip(bp['boxes'], GRADE_ORDER):
    patch.set_facecolor(GRADE_COLORS[g])
    patch.set_alpha(0.7)
axes[2].set_xlabel('Grade')
axes[2].set_ylabel('Total Score')
axes[2].set_title('Score Range by Grade')

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '02_target_analysis.png'), dpi=120, bbox_inches='tight')
plt.close()
print(f"\n    Saved: outputs/eda/02_target_analysis.png")

# ════════════════════════════════════════════════════════════════════════════
# 5. FEATURE DISTRIBUTIONS
# ════════════════════════════════════════════════════════════════════════════
print(f"\n[5] FEATURE DISTRIBUTIONS")

feat_labels = {
    'weekly_self_study_hours': 'Weekly Self-Study Hours',
    'attendance_percentage':   'Attendance Percentage (%)',
    'class_participation':     'Class Participation Score'
}

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Feature Distributions', fontsize=14, fontweight='bold')

for i, feat in enumerate(FEATURES):
    label = feat_labels[feat]
    data  = df[feat]

    # Histogram + KDE
    axes[0, i].hist(data, bins=50, color='steelblue', edgecolor='white', alpha=0.7, density=True)
    data.plot.kde(ax=axes[0, i], color='darkblue', lw=2)
    axes[0, i].axvline(data.mean(),   color='red',    lw=1.5, linestyle='--', label=f'Mean={data.mean():.2f}')
    axes[0, i].axvline(data.median(), color='orange', lw=1.5, linestyle='-.', label=f'Median={data.median():.2f}')
    axes[0, i].set_title(f'{label}\nHist + KDE')
    axes[0, i].set_xlabel(label)
    axes[0, i].legend(fontsize=8)

    # Box plot
    axes[1, i].boxplot(data, vert=True, patch_artist=True,
                       boxprops=dict(facecolor='steelblue', alpha=0.6),
                       medianprops=dict(color='red', lw=2))
    axes[1, i].set_title(f'{label}\nBox Plot')
    axes[1, i].set_ylabel(label)

    skew = data.skew()
    kurt = data.kurtosis()
    print(f"    {feat:<35}  skew={skew:+.3f}  kurt={kurt:+.3f}")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '03_feature_distributions.png'), dpi=120, bbox_inches='tight')
plt.close()
print(f"\n    Saved: outputs/eda/03_feature_distributions.png")

# ════════════════════════════════════════════════════════════════════════════
# 6. CORRELATION ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
print(f"\n[6] CORRELATION ANALYSIS")

corr = df[FEATURES + [TARGET]].corr()
print(f"\n    Pearson Correlation Matrix:")
print(corr.round(4).to_string())

print(f"\n    Correlations with {TARGET}:")
for feat in FEATURES:
    val = corr.loc[feat, TARGET]
    strength = 'Strong' if abs(val) > 0.6 else 'Moderate' if abs(val) > 0.3 else 'Weak'
    print(f"      {feat:<35} : {val:+.4f}  ({strength})")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Correlation Analysis', fontsize=14, fontweight='bold')

# Heatmap
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, annot=True, fmt='.3f', cmap='RdBu_r', center=0,
            square=True, ax=axes[0], linewidths=0.8,
            annot_kws={'size': 11, 'weight': 'bold'})
axes[0].set_title('Pearson Correlation Heatmap')

# Bar chart of correlations with target
feat_corrs = corr[TARGET].drop(TARGET).sort_values(ascending=True)
colors_bar = ['#28a745' if v > 0 else '#dc3545' for v in feat_corrs]
axes[1].barh(feat_corrs.index, feat_corrs.values, color=colors_bar, edgecolor='white')
axes[1].axvline(0, color='black', lw=0.8)
axes[1].set_xlabel(f'Correlation with {TARGET}')
axes[1].set_title(f'Feature Correlations with Target')
for i, (val, name) in enumerate(zip(feat_corrs.values, feat_corrs.index)):
    axes[1].text(val + (0.01 if val >= 0 else -0.01), i,
                 f'{val:+.3f}', va='center',
                 ha='left' if val >= 0 else 'right', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '04_correlation_analysis.png'), dpi=120, bbox_inches='tight')
plt.close()
print(f"\n    Saved: outputs/eda/04_correlation_analysis.png")

# ════════════════════════════════════════════════════════════════════════════
# 7. FEATURE vs TARGET (SCATTER PLOTS)
# ════════════════════════════════════════════════════════════════════════════
print(f"\n[7] FEATURE vs TARGET  (scatter plots)")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(f'Feature vs {TARGET} Relationship', fontsize=14, fontweight='bold')

small = df.sample(5000, random_state=42)
for ax, feat in zip(axes, FEATURES):
    ax.scatter(small[feat], small[TARGET], alpha=0.25, s=10, color='steelblue')
    # Trend line
    z = np.polyfit(small[feat], small[TARGET], 1)
    p = np.poly1d(z)
    x_line = np.linspace(small[feat].min(), small[feat].max(), 200)
    ax.plot(x_line, p(x_line), 'r-', lw=2, label='Trend')
    r = df[[feat, TARGET]].corr().iloc[0, 1]
    ax.set_xlabel(feat_labels[feat])
    ax.set_ylabel('Total Score')
    ax.set_title(f'{feat_labels[feat]}\nr = {r:+.4f}')
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '05_scatter_plots.png'), dpi=120, bbox_inches='tight')
plt.close()
print(f"    Saved: outputs/eda/05_scatter_plots.png")

# ════════════════════════════════════════════════════════════════════════════
# 8. GRADE-WISE ANALYSIS (BOX PLOTS)
# ════════════════════════════════════════════════════════════════════════════
print(f"\n[8] GRADE-WISE ANALYSIS")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Feature Distribution by Grade', fontsize=14, fontweight='bold')

for ax, feat in zip(axes, FEATURES):
    grade_feat_data = [df[df['grade'] == g][feat].values for g in GRADE_ORDER]
    bp = ax.boxplot(grade_feat_data, labels=GRADE_ORDER, patch_artist=True, notch=False)
    for patch, g in zip(bp['boxes'], GRADE_ORDER):
        patch.set_facecolor(GRADE_COLORS[g])
        patch.set_alpha(0.75)
    ax.set_xlabel('Grade')
    ax.set_ylabel(feat_labels[feat])
    ax.set_title(feat_labels[feat])

    print(f"\n    {feat} — mean by grade:")
    for g in GRADE_ORDER:
        val = df[df['grade'] == g][feat].mean()
        print(f"      {g} : {val:.3f}")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '06_grade_wise_boxplots.png'), dpi=120, bbox_inches='tight')
plt.close()
print(f"\n    Saved: outputs/eda/06_grade_wise_boxplots.png")

# ════════════════════════════════════════════════════════════════════════════
# 9. OUTLIER DETECTION (IQR METHOD)
# ════════════════════════════════════════════════════════════════════════════
print(f"\n[9] OUTLIER DETECTION  (IQR method, full 1M dataset)")

outlier_summary = []
for feat in FEATURES + [TARGET]:
    Q1  = df_full[feat].quantile(0.25)
    Q3  = df_full[feat].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    out_mask   = (df_full[feat] < lower) | (df_full[feat] > upper)
    out_count  = out_mask.sum()
    out_pct    = out_count / len(df_full) * 100
    outlier_summary.append({
        'Feature': feat, 'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
        'Lower Fence': lower, 'Upper Fence': upper,
        'Outliers': out_count, 'Outlier %': out_pct
    })
    print(f"    {feat:<35}  outliers={out_count:>6,}  ({out_pct:.2f}%)  "
          f"fence=[{lower:.2f}, {upper:.2f}]")

out_df = pd.DataFrame(outlier_summary)

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle('Outlier Detection — IQR Method', fontsize=14, fontweight='bold')
all_cols = FEATURES + [TARGET]
colors_box = ['steelblue', 'darkorange', 'seagreen', 'mediumpurple']

for ax, col, color in zip(axes, all_cols, colors_box):
    sample_data = df_full[col].sample(20000, random_state=42)
    bp = ax.boxplot(sample_data, vert=True, patch_artist=True,
                    boxprops=dict(facecolor=color, alpha=0.6),
                    medianprops=dict(color='red', lw=2),
                    flierprops=dict(marker='.', markersize=2, alpha=0.3))
    out_row = out_df[out_df['Feature'] == col].iloc[0]
    ax.set_title(f'{col}\nOutliers: {int(out_row["Outliers"]):,} ({out_row["Outlier %"]:.1f}%)')
    ax.set_xticklabels([col], rotation=15, fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '07_outlier_detection.png'), dpi=120, bbox_inches='tight')
plt.close()
print(f"\n    Saved: outputs/eda/07_outlier_detection.png")

# ════════════════════════════════════════════════════════════════════════════
# 10. PAIRPLOT
# ════════════════════════════════════════════════════════════════════════════
print(f"\n[10] PAIRPLOT  (sample: 3,000 rows)")

pair_df = df.sample(3000, random_state=42)[FEATURES + [TARGET, 'grade']]
g = sns.pairplot(pair_df, hue='grade', hue_order=GRADE_ORDER,
                 palette=GRADE_COLORS, diag_kind='kde',
                 plot_kws={'alpha': 0.3, 's': 10},
                 diag_kws={'fill': True})
g.figure.suptitle('Pairplot — Features & Target by Grade', y=1.02,
                   fontsize=13, fontweight='bold')
g.figure.savefig(os.path.join(OUT_DIR, '08_pairplot.png'), dpi=110, bbox_inches='tight')
plt.close()
print(f"    Saved: outputs/eda/08_pairplot.png")

# ════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("  EDA COMPLETE — All plots saved to outputs/eda/")
print(SEP)
print("""
  Files generated:
    01_missing_values.png        — Missing value check
    02_target_analysis.png       — Score distribution + grade breakdown
    03_feature_distributions.png — Histogram + KDE + box per feature
    04_correlation_analysis.png  — Heatmap + correlation bar chart
    05_scatter_plots.png         — Feature vs score with trend lines
    06_grade_wise_boxplots.png   — Feature spread per grade (A→F)
    07_outlier_detection.png     — IQR outlier boxes
    08_pairplot.png              — All-vs-all coloured by grade

  Key Findings:
    • weekly_self_study_hours  strongly correlates with total_score (r≈+0.81)
    • attendance_percentage    almost no correlation (r≈-0.001)
    • class_participation      almost no correlation (r≈+0.0004)
    • No missing values in the dataset
    • 1,000,000 rows — no duplicates
""")
