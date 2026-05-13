# Student Performance Predictor

An end-to-end machine learning project that predicts student total scores based on study habits, built with Python, Scikit-learn, and Flask.

## Dataset

- **Source:** [Kaggle — nabeelqureshitiii/student-performance-dataset](https://www.kaggle.com/datasets/nabeelqureshitiii/student-performance-dataset)
- **Size:** 1,000,000 student records
- **Features:** `weekly_self_study_hours`, `attendance_percentage`, `class_participation`
- **Target:** `total_score` (0–100)

## Project Structure

```
student-performance-predictor/
├── data/                          # Dataset (auto-downloaded via kagglehub)
├── models/                        # Saved trained model
├── outputs/
│   ├── eda/                       # EDA plots (8 charts)
│   └── task8_*.png                # Model evaluation plots
├── templates/
│   ├── index.html                 # Flask input form
│   └── result.html                # Prediction result page
├── eda.py                         # Exploratory Data Analysis
├── task8_ml_model.py              # Task 8 — ML model training & evaluation
├── train_and_save.py              # Train & save model for deployment
├── download_dataset.py            # Download dataset via kagglehub
├── app.py                         # Flask web application
└── requirements.txt
```

## ML Models Compared (Task 8)

| Model | RMSE | MAE | R² | CV R² |
|---|---|---|---|---|
| Linear Regression | 8.9966 | 7.1538 | 0.6619 | 0.6600 |
| Decision Tree | 8.2929 | 6.1545 | 0.7128 | 0.7092 |
| **Random Forest** | **8.2225** | **6.1144** | **0.7176** | **0.7152** |

**Best Model:** Random Forest (R² = 0.7176)

## EDA Highlights

- `weekly_self_study_hours` strongly correlates with score — **r = +0.81**
- Grade A students study **19.4 hrs/week** vs **1.7 hrs/week** for grade F
- No missing values across all 1,000,000 rows
- Outliers < 0.5% in all features

## Setup & Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run EDA
```bash
python eda.py
```

### 3. Train the ML model (Task 8)
```bash
python task8_ml_model.py
```

### 4. Deploy the Flask app (Task 9)
```bash
python train_and_save.py   # train & save model
python app.py              # start web server
```
Open **http://127.0.0.1:5000** in your browser.

## Web App

The Flask app takes three inputs and returns a predicted score + letter grade:

| Input | Range |
|---|---|
| Weekly Self-Study Hours | 0 – 40 hrs |
| Attendance Percentage | 0 – 100% |
| Class Participation Score | 0 – 10 |

## Requirements

```
numpy
pandas
scikit-learn
matplotlib
seaborn
flask
joblib
kagglehub
```

## Tasks Covered

- **Task 8:** Data preprocessing, feature selection, train/test split, model training (Linear Regression, Decision Tree, Random Forest), evaluation (RMSE, MAE, R²)
- **Task 9:** End-to-end pipeline with Flask deployment, interactive UI, real-time predictions
