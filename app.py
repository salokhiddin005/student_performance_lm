"""
Task 9: End-to-End Data Science Project — Flask Deployment
===========================================================
Dataset : 1,000,000 student records
Input   : study hours, attendance %, class participation
Output  : predicted total score + grade

Run:
    python train_and_save.py   (once)
    python app.py
    Open: http://127.0.0.1:5000
"""

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

MODEL_PATH = os.path.join('models', 'student_model.pkl')
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def score_to_grade(score):
    if score >= 90: return 'A', '#28a745'
    if score >= 80: return 'B', '#17a2b8'
    if score >= 70: return 'C', '#ffc107'
    if score >= 60: return 'D', '#fd7e14'
    return 'F', '#dc3545'


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return "Model not loaded — run train_and_save.py first.", 500

    study_time    = float(request.form.get('study_time', 15))
    attendance    = float(request.form.get('attendance', 80))
    participation = float(request.form.get('participation', 5))

    input_df = pd.DataFrame([{
        'weekly_self_study_hours': study_time,
        'attendance_percentage':   attendance,
        'class_participation':     participation,
    }])

    raw   = float(model.predict(input_df)[0])
    score = round(np.clip(raw, 0.0, 100.0), 1)
    grade, color = score_to_grade(score)

    return render_template('result.html',
        score=score, grade=grade, color=color,
        study_time=study_time,
        attendance=attendance,
        participation=participation,
    )


if __name__ == '__main__':
    if model is None:
        print("WARNING: Model not found. Run train_and_save.py first.")
    app.run(debug=True, port=5000)
