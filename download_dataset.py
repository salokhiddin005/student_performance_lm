"""
Downloads the Student Performance dataset (1,000,000 rows) from Kaggle
and saves it locally to data/students.csv
"""

import kagglehub
import pandas as pd
import shutil
import os


def download_and_prepare():
    print("Downloading dataset from Kaggle...")
    path = kagglehub.dataset_download("nabeelqureshitiii/student-performance-dataset")
    print(f"Downloaded to: {path}")

    src = os.path.join(path, "student_performance.csv")
    os.makedirs("data", exist_ok=True)
    dst = os.path.join("data", "students.csv")
    shutil.copy(src, dst)

    df = pd.read_csv(dst)
    print(f"Dataset saved: {len(df):,} rows  x  {len(df.columns)} columns  →  data/students.csv")
    return df


if __name__ == "__main__":
    df = download_and_prepare()
    print(df.head())
    print(df.dtypes)
