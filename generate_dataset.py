import numpy as np
import pandas as pd
import os


def generate_student_data(n=1000, seed=42):
    np.random.seed(seed)

    genders = np.random.choice(['male', 'female'], n, p=[0.48, 0.52])

    ethnicities = np.random.choice(
        ['group A', 'group B', 'group C', 'group D', 'group E'],
        n, p=[0.09, 0.19, 0.32, 0.26, 0.14]
    )

    parent_edu = np.random.choice([
        "some high school", "high school", "some college",
        "associate's degree", "bachelor's degree", "master's degree"
    ], n, p=[0.18, 0.20, 0.22, 0.22, 0.13, 0.05])

    lunch = np.random.choice(['standard', 'free/reduced'], n, p=[0.65, 0.35])
    test_prep = np.random.choice(['none', 'completed'], n, p=[0.64, 0.36])

    adjustment = (
        np.where(genders == 'male', 2, 0) +
        np.where(ethnicities == 'group A', -8,
            np.where(ethnicities == 'group B', -3,
                np.where(ethnicities == 'group C', 0,
                    np.where(ethnicities == 'group D', 5, 8)))) +
        np.where(parent_edu == "some high school", -10,
            np.where(parent_edu == "high school", -5,
                np.where(parent_edu == "some college", 0,
                    np.where(parent_edu == "associate's degree", 3,
                        np.where(parent_edu == "bachelor's degree", 7, 12))))) +
        np.where(lunch == 'standard', 8, 0) +
        np.where(test_prep == 'completed', 10, 0)
    )

    base = 60
    math_scores    = np.clip(base + adjustment + np.random.normal(0, 13, n), 0, 100).astype(int)
    reading_scores = np.clip(base + adjustment + 3 + np.random.normal(0, 11, n), 0, 100).astype(int)
    writing_scores = np.clip(base + adjustment + 3 + np.random.normal(0, 11, n), 0, 100).astype(int)

    return pd.DataFrame({
        'gender':                      genders,
        'race_ethnicity':              ethnicities,
        'parental_level_of_education': parent_edu,
        'lunch':                       lunch,
        'test_preparation_course':     test_prep,
        'math_score':                  math_scores,
        'reading_score':               reading_scores,
        'writing_score':               writing_scores,
    })


if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    df = generate_student_data()
    df.to_csv('data/students.csv', index=False)
    print(f"Dataset saved: {len(df)} rows  →  data/students.csv")
    print(df.head())
    print(df.describe())
