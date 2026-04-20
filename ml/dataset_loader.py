from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DEFAULT_DATASET_PATH = DATA_DIR / "diabetes.csv"

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COLUMN = "Outcome"


def _create_synthetic_dataset(rows: int = 1000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    df = pd.DataFrame(
        {
            "Pregnancies": rng.integers(0, 12, size=rows),
            "Glucose": rng.normal(125, 30, size=rows).clip(60, 220),
            "BloodPressure": rng.normal(72, 12, size=rows).clip(40, 130),
            "SkinThickness": rng.normal(23, 10, size=rows).clip(5, 70),
            "Insulin": rng.normal(100, 80, size=rows).clip(10, 500),
            "BMI": rng.normal(32, 7, size=rows).clip(16, 55),
            "DiabetesPedigreeFunction": rng.normal(0.6, 0.35, size=rows).clip(0.05, 2.5),
            "Age": rng.integers(21, 81, size=rows),
        }
    )

    risk_score = (
        0.02 * df["Glucose"]
        + 0.015 * df["BMI"]
        + 0.01 * df["Age"]
        + 0.007 * df["BloodPressure"]
        + 0.003 * df["Insulin"]
        + 0.25 * df["DiabetesPedigreeFunction"]
        + 0.02 * df["Pregnancies"]
        - 4.5
    )
    probability = 1 / (1 + np.exp(-risk_score))
    df[TARGET_COLUMN] = rng.binomial(1, probability)
    return df


def ensure_dataset(path: Path = DEFAULT_DATASET_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        synthetic = _create_synthetic_dataset()
        synthetic.to_csv(path, index=False)
    return path


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    dataset_path = ensure_dataset(path)
    df = pd.read_csv(dataset_path)
    required_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df[required_cols].copy()


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    x = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return x, y
