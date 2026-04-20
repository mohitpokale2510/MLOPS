import json
from pathlib import Path
from typing import Dict, Any

import joblib
import pandas as pd

from ml.convert_to_onnx import convert_model_to_onnx
from ml.dataset_loader import FEATURE_COLUMNS, TARGET_COLUMN, split_features_target
from ml.evaluate import evaluate_model
from ml.preprocess import build_pipeline, clean_data, make_train_test_split


BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"


def _load_old_score() -> float:
    if not METRICS_PATH.exists():
        return -1.0
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return float(metrics.get("roc_auc", -1.0))


def retrain_if_better(new_data_path: Path) -> Dict[str, Any]:
    if not new_data_path.exists():
        raise FileNotFoundError(f"Missing retraining dataset: {new_data_path}")

    df = pd.read_csv(new_data_path)
    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"New dataset is missing columns: {missing}")

    df = clean_data(df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy())
    x, y = split_features_target(df)
    x_train, x_test, y_train, y_test = make_train_test_split(x, y)

    candidate = build_pipeline()
    candidate.fit(x_train, y_train)
    pred = candidate.predict(x_test)
    proba = candidate.predict_proba(x_test)[:, 1]
    new_metrics = evaluate_model(y_test, pred, proba)
    old_score = _load_old_score()
    new_score = float(new_metrics["roc_auc"])

    if new_score > old_score:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(candidate, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(new_metrics, indent=2), encoding="utf-8")
        convert_model_to_onnx()
        return {
            "model_replaced": True,
            "old_roc_auc": old_score,
            "new_roc_auc": new_score,
            "metrics": new_metrics,
        }
    return {
        "model_replaced": False,
        "old_roc_auc": old_score,
        "new_roc_auc": new_score,
        "reason": "New model did not outperform existing model.",
    }
