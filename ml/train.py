import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np
import shap

from ml.convert_to_onnx import convert_model_to_onnx
from ml.dataset_loader import FEATURE_COLUMNS, load_dataset, split_features_target
from ml.evaluate import evaluate_model
from ml.preprocess import build_pipeline, clean_data, make_train_test_split


BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

MODEL_PATH = MODELS_DIR / "model.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importance.json"
TRAIN_REFERENCE_PATH = DATA_DIR / "train_reference.csv"


def _save_json(path: Path, content: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")


def _save_shap_artifacts(model_pipeline, x_train) -> None:
    estimator = model_pipeline.named_steps["classifier"]
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(x_train)
    if isinstance(shap_values, list):
        values = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
    else:
        values = np.asarray(shap_values)

    # Normalize SHAP output shape across SHAP versions/models:
    # - (n_samples, n_features)
    # - (n_samples, n_features, n_classes)
    # - (n_classes, n_samples, n_features)
    if values.ndim == 3:
        if values.shape[1] == len(FEATURE_COLUMNS):
            values = values[:, :, 1] if values.shape[2] > 1 else values[:, :, 0]
        elif values.shape[2] == len(FEATURE_COLUMNS):
            values = values[1] if values.shape[0] > 1 else values[0]
    elif values.ndim != 2:
        raise ValueError(f"Unexpected SHAP values shape: {values.shape}")

    mean_abs = np.abs(values).mean(axis=0)
    feature_importance = {
        feature: float(score) for feature, score in zip(FEATURE_COLUMNS, mean_abs)
    }
    _save_json(FEATURE_IMPORTANCE_PATH, feature_importance)


def run_training() -> Dict[str, Any]:
    df = clean_data(load_dataset())
    x, y = split_features_target(df)
    x_train, x_test, y_train, y_test = make_train_test_split(x, y)

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    y_proba = pipeline.predict_proba(x_test)[:, 1]
    metrics = evaluate_model(y_test, y_pred, y_proba)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    convert_model_to_onnx()
    x_train.assign(Outcome=y_train.values).to_csv(TRAIN_REFERENCE_PATH, index=False)
    _save_shap_artifacts(pipeline, x_train)

    model_info = {
        "model_name": "DiabetesRiskRandomForestPipeline",
        "framework": "scikit-learn",
        "features": FEATURE_COLUMNS,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(MODEL_PATH),
        "onnx_path": str(MODELS_DIR / "model.onnx"),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
    }
    _save_json(METRICS_PATH, metrics)
    _save_json(MODEL_INFO_PATH, model_info)
    return {"metrics": metrics, "model_info": model_info}


if __name__ == "__main__":
    result = run_training()
    print(json.dumps(result, indent=2))
