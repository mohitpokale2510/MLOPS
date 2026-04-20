import json
import math
from pathlib import Path
from typing import Dict, Any

from ml.predict import predict_risk
from ml.train import run_training


BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"


def ensure_model_ready() -> None:
    if not (MODELS_DIR / "model.pkl").exists() or not (MODELS_DIR / "model.onnx").exists():
        run_training()


def _sanitize_for_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        return [_sanitize_for_json(v) for v in value]
    if isinstance(value, dict):
        return {k: _sanitize_for_json(v) for k, v in value.items()}
    return value


def get_prediction(features: Dict[str, float]) -> Dict[str, Any]:
    ensure_model_ready()
    return predict_risk(features)


def get_metrics() -> Dict[str, Any]:
    ensure_model_ready()
    raw = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return _sanitize_for_json(raw)


def get_model_info() -> Dict[str, Any]:
    ensure_model_ready()
    return json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
