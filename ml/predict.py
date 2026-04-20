from pathlib import Path
from typing import Dict, Any

import numpy as np

from ml.convert_to_onnx import predict_with_onnx
from ml.dataset_loader import FEATURE_COLUMNS


BASE_DIR = Path(__file__).resolve().parents[1]
ONNX_PATH = BASE_DIR / "models" / "model.onnx"


def calculate_risk_level(probability: float) -> str:
    if probability < 0.35:
        return "Low"
    if probability < 0.7:
        return "Medium"
    return "High"


def predict_risk(features: Dict[str, float]) -> Dict[str, Any]:
    vector = np.array([[features[c] for c in FEATURE_COLUMNS]], dtype=np.float32)
    labels, probabilities = predict_with_onnx(vector, ONNX_PATH)
    prediction = int(labels[0])
    probability = float(probabilities[0])
    return {
        "prediction": prediction,
        "probability": probability,
        "risk_level": calculate_risk_level(probability),
    }
