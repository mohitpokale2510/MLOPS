from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from ml.dataset_loader import FEATURE_COLUMNS


BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
PKL_PATH = MODELS_DIR / "model.pkl"
ONNX_PATH = MODELS_DIR / "model.onnx"


def convert_model_to_onnx(pkl_path: Path = PKL_PATH, onnx_path: Path = ONNX_PATH) -> Path:
    model = joblib.load(pkl_path)
    initial_types = [("float_input", FloatTensorType([None, len(FEATURE_COLUMNS)]))]
    options = {id(model): {"zipmap": False}}
    onnx_model = convert_sklearn(
        model, initial_types=initial_types, target_opset=15, options=options
    )
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())
    return onnx_path


def predict_with_onnx(features: np.ndarray, onnx_path: Path = ONNX_PATH):
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: features.astype(np.float32)})
    labels = np.asarray(outputs[0])
    probabilities = outputs[1]

    if isinstance(probabilities, list) and probabilities and isinstance(probabilities[0], dict):
        positive_class_proba = np.array(
            [float(p.get(1, p.get("1", 0.0))) for p in probabilities], dtype=float
        )
    else:
        proba_array = np.asarray(probabilities)
        if proba_array.ndim == 2 and proba_array.shape[1] >= 2:
            positive_class_proba = proba_array[:, 1].astype(float)
        else:
            positive_class_proba = proba_array.reshape(-1).astype(float)

    return labels.astype(int), positive_class_proba
