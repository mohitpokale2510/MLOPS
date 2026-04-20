from pathlib import Path
from typing import Dict, Any

from ml.drift_detection import run_drift_detection
from ml.retrain import retrain_if_better
from ml.train import run_training


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
UPLOAD_PATH = DATA_DIR / "uploaded_data.csv"


def train_model() -> Dict[str, Any]:
    return run_training()


def handle_uploaded_data(file_bytes: bytes) -> Dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_PATH.write_bytes(file_bytes)
    return run_drift_detection(UPLOAD_PATH)


def retrain_model(uploaded_data_path: Path) -> Dict[str, Any]:
    return retrain_if_better(uploaded_data_path)
