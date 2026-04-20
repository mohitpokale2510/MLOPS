import json
from pathlib import Path
from typing import Dict, Any

import pandas as pd

from ml.dataset_loader import FEATURE_COLUMNS, TARGET_COLUMN
from ml.retrain import retrain_if_better


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DRIFT_REPORT_PATH = BASE_DIR / "models" / "drift_report.json"
REFERENCE_DATA_PATH = DATA_DIR / "train_reference.csv"


def run_drift_detection(
    current_data_path: Path, reference_data_path: Path = REFERENCE_DATA_PATH
) -> Dict[str, Any]:
    if not reference_data_path.exists():
        raise FileNotFoundError("Reference dataset not found. Train a model first.")
    if not current_data_path.exists():
        raise FileNotFoundError("Current dataset not found.")

    reference_df = pd.read_csv(reference_data_path)[FEATURE_COLUMNS + [TARGET_COLUMN]]
    current_df = pd.read_csv(current_data_path)[FEATURE_COLUMNS + [TARGET_COLUMN]]

    try:
        # Lazy import prevents backend startup failure when Evidently is unavailable
        # or incompatible with the running Python version.
        from evidently import Report
        from evidently.metric_preset import DataDriftPreset
    except Exception as exc:
        fallback = {
            "drift_detected": False,
            "report_path": None,
            "drift_check_skipped": True,
            "reason": f"Evidently unavailable: {exc}",
        }
        DRIFT_REPORT_PATH.write_text(json.dumps(fallback, indent=2), encoding="utf-8")
        return fallback

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_df, current_data=current_df)
    result = report.as_dict()
    DRIFT_REPORT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    drift_detected = bool(
        result.get("metrics", [{}])[0].get("result", {}).get("dataset_drift", False)
    )
    response: Dict[str, Any] = {
        "drift_detected": drift_detected,
        "report_path": str(DRIFT_REPORT_PATH),
    }
    if drift_detected:
        response["retraining"] = retrain_if_better(current_data_path)
    return response
