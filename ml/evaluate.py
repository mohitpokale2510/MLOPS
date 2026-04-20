from typing import Dict, Any

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve


def evaluate_model(y_true, y_pred, y_proba) -> Dict[str, Any]:
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "roc_curve": {
            "fpr": [float(v) for v in fpr],
            "tpr": [float(v) for v in tpr],
            "thresholds": [float(v) for v in thresholds],
        },
    }
