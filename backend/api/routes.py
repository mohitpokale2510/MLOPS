import json
import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.core.database import save_prediction, upsert_model_metadata
from backend.schemas.prediction import PatientFeatures, PredictionResponse
from backend.services.model_service import get_metrics, get_model_info, get_prediction
from backend.services.training_service import handle_uploaded_data, train_model


router = APIRouter()
logger = logging.getLogger("smart_healthcare_api")


@router.post("/predict", response_model=PredictionResponse)
def predict(payload: PatientFeatures):
    try:
        result = get_prediction(payload.model_dump())
        save_prediction(
            prediction=result["prediction"],
            probability=result["probability"],
            risk_level=result["risk_level"],
            payload=json.dumps(payload.model_dump()),
        )
        return result
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/train")
def train():
    try:
        result = train_model()
        upsert_model_metadata(result.get("model_info", {}))
        return {"status": "ok", "message": "Training completed", "result": result}
    except Exception as exc:
        logger.exception("Training failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/upload-data")
async def upload_data(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    try:
        contents = await file.read()
        drift_result = handle_uploaded_data(contents)
        return {"status": "ok", "drift": drift_result}
    except Exception as exc:
        logger.exception("Upload/drift flow failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/metrics")
def metrics():
    try:
        return get_metrics()
    except Exception as exc:
        logger.exception("Could not load metrics")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/model-info")
def model_info():
    try:
        return get_model_info()
    except Exception as exc:
        logger.exception("Could not load model info")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
