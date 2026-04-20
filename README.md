# Smart Healthcare Disease Risk Prediction System

Production-ready Python application for end-to-end disease risk prediction with:

- ML training pipeline
- ONNX conversion and inference
- FastAPI backend APIs
- Streamlit frontend dashboard
- Data drift detection (Evidently)
- Automatic conditional retraining
- Dockerized local deployment

## Project Structure

```text
smart-healthcare-app/
  ml/
    dataset_loader.py
    preprocess.py
    train.py
    evaluate.py
    predict.py
    convert_to_onnx.py
    drift_detection.py
    retrain.py
  backend/
    main.py
    api/
    services/
    schemas/
    core/
  frontend/
    app.py
  data/
  models/
  docker-compose.yml
  requirements.txt
  README.md
```

## Tech Stack

- Python 3.11
- scikit-learn, pandas, numpy
- ONNX + onnxruntime + skl2onnx
- FastAPI + Pydantic
- Streamlit + Plotly
- Evidently AI
- SHAP
- SQLite
- Docker + Docker Compose

## Local Setup (Without Docker)

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train model and generate artifacts:

```bash
python -m ml.train
```

4. Start backend:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

5. Start frontend in another terminal:

```bash
streamlit run frontend/app.py
```

6. Open:
- Backend docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- Frontend: [http://localhost:8501](http://localhost:8501)

## Docker Setup

From `smart-healthcare-app` directory:

```bash
docker compose up --build
```

Services:
- Backend: [http://localhost:8000](http://localhost:8000)
- Frontend: [http://localhost:8501](http://localhost:8501)

## API Endpoints

### `POST /predict`
Input JSON:

```json
{
  "Pregnancies": 2,
  "Glucose": 130,
  "BloodPressure": 75,
  "SkinThickness": 20,
  "Insulin": 90,
  "BMI": 31.5,
  "DiabetesPedigreeFunction": 0.55,
  "Age": 45
}
```

Output:

```json
{
  "prediction": 1,
  "probability": 0.73,
  "risk_level": "High"
}
```

### `POST /train`
Manually retrains model using baseline dataset.

### `POST /upload-data`
Upload a CSV containing:
- `Pregnancies`
- `Glucose`
- `BloodPressure`
- `SkinThickness`
- `Insulin`
- `BMI`
- `DiabetesPedigreeFunction`
- `Age`
- `Outcome`

Runs drift detection against training reference data.
If drift is detected, triggers conditional retraining.

### `GET /metrics`
Returns model performance metrics (`accuracy`, `f1_score`, `roc_auc`, `roc_curve`).

### `GET /model-info`
Returns model metadata and artifact locations.

## ML Pipeline Workflow

1. Load dataset (`ml.dataset_loader`)
2. Clean and preprocess (`ml.preprocess`)
3. Train classifier (`ml.train`)
4. Evaluate model (`ml.evaluate`)
5. Save `models/model.pkl`
6. Convert to ONNX (`ml.convert_to_onnx`) and save `models/model.onnx`
7. Save metrics/model metadata and SHAP feature importance
8. Serve predictions using ONNX inference

## Data Drift + Retraining

- Drift detection implemented in `ml.drift_detection` using Evidently `DataDriftPreset`.
- Retraining logic in `ml.retrain`:
  - Trains candidate model on uploaded data
  - Evaluates ROC-AUC
  - Replaces current model only if `new_roc_auc > old_roc_auc`

## Explainability

- SHAP values are computed after training.
- Mean absolute SHAP importance is saved to `models/feature_importance.json`.
- Streamlit displays feature importance chart in the Explainability section.

## Artifacts Generated

- `models/model.pkl`
- `models/model.onnx`
- `models/metrics.json`
- `models/model_info.json`
- `models/feature_importance.json`
- `models/drift_report.json` (after upload/drift run)
- `data/train_reference.csv`
- `data/app.db` (SQLite)
