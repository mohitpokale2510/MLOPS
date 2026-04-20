from pydantic import BaseModel, Field


class PatientFeatures(BaseModel):
    Pregnancies: float = Field(..., ge=0, le=20)
    Glucose: float = Field(..., ge=0, le=300)
    BloodPressure: float = Field(..., ge=0, le=200)
    SkinThickness: float = Field(..., ge=0, le=120)
    Insulin: float = Field(..., ge=0, le=1000)
    BMI: float = Field(..., ge=0, le=100)
    DiabetesPedigreeFunction: float = Field(..., ge=0, le=5)
    Age: float = Field(..., ge=0, le=120)


class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    risk_level: str
