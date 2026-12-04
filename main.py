
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ml_model = {}


# Load ML model and threshold when application starts
@asynccontextmanager
async def lifespan(app: FastAPI):

    ml_model["model"] = joblib.load("credit_risk_model.pkl")
    ml_model["threshold"] = joblib.load("best_threshold.pkl")

    print("Credit Risk ML Model Loaded Successfully!")
    print("Threshold Loaded Successfully!")

    yield

    ml_model.clear()
    print("Application Shutdown!")


app = FastAPI(
    title="Credit Risk Prediction API",
    description="Machine Learning based Credit Risk Prediction System",
    version="1.0.0",
    lifespan=lifespan
)


# CORS Configuration (use your frontend origin in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Input validation using Pydantic
class LoanApplication(BaseModel):

    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int


# Health Check Endpoint
@app.get("/health")
def health_check():

    if "model" not in ml_model or "threshold" not in ml_model:
        raise HTTPException(
            status_code=503,
            detail="ML Model or Threshold is not loaded"
        )

    return {
        "status": "healthy",
        "api": "running",
        "model_loaded": True,
        "threshold_loaded": True
    }


# Credit Risk Prediction Endpoint
@app.post("/predict")
def predict(data: LoanApplication):

    if "model" not in ml_model or "threshold" not in ml_model:
        raise HTTPException(
            status_code=503,
            detail="ML Model is unavailable"
        )

    input_df = pd.DataFrame([data.model_dump()])

    probability = ml_model["model"].predict_proba(input_df)[:, 1][0]

    prediction = int(probability >= ml_model["threshold"])

    return {
        "default_probability": float(probability),
        "default_prediction": prediction,
        "threshold": float(ml_model["threshold"]),
        "Result": "High Risk" if prediction == 1 else "Low Risk"
    }


# Serve frontend
app.mount(
    "/",
    StaticFiles(directory="static", html=True),
    name="static"
)
