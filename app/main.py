from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np

model = joblib.load("saved_model/fraud_model.pkl")
scaler = joblib.load("saved_model/scaler.pkl")
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="ML API for detecting fradulent transactions"
)

class Transaction(BaseModel):
    features: List[float]
@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}

@app.post("/predict")
def predict(data: Transaction):
    features = np.array(data.features).reshape(1,-1)
    scaled_features = scaler.transform(features)
    prediction = model.predict(scaled_features)[0]
    probability = model.predict_proba(scaled_features)[0][1]
    return {
        "fraud_probability":int(prediction),
        "fraud_probability":float(probability)
    }