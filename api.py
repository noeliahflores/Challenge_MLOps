
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/best_model.pkl")

app = FastAPI(
    title="Bank Marketing Prediction API",
    description="API para predecir si un cliente contratará un depósito bancario.",
    version="1.0.0",
)

model = joblib.load(MODEL_PATH)


class BankClient(BaseModel):
    age: int = Field(..., example=35)
    job: str = Field(..., example="technician")
    marital: str = Field(..., example="married")
    education: str = Field(..., example="university.degree")
    default: str = Field(..., example="no")
    housing: str = Field(..., example="yes")
    loan: str = Field(..., example="no")
    contact: str = Field(..., example="cellular")
    month: str = Field(..., example="may")
    day_of_week: str = Field(..., example="mon")
    campaign: int = Field(..., example=2)
    pdays: int = Field(..., example=999)
    previous: int = Field(..., example=0)
    poutcome: str = Field(..., example="nonexistent")
    emp_var_rate: float = Field(..., alias="emp.var.rate", example=1.1)
    cons_price_idx: float = Field(..., alias="cons.price.idx", example=93.994)
    cons_conf_idx: float = Field(..., alias="cons.conf.idx", example=-36.4)
    euribor3m: float = Field(..., example=4.857)
    nr_employed: float = Field(..., alias="nr.employed", example=5191.0)

    class Config:
        populate_by_name = True


@app.get("/")
def home():
    return {"message": "API de predicción Bank Marketing activa"}


@app.post("/predict")
def predict(client: BankClient):
    data = client.model_dump(by_alias=True)
    input_df = pd.DataFrame([data])

    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0, 1])

    return {
        "prediction": prediction,
        "prediction_label": "yes" if prediction == 1 else "no",
        "probability_yes": probability,
    }
