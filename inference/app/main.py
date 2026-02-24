import os
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI
from schemas import Passenger

app = FastAPI()

MODEL_NAME = os.environ.get("MODEL_NAME", "titanic_model")

# Load once at startup
model = mlflow.pyfunc.load_model(
    f"models:/{MODEL_NAME}/Production"
)

@app.get("/")
def healthcheck():
    return {"status": "ok"}

@app.post("/predict")
def predict(passenger: Passenger):
    df = pd.DataFrame([passenger.dict()])

    prediction = model.predict(df)

    return {
        "prediction": int(prediction[0])
    }
