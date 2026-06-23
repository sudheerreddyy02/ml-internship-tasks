"""
Task 3 — Model Deployment: FastAPI + Docker
Titanic Survival Prediction API
"""
from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
import uvicorn

app = FastAPI(
    title="Titanic Survival Predictor API",
    description="Task 3 — ML Model Deployment with FastAPI",
    version="1.0.0"
)

# Load model
with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)

class PassengerInput(BaseModel):
    pclass: int       # 1, 2, or 3
    sex: int          # 0=female, 1=male
    age: float        # age in years
    sibsp: int        # number of siblings/spouses aboard
    parch: int        # number of parents/children aboard
    fare: float       # ticket fare
    embarked: int     # 0=Cherbourg, 1=Queenstown, 2=Southampton

    class Config:
        json_schema_extra = {
            "example": {
                "pclass": 1,
                "sex": 0,
                "age": 29.0,
                "sibsp": 0,
                "parch": 0,
                "fare": 84.0,
                "embarked": 0
            }
        }

@app.get("/")
def root():
    return {"message": "Titanic Survival Predictor API", "status": "running"}

@app.get("/health")
def health():
    return {"status": "healthy", "model": "RandomForestClassifier"}

@app.post("/predict")
def predict(passenger: PassengerInput):
    features = np.array([[
        passenger.pclass,
        passenger.sex,
        passenger.age,
        passenger.sibsp,
        passenger.parch,
        passenger.fare,
        passenger.embarked
    ]])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]

    return {
        "survived": int(prediction),
        "survival_label": "Survived" if prediction == 1 else "Not Survived",
        "survival_probability": round(float(probability[1]), 4),
        "death_probability": round(float(probability[0]), 4),
        "input": passenger.dict()
    }

@app.post("/predict_batch")
def predict_batch(passengers: list[PassengerInput]):
    results = []
    for p in passengers:
        features = np.array([[p.pclass, p.sex, p.age, p.sibsp, p.parch, p.fare, p.embarked]])
        pred = model.predict(features)[0]
        prob = model.predict_proba(features)[0]
        results.append({
            "survived": int(pred),
            "survival_probability": round(float(prob[1]), 4)
        })
    return {"predictions": results, "count": len(results)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
