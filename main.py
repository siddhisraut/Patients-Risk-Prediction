
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pickle
import numpy as np

# Initialize API
app = FastAPI(
    title="Semi-Supervised Learning API",
    description="Patient Risk Prediction using Self Training Classifier",
    version="1.0"
)

# Load Trained Model
with open("semi_supervised_model.pkl", "rb") as file:
    saved_data = pickle.load(file)

model = saved_data["model"]
scaler = saved_data["scaler"]


# Input Data
class PatientData(BaseModel):

    Age: float = Field(gt=0)
    BMI: float = Field(gt=0)
    Glucose: float = Field(gt=0)
    Blood_Pressure: float = Field(gt=0)
    Cholesterol: float = Field(gt=0)


# Home Route
@app.get("/")
def home():
    return {
        "message": "Semi-Supervised Learning API is Running"
    }


# Prediction Route
@app.post("/predict")
def predict(data: PatientData):

    input_data = np.array([[
        data.Age,
        data.BMI,
        data.Glucose,
        data.Blood_Pressure,
        data.Cholesterol
    ]])

    # Standardization
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    # Convert Prediction
    risk = "High" if int(prediction[0]) == 1 else "Low"

    return {
        "Age": data.Age,
        "BMI": data.BMI,
        "Glucose": data.Glucose,
        "Blood_Pressure": data.Blood_Pressure,
        "Cholesterol": data.Cholesterol,
        "Predicted Risk": risk
    }
