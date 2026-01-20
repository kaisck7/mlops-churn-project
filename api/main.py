from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import mlflow
import mlflow.sklearn

# --------------------------
# Initialisation FastAPI
# --------------------------
app = FastAPI(title="Churn Prediction API")

# --------------------------
# Définition du schéma d'entrée
# --------------------------
class CustomerData(BaseModel):
    gender: int
    SeniorCitizen: int
    Partner: int
    Dependents: int
    tenure: float
    PhoneService: int
    MultipleLines: int
    InternetService: int
    OnlineSecurity: int
    OnlineBackup: int
    DeviceProtection: int
    TechSupport: int
    StreamingTV: int
    StreamingMovies: int
    Contract: int
    PaperlessBilling: int
    PaymentMethod: int
    MonthlyCharges: float
    TotalCharges: float

# --------------------------
# Charger le modèle MLflow depuis le run
# --------------------------
run_id = "89cc0e4913694b1b9d0d5d0b136de45f"  # ton run exact
artifact_name = "churn_model"
model_uri = f"runs:/{run_id}/{artifact_name}"

try:
    model = mlflow.sklearn.load_model(model_uri)
except Exception as e:
    print(f"Erreur lors du chargement du modèle : {e}")
    model = None

# --------------------------
# Endpoint de test
# --------------------------
@app.get("/")
def read_root():
    return {"message": "Churn Prediction API is running!"}

# --------------------------
# Endpoint de prédiction
# --------------------------
@app.post("/predict")
def predict_churn(data: CustomerData):
    if model is None:
        return {"error": "Le modèle n'est pas chargé. Vérifie MLflow."}

    input_df = pd.DataFrame([data.dict()])
    prediction = model.predict(input_df)
    proba = model.predict_proba(input_df)[:, 1]

    return {
        "prediction": int(prediction[0]),
        "probability": float(proba[0])
    }