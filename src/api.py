from fastapi import FastAPI
import joblib
import os

# THIS is the key — Uvicorn looks for this variable
app = FastAPI(title="Online Retail Capstone API")

# Model path relative to project root
model_path = "data/processed/monthly_sales_model.pkl"

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model not found at {model_path}. Run src/model.py first.")

# Load trained model
model = joblib.load(model_path)

@app.get("/predict")
def predict(month: int):
    pred = model.predict([[month]])
    return {"month": month, "predicted_sales": float(pred[0])}

@app.get("/logfile")
def logfile():
    return {"message": "Logging endpoint placeholder"}