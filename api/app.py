from pathlib import Path
import mlflow.sklearn, pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

modele = mlflow.sklearn.load_model(str(Path(__file__).parent / "model"))
app = FastAPI(title="Prédiction du retard de livraison")

class Livraison(BaseModel):
    distance_km: float = Field(gt=0, le=100)
    nb_articles: int = Field(ge=1, le=100)
    heure: int = Field(ge=0, le=23)
    pluie: int = Field(ge=0, le=1)
    livreurs_dispo: int = Field(ge=0, le=100)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(livraison: Livraison):
    X = pd.DataFrame([livraison.model_dump()])
    proba = float(modele.predict_proba(X)[0, 1])
    return {"retard": int(proba >= 0.5), "probabilite": round(proba, 3)}
