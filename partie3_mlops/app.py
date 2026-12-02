"""API de scoring de résiliation à trois mois."""
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from hashlib import sha256
import json
import logging
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Request
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

MODEL_PATH = Path(__file__).resolve().parents[1] / "partie1_ml" / "model.joblib"
AUDIT = logging.getLogger("uvicorn.error.prediction")
HIGH_RISK_SCORE = 0.70
Count = Annotated[int, Field(ge=0)]
Amount = Annotated[float, Field(ge=0)]
Category = Annotated[str, Field(min_length=1, max_length=80)]


class PredictInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    client_id: Category
    age: Annotated[int, Field(gt=0)]
    situation_familiale: Category
    profession: Category
    region: Category
    anciennete_mois: Annotated[int, Field(gt=0)]
    produit_principal: Category
    niveau_couverture: Category
    canal_souscription: Category
    prime_mensuelle_eur: Annotated[float, Field(gt=0)]
    nb_sinistres_12m: Count
    montant_sinistres_eur: Amount
    nb_appels_support_12m: Amount | None = None
    nb_avenants_contrat: Count
    retard_paiement_nb: Count
    score_satisfaction: Annotated[float, Field(ge=1, le=5)] | None = None
    resiliation_anterieure: Annotated[int, Field(ge=0, le=1)]
    date_souscription: str
    date_derniere_interaction: str

    @field_validator("date_souscription", "date_derniere_interaction")
    @classmethod
    def validate_iso_date(cls, value: str) -> str:
        # Le format canonique évite les dates ambiguës dans pandas.
        parsed = date.fromisoformat(value)
        if parsed.isoformat() != value or not 1900 <= parsed.year <= 2100:
            raise ValueError("Date attendue au format AAAA-MM-JJ, entre 1900 et 2100.")
        return value


class PredictOutput(BaseModel):
    client_id: str
    churn_probability: float
    prediction: Literal[0, 1]
    risk_level: Literal["faible", "modéré", "élevé"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Le fichier versionné avec le code est l'unique artefact chargé.
    bundle = joblib.load(MODEL_PATH)
    if set(bundle["features_brutes"]) != set(PredictInput.model_fields):
        raise RuntimeError("Schéma d'entrée incompatible avec le modèle.")
    app.state.bundle = bundle
    app.state.model_version = sha256(MODEL_PATH.read_bytes()).hexdigest()[:12]
    yield


app = FastAPI(title="Scoring churn assurance", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": request.app.state.model_version}


@app.post("/predict", response_model=PredictOutput)
def predict(payload: PredictInput, request: Request):
    bundle = request.app.state.bundle
    raw = payload.model_dump()
    frame = pd.DataFrame([raw], columns=bundle["features_brutes"])
    # pandas représente les deux champs facultatifs sous forme numérique, y compris si null.
    nullable = ["score_satisfaction", "nb_appels_support_12m"]
    frame[nullable] = frame[nullable].astype("float64")
    probability = float(bundle["pipeline"].predict_proba(frame)[0, 1])
    threshold = bundle["threshold"]
    prediction = int(probability >= threshold)
    risk = "faible"
    if probability >= max(threshold, HIGH_RISK_SCORE):
        risk = "élevé"
    elif prediction:
        risk = "modéré"

    output = PredictOutput(
        client_id=payload.client_id,
        churn_probability=probability,
        prediction=prediction,
        risk_level=risk,
    )
    # Les montants bruts sont journalisés avant plafonnement pour suivre leurs extrêmes.
    inputs = payload.model_dump(exclude={"client_id", "date_souscription"})
    AUDIT.info(json.dumps({
        "event": "churn_prediction",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": request.app.state.model_version,
        "inputs": inputs,
        "outputs": output.model_dump(exclude={"client_id"}),
    }, ensure_ascii=False, allow_nan=False))
    return output
