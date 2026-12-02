import json
import logging
import re

import pandas as pd
import pytest


@pytest.mark.parametrize("changes", [
    {"age": "45"},
    {"prime_mensuelle_eur": 0},
    {"anciennete_mois": 0},
    {"date_derniere_interaction": "2024-02-31"},
    {"churned": 1},
])
def test_valeurs_invalides(client, payload, changes):
    assert client.post("/predict", json={**payload, **changes}).status_code == 422


def test_champ_obligatoire(client, payload):
    payload.pop("age")
    assert client.post("/predict", json=payload).status_code == 422


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert re.fullmatch(r"[a-f0-9]{12}", response.json()["model_version"])


def test_prediction_et_journal(client, payload, caplog):
    with caplog.at_level(logging.INFO, logger="uvicorn.error.prediction"):
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    prediction = response.json()
    bundle = client.app.state.bundle
    frame = pd.DataFrame([payload], columns=bundle["features_brutes"])
    expected = bundle["pipeline"].predict_proba(frame)[0, 1]
    assert prediction["client_id"] == payload["client_id"]
    assert prediction["churn_probability"] == pytest.approx(expected)
    assert 0 <= expected <= 1
    assert prediction["prediction"] == int(expected >= bundle["threshold"])
    assert prediction["risk_level"] in {"faible", "modéré", "élevé"}

    record, = (r for r in caplog.records if r.name == "uvicorn.error.prediction")
    event = json.loads(record.getMessage())
    assert event["inputs"]["montant_sinistres_eur"] == payload["montant_sinistres_eur"]
    assert event["outputs"]["prediction"] == prediction["prediction"]
    assert "client_id" not in event["inputs"]
    assert "client_id" not in event["outputs"]
    assert event["model_version"] == client.get("/health").json()["model_version"]


def test_champs_imputables(client, payload):
    payload["score_satisfaction"] = None
    payload.pop("nb_appels_support_12m")
    assert client.post("/predict", json=payload).status_code == 200
