import numpy as np
import pandas as pd
import pytest


def test_imputation_plafonnement_et_features(client, payload):
    pipeline = client.app.state.bundle["pipeline"]
    builder = pipeline.named_steps["features"]
    payload.update(
        score_satisfaction=np.nan,
        nb_appels_support_12m=np.nan,
        nb_sinistres_12m=0,
        montant_sinistres_eur=builder.cap_montant_ + 1_000,
    )
    frame = pd.DataFrame([payload])
    prepared = builder.transform(frame).iloc[0]

    assert prepared["score_satisfaction"] == pytest.approx(builder.median_satisfaction_)
    assert prepared["nb_appels_support_12m"] == pytest.approx(builder.median_appels_)
    assert prepared["satisfaction_manquante"] == prepared["appels_manquants"] == 1
    assert prepared["montant_sinistres_eur"] == pytest.approx(builder.cap_montant_)
    assert prepared["nb_sinistres_12m"] == 1
    assert prepared["ratio_sinistres_anciennete"] == pytest.approx(12 / payload["anciennete_mois"])
    assert "client_id" not in prepared.index
    assert np.isfinite(pipeline.named_steps["prep"].transform(builder.transform(frame))).all()
