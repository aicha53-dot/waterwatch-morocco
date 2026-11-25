
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def test_health():
    """L'API doit repondre correctement."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_barrages():
    """L'API doit retourner les cinq barrages."""
    response = client.get("/barrages")

    assert response.status_code == 200

    data = response.json()

    assert data["nombre"] == 5
    assert len(data["barrages"]) == 5
    assert data["derniere_date_disponible"] == "2026-10-31"


def test_prediction_lalla_takerkoust():
    """Verifier la prediction de reference."""
    response = client.post(
        "/predict",
        json={"barrage": "Lalla Takerkoust"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["date_prediction"] == "2026-11-01"
    assert data["prediction_valide"] is True

    assert data["reserve_predite_mm3"] == pytest.approx(
        30.321, abs=0.001
    )

    assert data["nature"] == "prediction_experimentale"


def test_prediction_barrage_inconnu():
    """Un barrage inconnu doit retourner 404."""
    response = client.post(
        "/predict",
        json={"barrage": "Barrage Inexistant"}
    )

    assert response.status_code == 404


def test_prediction_nom_vide():
    """Un nom vide doit etre refuse par Pydantic."""
    response = client.post(
        "/predict",
        json={"barrage": ""}
    )

    assert response.status_code == 422


def test_coherence_api_et_inference():
    """Comparer les cinq predictions API au script Python."""
    reference = pd.read_csv(
        "reports/inference/predictions_j1.csv"
    )

    assert len(reference) == 5

    for _, ligne in reference.iterrows():
        response = client.post(
            "/predict",
            json={"barrage": ligne["barrage"]}
        )

        assert response.status_code == 200

        data = response.json()

        assert data["prediction_valide"] is True

        assert data["reserve_predite_mm3"] == pytest.approx(
            ligne["reserve_predite_mm3"],
            abs=0.001
        )
