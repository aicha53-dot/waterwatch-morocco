
import asyncio
from pathlib import Path

import httpx
import pandas as pd
import pytest

from api.main import ROOT, app


class ASGIClient:
    def request(self, method, path, **kwargs):
        async def send():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                return await client.request(method, path, **kwargs)
        return asyncio.run(send())

    def get(self, path):
        return self.request("GET", path)

    def post(self, path, **kwargs):
        return self.request("POST", path, **kwargs)


client = ASGIClient()


@pytest.mark.integration
def test_health():
    """L'API doit repondre correctement."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.integration
def test_barrages():
    """L'API doit retourner les cinq barrages."""
    response = client.get("/barrages")

    assert response.status_code == 200

    data = response.json()

    assert data["nombre"] == 5
    assert len(data["barrages"]) == 5
    assert data["derniere_date_disponible"] == "2026-10-31"


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
def test_coherence_api_et_inference():
    """Comparer les cinq predictions API au script Python."""
    reference = pd.read_csv(
        ROOT / "reports/inference/predictions_j1.csv"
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


@pytest.fixture
def historique(monkeypatch):
    from api import main

    data = pd.DataFrame({
        "date": pd.date_range("2026-10-29", periods=3),
        "barrage": ["Test"] * 3,
        "reserve_mm3": [7.0, 8.0, 9.0],
        "capacite_mm3": [10.0] * 3,
    })
    monkeypatch.setattr(main, "charger_donnees", lambda: data)
    return data


@pytest.mark.parametrize("delta,status,valid", [(1, 200, True), (-9, 200, True), (2, 200, False), (float("nan"), 500, None)])
def test_bornes_prediction(historique, monkeypatch, delta, status, valid):
    from api import main

    class Modele:
        def predict(self, entree):
            assert entree.iloc[0].to_dict() == {"reserve_j0": 9.0, "variation_1j": 1.0}
            return [delta]

    monkeypatch.setattr(main, "charger_modele", lambda: (Modele(), {"features": ["reserve_j0", "variation_1j"], "model_name": "Test"}))
    response = client.post("/predict", json={"barrage": "Test"})
    assert response.status_code == status
    if status == 200:
        assert response.json()["prediction_valide"] is valid


@pytest.mark.parametrize("column,value", [
    ("date", pd.Timestamp("2026-11-01")),
    ("capacite_mm3", 0),
    ("reserve_mm3", float("inf")),
])
def test_historique_invalide(historique, column, value):
    historique.loc[2, column] = value
    assert client.post("/predict", json={"barrage": "Test"}).status_code == 422


def test_donnees_absentes(monkeypatch):
    from api import main

    monkeypatch.setattr(main, "DATA_PATH", Path("dataset-inexistant.csv"))
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json={"barrage": "Test"}).status_code == 503


def test_modele_absent(historique, monkeypatch):
    from api import main

    with monkeypatch.context() as patch:
        patch.setattr(main, "MODEL_PATH", Path("modele-inexistant.joblib"))
        main.charger_modele.cache_clear()
        assert client.post("/predict", json={"barrage": "Test"}).status_code == 503
