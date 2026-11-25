from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from api.main import DATA_PATH
from dashboard.analytics import below_threshold, daily_fill_changes, latest_observations, load_observations, weighted_fill
from dashboard.api_client import PredictionError, fetch_prediction


def test_dernieres_observations_et_taux_pondere():
    data = pd.DataFrame({
        "barrage": ["A", "A", "B"],
        "date": pd.to_datetime(["2026-10-31", "2026-10-30", "2026-10-30"]),
        "reserve_mm3": [9, 1, 5],
        "capacite_mm3": [10, 10, 20],
        "taux_remplissage_pct": [90, 10, 25],
    })
    latest = latest_observations(data)
    assert weighted_fill(latest) == pytest.approx(100 * 14 / 30)
    assert below_threshold(latest, 25).empty
    assert below_threshold(latest, 0).empty
    assert below_threshold(latest, 100)["ecart_pts"].tolist() == [75, 10]
    with pytest.raises(ValueError):
        below_threshold(latest, 105)


@pytest.mark.integration
@pytest.mark.parametrize("seuil,nombre", [(60, 1), (70, 2), (80, 4)])
def test_seuils_releves_officiels(seuil, nombre):
    alerts = below_threshold(latest_observations(load_observations(DATA_PATH)), seuil)
    assert len(alerts) == nombre
    assert alerts.iloc[0]["barrage"] == "Lalla Takerkoust"
    assert alerts.iloc[0]["taux_remplissage_pct"] == pytest.approx(59.65, abs=0.01)
    if seuil == 70:
        assert alerts.iloc[1]["barrage"] == "Sd Mohamed Ben Slimane El Jazouli"
        assert alerts.iloc[1]["taux_remplissage_pct"] == pytest.approx(66.43, abs=0.01)


def test_variations_uniquement_entre_jours_consecutifs():
    series = pd.DataFrame({
        "date": pd.to_datetime(["2026-09-28", "2026-09-29", "2026-10-01"]),
        "taux_remplissage_pct": [60, 63, 55],
    })
    changes = daily_fill_changes(series)
    assert changes.isna().tolist() == [True, False, True]
    assert changes.iloc[1] == 3


@pytest.mark.parametrize("failure,message", [
    (requests.ConnectionError, "Impossible de joindre"),
    (requests.Timeout, "délai"),
])
def test_api_indisponible(monkeypatch, failure, message):
    monkeypatch.setenv("WATERWATCH_API_URL", "http://api:8000/")
    post = Mock(side_effect=failure)
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(PredictionError, match=message):
        fetch_prediction("Test")
    post.assert_called_once_with("http://api:8000/predict", json={"barrage": "Test"}, timeout=(3, 10))


@pytest.mark.parametrize("status,message", [(404, "inconnu"), (422, "relevés"), (503, "pas disponibles")])
def test_erreurs_http(monkeypatch, status, message):
    response = requests.Response()
    response.status_code = status
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    with pytest.raises(PredictionError, match=message):
        fetch_prediction("Test")


def test_reponse_malformee(monkeypatch):
    response = Mock()
    response.json.return_value = {"barrage": "Test"}
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    with pytest.raises(PredictionError, match="incomplète"):
        fetch_prediction("Test")
