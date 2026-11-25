import os
from datetime import date, timedelta
from math import isfinite

import requests


class PredictionError(Exception):
    pass


def fetch_prediction(barrage):
    api_url = os.getenv("WATERWATCH_API_URL", "http://127.0.0.1:8000").rstrip("/")
    try:
        response = requests.post(f"{api_url}/predict", json={"barrage": barrage}, timeout=(3, 10))
        response.raise_for_status()
    except requests.Timeout as exc:
        raise PredictionError("Le délai de réponse du service de prévision est dépassé.") from exc
    except requests.HTTPError as exc:
        messages = {
            404: "Ce barrage est inconnu du service de prévision.",
            422: "Les relevés disponibles ne permettent pas de calculer cette prévision.",
            503: "Les données ou le modèle ne sont pas disponibles côté API.",
        }
        raise PredictionError(messages.get(response.status_code, "Le service de prévision a rencontré une erreur.")) from exc
    except requests.RequestException as exc:
        raise PredictionError("Impossible de joindre l’API FastAPI. Vérifiez son démarrage et son adresse.") from exc

    try:
        result = response.json()
        observed = date.fromisoformat(result["date_derniere_observation"])
        predicted = date.fromisoformat(result["date_prediction"])
        values = [
            result["reserve_actuelle_mm3"], result["reserve_predite_mm3"],
            result["taux_predit_pct"], result["variation_predite_mm3"],
        ]
        if (
            result["barrage"] != barrage
            or predicted - observed != timedelta(days=1)
            or not all(type(value) in (int, float) and isfinite(value) for value in values)
            or not isinstance(result["prediction_valide"], bool)
            or not isinstance(result["modele"], str)
        ):
            raise ValueError("Réponse incohérente")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise PredictionError("Le service a renvoyé une prévision incomplète ou invalide.") from exc
    return result
