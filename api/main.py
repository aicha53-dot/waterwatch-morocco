
from functools import lru_cache
from pathlib import Path
import json
import math

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/barrages_tensift_2026.csv"
MODEL_PATH = ROOT / "models/ridge_delta_j1.joblib"
METADATA_PATH = ROOT / "models/metadata.json"

app = FastAPI(
    title="WaterWatch Morocco API",
    description="Surveillance et prediction experimentale J+1 "
                "des reserves des barrages du Tensift.",
    version="1.0.0"
)


class PredictionRequest(BaseModel):
    barrage: str = Field(
        min_length=1,
        description="Nom exact du barrage"
    )


@lru_cache(maxsize=1)
def charger_modele():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Modele ou metadonnees indisponibles"
        )

    modele = joblib.load(MODEL_PATH)

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    return modele, metadata


def charger_donnees():
    if not DATA_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Dataset prepare indisponible"
        )

    return pd.read_csv(DATA_PATH, parse_dates=["date"])


@app.get("/health")
def health():
    disponible = all(
        p.exists()
        for p in [DATA_PATH, MODEL_PATH, METADATA_PATH]
    )

    if not disponible:
        raise HTTPException(
            status_code=503,
            detail="Fichiers necessaires manquants"
        )

    return {
        "status": "ok",
        "service": "WaterWatch Morocco",
        "model": "Ridge J+1"
    }


@app.get("/barrages")
def get_barrages():
    df = charger_donnees()

    return {
        "nombre": int(df["barrage"].nunique()),
        "barrages": sorted(df["barrage"].unique().tolist()),
        "derniere_date_disponible": (
            df["date"].max().date().isoformat()
        )
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    df = charger_donnees()

    barrage = request.barrage.strip()
    if not barrage:
        raise HTTPException(status_code=422, detail="Nom de barrage vide")

    historique = (
        df[df["barrage"] == barrage]
        .sort_values("date")
        .tail(3)
    )

    if historique.empty:
        raise HTTPException(
            status_code=404,
            detail="Barrage inconnu. Consulter GET /barrages."
        )

    if len(historique) != 3:
        raise HTTPException(
            status_code=422,
            detail="Historique insuffisant pour la prediction"
        )

    dates = historique["date"].tolist()

    if (
        (dates[1] - dates[0]).days != 1
        or (dates[2] - dates[1]).days != 1
    ):
        raise HTTPException(
            status_code=422,
            detail="Les trois observations ne sont pas consecutives"
        )

    reserves = historique["reserve_mm3"].tolist()
    if not all(math.isfinite(reserve) for reserve in reserves):
        raise HTTPException(status_code=422, detail="Reserve observee invalide")

    reserve_j_m2 = float(reserves[0])
    reserve_j_m1 = float(reserves[1])
    reserve_j0 = float(reserves[2])

    capacite = float(
        historique["capacite_mm3"].iloc[-1]
    )

    if not math.isfinite(capacite) or capacite <= 0:
        raise HTTPException(
            status_code=422,
            detail="Capacite invalide"
        )

    entree = pd.DataFrame([{
        "barrage": barrage,
        "capacite_mm3": capacite,
        "reserve_j0": reserve_j0,
        "reserve_j_m1": reserve_j_m1,
        "reserve_j_m2": reserve_j_m2,
        "variation_1j": reserve_j0 - reserve_j_m1,
        "moyenne_3j": sum(reserves) / 3
    }])

    modele, metadata = charger_modele()
    variables = metadata["features"]

    delta = float(
        modele.predict(entree[variables])[0]
    )

    reserve_predite = reserve_j0 + delta

    taux_predit = reserve_predite / capacite * 100
    if not math.isfinite(reserve_predite) or not math.isfinite(taux_predit):
        raise HTTPException(
            status_code=500,
            detail="Prediction numerique invalide"
        )

    valide = 0 <= reserve_predite <= capacite

    date_observation = dates[-1]
    date_prediction = (
        date_observation + pd.Timedelta(days=1)
    )

    return {
        "barrage": barrage,
        "date_derniere_observation": (
            date_observation.date().isoformat()
        ),
        "date_prediction": (
            date_prediction.date().isoformat()
        ),
        "reserve_actuelle_mm3": round(reserve_j0, 3),
        "variation_predite_mm3": round(delta, 3),
        "reserve_predite_mm3": round(reserve_predite, 3),
        "taux_predit_pct": round(taux_predit, 3),
        "prediction_valide": bool(valide),
        "modele": metadata["model_name"],
        "nature": "prediction_experimentale",
        "avertissement": (
            "Prediction J+1 basee sur le dernier releve "
            "disponible, pas une mesure en temps reel."
        )
    }
