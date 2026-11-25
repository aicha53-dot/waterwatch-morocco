
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge


DATA = Path("data/features/forecast_j1.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
    "capacite_mm3",
    "reserve_j0",
    "reserve_j_m1",
    "reserve_j_m2",
    "variation_1j",
    "moyenne_3j",
]

FEATURES = NUMERIC_FEATURES + ["barrage"]

# Charger toutes les observations etiquetees
df = pd.read_csv(
    DATA,
    parse_dates=["date", "date_cible"]
)

df = df.sort_values(["date_cible", "barrage"])

assert len(df) == 445
assert df[FEATURES + ["reserve_j1"]].notna().all().all()

# Notre modele apprend la variation de reserve
df["delta_j1"] = df["reserve_j1"] - df["reserve_j0"]

preparation = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC_FEATURES),
    ("cat", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ), ["barrage"])
])

modele = Pipeline([
    ("preparation", preparation),
    ("modele", Ridge(alpha=1.0))
])

# Reentrainement sur tout l'historique disponible
modele.fit(
    df[FEATURES],
    df["delta_j1"]
)

# Enregistrer le pipeline complet
model_path = MODEL_DIR / "ridge_delta_j1.joblib"
joblib.dump(modele, model_path)

# Metadonnees de tracabilite
metadata = {
    "model_name": "WaterWatch_Ridge_J1",
    "version": "1.0",
    "horizon": "J+1",
    "target": "delta_j1",
    "alpha": 1.0,
    "features": FEATURES,
    "training_samples": len(df),
    "training_last_target_date": str(
        df["date_cible"].max().date()
    ),
    "unit": "Mm3",
    "prediction_rule": "reserve_j0 + predicted_delta",
    "note": (
        "Reentrainement sur toutes les donnees etiquetees "
        "apres evaluation finale. Les metriques du test "
        "correspondent au modele evalue avant reentrainement."
    )
}

metadata_path = MODEL_DIR / "metadata.json"

metadata_path.write_text(
    json.dumps(metadata, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("=== WATERWATCH - MODELE DE DEPLOIEMENT ===")
print(f"Observations utilisees : {len(df)}")
print(f"Barrages : {df['barrage'].nunique()}")
print(
    "Derniere date cible :",
    df["date_cible"].max().date()
)
print(f"Modele sauvegarde : {model_path}")
print(f"Metadonnees : {metadata_path}")
print("=== ENTRAINEMENT TERMINE ===")
