
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


DATA = Path("data/features/forecast_j1.csv")


# MLflow utilise SQLite pour stocker les experiences.
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("WaterWatch_Tensift_J1")


# 1. Charger les donnees
df = pd.read_csv(
    DATA,
    parse_dates=["date", "date_cible"]
)

df = df.sort_values(
    ["date_cible", "barrage"]
).copy()

# La cible des modeles est la variation J -> J+1
df["delta_j1"] = (
    df["reserve_j1"] - df["reserve_j0"]
)

# 2. Decoupage chronologique
train = df[
    df["date_cible"] <= "2026-09-30"
].copy()

val = df[
    (df["date_cible"] >= "2026-10-01") &
    (df["date_cible"] <= "2026-10-15")
].copy()

# Le test final n'est PAS utilise.
assert len(train) == 290
assert len(val) == 75

print("=== WATERWATCH : EXPERIMENTATIONS ML ===")
print(f"Train : {len(train)}")
print(f"Validation : {len(val)}")

# 3. Variables disponibles au jour J
numeriques = [
    "capacite_mm3",
    "reserve_j0",
    "reserve_j_m1",
    "reserve_j_m2",
    "variation_1j",
    "moyenne_3j",
]

categoriques = ["barrage"]

variables = numeriques + categoriques

X_train = train[variables]
X_val = val[variables]

y_train = train["delta_j1"]

# Reserves reelles J+1 : evaluation uniquement
reserve_reelle = val["reserve_j1"].to_numpy()

# 4. Pretraitement appris uniquement sur train
preparation = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeriques),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categoriques
        )
    ]
)

modeles = {
    "Ridge": Ridge(alpha=1.0),
    "RandomForest": RandomForestRegressor(
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
}


def evaluer(nom, predictions):
    mae = mean_absolute_error(
        reserve_reelle, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            reserve_reelle, predictions
        )
    )

    print(f"\n{nom}")
    print(f"MAE  : {mae:.4f} Mm3")
    print(f"RMSE : {rmse:.4f} Mm3")

    return mae, rmse


# 5. Baseline : demain = aujourd'hui
prediction_naive = val["reserve_j0"].to_numpy()

mae_base, rmse_base = evaluer(
    "Baseline_naive", prediction_naive
)

with mlflow.start_run(run_name="Baseline_naive"):
    mlflow.log_params({
        "strategie": "persistance",
        "horizon": "J+1",
        "train_samples": len(train),
        "validation_samples": len(val)
    })
    mlflow.log_metrics({
        "val_mae_mm3": mae_base,
        "val_rmse_mm3": rmse_base
    })


# 6. Entrainement et evaluation des modeles
resultats = [{
    "modele": "Baseline_naive",
    "MAE": mae_base,
    "RMSE": rmse_base
}]

# Conserver les predictions de validation par barrage
predictions_val = val[
    ["date_cible", "barrage", "reserve_j0", "reserve_j1"]
].copy()

predictions_val["Baseline_naive"] = prediction_naive

for nom, estimateur in modeles.items():

    pipeline = Pipeline([
        ("preparation", preparation),
        ("modele", estimateur)
    ])

    # Apprentissage uniquement sur train
    pipeline.fit(X_train, y_train)

    # Prediction de la variation
    delta_predit = pipeline.predict(X_val)

    # Reconstruction de la reserve J+1
    prediction = (
        val["reserve_j0"].to_numpy()
        + delta_predit
    )
    predictions_val[nom] = prediction
    mae, rmse = evaluer(nom, prediction)

    resultats.append({
        "modele": nom,
        "MAE": mae,
        "RMSE": rmse
    })

    with mlflow.start_run(run_name=nom):
        mlflow.log_params({
            "horizon": "J+1",
            "cible": "variation_reserve_mm3",
            "train_samples": len(train),
            "validation_samples": len(val),
            "random_state": 42
        })

        mlflow.log_metrics({
            "val_mae_mm3": mae,
            "val_rmse_mm3": rmse
        })


# Analyse des erreurs par barrage et par modele
lignes = []

for barrage, groupe in predictions_val.groupby("barrage"):
    for nom in ["Baseline_naive", "Ridge", "RandomForest"]:
        erreurs = (
            groupe["reserve_j1"].to_numpy()
            - groupe[nom].to_numpy()
        )

        lignes.append({
            "barrage": barrage,
            "modele": nom,
            "observations": len(groupe),
            "MAE_mm3": np.mean(np.abs(erreurs)),
            "RMSE_mm3": np.sqrt(np.mean(erreurs ** 2))
        })

comparaison_barrages = pd.DataFrame(lignes)

print("\n=== MAE PAR BARRAGE ET PAR MODELE ===")

tableau = comparaison_barrages.pivot(
    index="barrage",
    columns="modele",
    values="MAE_mm3"
)

print(tableau.round(4).to_string())

# Conserver les preuves de validation
rapport_dir = Path("reports/ml")
rapport_dir.mkdir(parents=True, exist_ok=True)

comparaison_barrages.to_csv(
    rapport_dir / "comparaison_par_barrage.csv",
    index=False,
    encoding="utf-8-sig"
)

predictions_val.to_csv(
    rapport_dir / "predictions_validation.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nRapports de validation generes.")

# 7. Tableau comparatif
comparaison = pd.DataFrame(resultats)
comparaison = comparaison.sort_values("MAE")

print("\n=== CLASSEMENT VALIDATION ===")
print(
    comparaison.round(4).to_string(index=False)
)

chemin = Path("reports/ml/comparaison_validation.csv")
chemin.parent.mkdir(parents=True, exist_ok=True)

comparaison.to_csv(
    chemin,
    index=False,
    encoding="utf-8-sig"
)

print(f"\nResultats sauvegardes : {chemin}")
print("Test final toujours reserve.")
print("=== FIN DES EXPERIMENTATIONS ===")
