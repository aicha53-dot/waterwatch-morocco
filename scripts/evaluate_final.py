
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


DATA = Path("data/features/forecast_j1.csv")
REPORT_DIR = Path("reports/ml/final")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Charger les observations
df = pd.read_csv(
    DATA,
    parse_dates=["date", "date_cible"]
)

df = df.sort_values(["date_cible", "barrage"])

# La cible du modele est la variation de reserve
df["delta_j1"] = df["reserve_j1"] - df["reserve_j0"]

numeriques = [
    "capacite_mm3",
    "reserve_j0",
    "reserve_j_m1",
    "reserve_j_m2",
    "variation_1j",
    "moyenne_3j"
]

variables = numeriques + ["barrage"]

# 2. Reentrainer sur train + validation
train_val = df[
    df["date_cible"] <= "2026-10-15"
].copy()

# 3. Test final : periode jamais utilisee
test = df[
    (df["date_cible"] >= "2026-10-16") &
    (df["date_cible"] <= "2026-10-31")
].copy()

assert len(train_val) == 365
assert len(test) == 80
assert train_val["date_cible"].max() < test["date_cible"].min()

print("=== WATERWATCH : EVALUATION FINALE ===")
print(f"Train + validation : {len(train_val)}")
print(f"Test final : {len(test)}")

# 4. Reproduire exactement le modele Ridge selectionne
preparation = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeriques),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), ["barrage"])
    ]
)

modele = Pipeline([
    ("preparation", preparation),
    ("modele", Ridge(alpha=1.0))
])

modele.fit(
    train_val[variables],
    train_val["delta_j1"]
)

# 5. Predire la variation puis reconstruire la reserve
delta_predit = modele.predict(test[variables])

pred_ridge = test["reserve_j0"].to_numpy() + delta_predit
pred_baseline = test["reserve_j0"].to_numpy()

reel = test["reserve_j1"].to_numpy()


def metriques(y_true, y_pred):
    return {
        "MAE_mm3": mean_absolute_error(y_true, y_pred),
        "RMSE_mm3": np.sqrt(
            mean_squared_error(y_true, y_pred)
        )
    }


# 6. Evaluation globale sur le test
resultats = []

for nom, predictions in [
    ("Baseline_naive", pred_baseline),
    ("Ridge", pred_ridge)
]:
    scores = metriques(reel, predictions)
    resultats.append({"modele": nom, **scores})

comparaison = pd.DataFrame(resultats)

print("\n=== RESULTATS DU TEST FINAL ===")
print(comparaison.round(4).to_string(index=False))

# 7. Detail par barrage
detail = test[
    ["date_cible", "barrage", "reserve_j0", "reserve_j1"]
].copy()

detail["Baseline_naive"] = pred_baseline
detail["Ridge"] = pred_ridge

par_barrage = []

for barrage, groupe in detail.groupby("barrage"):
    for nom in ["Baseline_naive", "Ridge"]:
        scores = metriques(
            groupe["reserve_j1"],
            groupe[nom]
        )
        par_barrage.append({
            "barrage": barrage,
            "modele": nom,
            **scores
        })

detail_scores = pd.DataFrame(par_barrage)

print("\n=== MAE FINALE PAR BARRAGE ===")
print(
    detail_scores.pivot(
        index="barrage",
        columns="modele",
        values="MAE_mm3"
    ).round(4).to_string()
)

# 8. Sauvegarder les preuves d'evaluation
comparaison.to_csv(
    REPORT_DIR / "metriques_test.csv",
    index=False
)

detail_scores.to_csv(
    REPORT_DIR / "metriques_par_barrage.csv",
    index=False
)

detail.to_csv(
    REPORT_DIR / "predictions_test.csv",
    index=False
)

# 9. Enregistrer le modele final dans MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("WaterWatch_Tensift_J1")

ridge_scores = metriques(reel, pred_ridge)
baseline_scores = metriques(reel, pred_baseline)

with mlflow.start_run(run_name="Ridge_Final_Test"):
    mlflow.log_params({
        "modele": "Ridge",
        "alpha": 1.0,
        "horizon": "J+1",
        "cible": "delta_j1",
        "train_validation_samples": len(train_val),
        "test_samples": len(test),
        "test_start": "2026-10-16",
        "test_end": "2026-10-31"
    })

    mlflow.log_metrics({
        "test_mae_mm3": ridge_scores["MAE_mm3"],
        "test_rmse_mm3": ridge_scores["RMSE_mm3"],
        "baseline_test_mae_mm3": baseline_scores["MAE_mm3"],
        "baseline_test_rmse_mm3": baseline_scores["RMSE_mm3"]
    })

    # Le pipeline predit un DELTA de reserve.
    # La reserve J+1 = reserve_j0 + delta predit.
    mlflow.sklearn.log_model(
        sk_model=modele,
        name="ridge_delta_j1",
        input_example=train_val[variables].head(3)
    )

    mlflow.log_artifact(
        str(REPORT_DIR / "metriques_test.csv")
    )

    mlflow.log_artifact(
        str(REPORT_DIR / "metriques_par_barrage.csv")
    )

print("\nModele et metriques enregistres dans MLflow.")
print("Ne pas ajuster les hyperparametres sur le test.")
print("=== EVALUATION FINALE TERMINEE ===")
