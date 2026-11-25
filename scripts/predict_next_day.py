
from pathlib import Path
import json

import joblib
import pandas as pd


DATA = Path("data/processed/barrages_tensift_2026.csv")
MODEL = Path("models/ridge_delta_j1.joblib")
METADATA = Path("models/metadata.json")
OUTPUT = Path("reports/inference/predictions_j1.csv")


def main():
    # 1. Charger le modele et les metadonnees
    modele = joblib.load(MODEL)

    metadata = json.loads(
        METADATA.read_text(encoding="utf-8")
    )

    features_attendues = metadata["features"]

    # 2. Charger les donnees officielles preparees
    df = pd.read_csv(DATA, parse_dates=["date"])

    df = df.sort_values(
        ["barrage", "date"]
    ).copy()

    assert not df.duplicated(
        ["barrage", "date"]
    ).any(), "Dates dupliquees"

    # 3. Recuperer les 3 derniers jours par barrage
    lignes = []

    for barrage, groupe in df.groupby("barrage"):
        historique = groupe.tail(3).copy()

        if len(historique) != 3:
            raise ValueError(
                f"Historique insuffisant : {barrage}"
            )

        historique = historique.sort_values("date")

        dates = historique["date"].tolist()

        # Il faut exactement 3 jours consecutifs
        if (
            (dates[1] - dates[0]).days != 1
            or (dates[2] - dates[1]).days != 1
        ):
            raise ValueError(
                f"Historique non consecutif : {barrage}"
            )

        reserves = historique["reserve_mm3"].tolist()

        reserve_j_m2 = reserves[0]
        reserve_j_m1 = reserves[1]
        reserve_j0 = reserves[2]

        capacite = float(
            historique["capacite_mm3"].iloc[-1]
        )

        lignes.append({
            "date_observation": dates[-1],
            "date_prediction": dates[-1] + pd.Timedelta(days=1),
            "barrage": barrage,
            "capacite_mm3": capacite,
            "reserve_j0": reserve_j0,
            "reserve_j_m1": reserve_j_m1,
            "reserve_j_m2": reserve_j_m2,
            "variation_1j": reserve_j0 - reserve_j_m1,
            "moyenne_3j": sum(reserves) / 3
        })

    prediction_df = pd.DataFrame(lignes)

    # 4. Predire les variations
    X = prediction_df[features_attendues]

    deltas = modele.predict(X)

    # 5. Reconstruire les reserves J+1
    prediction_df["variation_predite_mm3"] = deltas

    prediction_df["reserve_predite_mm3"] = (
        prediction_df["reserve_j0"] + deltas
    )

    prediction_df["taux_predit_pct"] = (
        prediction_df["reserve_predite_mm3"]
        / prediction_df["capacite_mm3"] * 100
    )

    # 6. Signaler les predictions physiquement invalides
    prediction_df["prediction_valide"] = (
        (prediction_df["reserve_predite_mm3"] >= 0)
        & (
            prediction_df["reserve_predite_mm3"]
            <= prediction_df["capacite_mm3"]
        )
    )

    # 7. Enregistrer les resultats
    OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    prediction_df.to_csv(
        OUTPUT, index=False, encoding="utf-8-sig"
    )

    print("=== WATERWATCH - PREDICTIONS J+1 ===")
    print(
        prediction_df[
            [
                "date_prediction",
                "barrage",
                "reserve_j0",
                "variation_predite_mm3",
                "reserve_predite_mm3",
                "taux_predit_pct",
                "prediction_valide"
            ]
        ].round({
            "reserve_j0": 3,
            "variation_predite_mm3": 3,
            "reserve_predite_mm3": 3,
            "taux_predit_pct": 3,
        }).to_string(index=False)
    )

    print(f"\nResultats sauvegardes : {OUTPUT}")
    print("ATTENTION : predictions experimentales.")
    print("=== INFERENCE TERMINEE ===")


if __name__ == "__main__":
    main()
