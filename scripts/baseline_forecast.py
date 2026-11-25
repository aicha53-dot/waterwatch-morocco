
from pathlib import Path
import pandas as pd

DATA_FILE = Path("data/processed/barrages_tensift_2026.csv")
REPORT_DIR = Path("reports/ml")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Charger et trier les donnees
df = pd.read_csv(DATA_FILE, parse_dates=["date"])
df = df.sort_values(["barrage", "date"]).copy()

assert not df.duplicated(["barrage", "date"]).any(), (
    "Dates dupliquees pour un meme barrage"
)

assert df["reserve_mm3"].notna().all(), (
    "Reserves manquantes"
)

# 2. Construire la cible J+1 pour chaque barrage
df["date_cible"] = (
    df.groupby("barrage")["date"].shift(-1)
)

df["reserve_j1"] = (
    df.groupby("barrage")["reserve_mm3"].shift(-1)
)

# Garder uniquement les vrais jours consecutifs
jours_ecart = (df["date_cible"] - df["date"]).dt.days
df = df.loc[jours_ecart.eq(1)].copy()

# 3. Construire les jeux chronologiques
train = df[df["date_cible"] <= "2026-09-30"]

validation = df[
    (df["date_cible"] >= "2026-10-01") &
    (df["date_cible"] <= "2026-10-15")
]

test = df[
    (df["date_cible"] >= "2026-10-16") &
    (df["date_cible"] <= "2026-10-31")
]

print("=== WATERWATCH - PREVISION J+1 ===")
print(f"Entrainement : {len(train)} observations")
print(f"Validation   : {len(validation)} observations")
print(f"Test reserve : {len(test)} observations")

assert len(train) > 0 and len(validation) > 0
assert len(test) > 0

# 4. Baseline : demain = aujourd'hui
validation = validation.copy()
validation["prediction"] = validation["reserve_mm3"]

def calculer_metriques(donnees):
    erreurs = donnees["reserve_j1"] - donnees["prediction"]

    mae = erreurs.abs().mean()
    rmse = (erreurs.pow(2).mean()) ** 0.5

    return pd.Series({
        "MAE_mm3": mae,
        "RMSE_mm3": rmse
    })

# 5. Mesurer sur la validation uniquement
global_mae = (
    validation["reserve_j1"] -
    validation["prediction"]
).abs().mean()

global_rmse = (
    (
        validation["reserve_j1"] -
        validation["prediction"]
    ).pow(2).mean()
) ** 0.5

resultats = validation.groupby("barrage").apply(
    calculer_metriques,
    include_groups=False
)

print("\n=== BASELINE - VALIDATION ===")
print(f"MAE globale  : {global_mae:.4f} Mm3")
print(f"RMSE globale : {global_rmse:.4f} Mm3")

print("\n=== RESULTATS PAR BARRAGE ===")
print(resultats.round(4).to_string())

# 6. Sauvegarder les metriques
resultats.to_csv(
    REPORT_DIR / "baseline_validation.csv",
    encoding="utf-8-sig"
)

print("\nTest final non evalue : reserve pour la fin.")
print("=== BASELINE TERMINEE ===")
