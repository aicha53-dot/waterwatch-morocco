
from pathlib import Path
import pandas as pd

INPUT = Path("data/processed/barrages_tensift_2026.csv")
OUTPUT = Path("data/features/forecast_j1.csv")

# 1. Charger les donnees
df = pd.read_csv(INPUT, parse_dates=["date"])

df = df.sort_values(
    ["barrage", "date"]
).reset_index(drop=True)

assert not df.duplicated(["barrage", "date"]).any()

# 2. Construire les variables historiques
groupe = df.groupby("barrage")

df["reserve_j0"] = df["reserve_mm3"]

df["reserve_j_m1"] = groupe["reserve_mm3"].shift(1)
df["reserve_j_m2"] = groupe["reserve_mm3"].shift(2)

df["variation_1j"] = (
    df["reserve_j0"] - df["reserve_j_m1"]
)

df["moyenne_3j"] = groupe["reserve_mm3"].transform(
    lambda serie: serie.rolling(
        window=3,
        min_periods=3
    ).mean()
)

# 3. Construire la cible : le lendemain
df["date_cible"] = groupe["date"].shift(-1)

df["reserve_j1"] = groupe["reserve_mm3"].shift(-1)

# Ne conserver que les jours consecutifs
ecart_jours = (
    df["date_cible"] - df["date"]
).dt.days

df = df.loc[ecart_jours.eq(1)].copy()

# 4. Retirer les lignes sans historique suffisant
colonnes = [
    "reserve_j0",
    "reserve_j_m1",
    "reserve_j_m2",
    "variation_1j",
    "moyenne_3j",
    "capacite_mm3",
    "reserve_j1"
]

df = df.dropna(subset=colonnes).copy()

# 5. Garder les variables utiles
features = df[
    [
        "date",
        "date_cible",
        "barrage",
        "capacite_mm3",
        "reserve_j0",
        "reserve_j_m1",
        "reserve_j_m2",
        "variation_1j",
        "moyenne_3j",
        "reserve_j1"
    ]
].copy()

# 6. Controles de qualite
assert (features["date_cible"] > features["date"]).all()

assert not features.duplicated(
    ["date_cible", "barrage"]
).any()

# 7. Sauvegarde
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

features.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

# 8. Verification du decoupage temporel
train = features[
    features["date_cible"] <= "2026-09-30"
]

validation = features[
    (features["date_cible"] >= "2026-10-01") &
    (features["date_cible"] <= "2026-10-15")
]

test = features[
    (features["date_cible"] >= "2026-10-16") &
    (features["date_cible"] <= "2026-10-31")
]

print("=== WATERWATCH - FEATURE ENGINEERING ===")

print(f"Observations totales : {len(features)}")
print(f"Entrainement : {len(train)}")
print(f"Validation : {len(validation)}")
print(f"Test reserve : {len(test)}")

print("\nValeurs manquantes :")
print(features.isna().sum().to_string())

print("\nApercu :")
print(features.head(5).to_string(index=False))

print(f"\nFichier genere : {OUTPUT}")
print("=== TERMINE ===")
