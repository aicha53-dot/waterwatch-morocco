
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Chemins
DATA_FILE = Path("data/processed/barrages_tensift_2026.csv")
REPORT_DIR = Path("reports/eda")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Charger le dataset
df = pd.read_csv(DATA_FILE, parse_dates=["date"])
df = df.sort_values(["barrage", "date"])

print("=== WATERWATCH : ANALYSE EXPLORATOIRE ===")

print(f"\nObservations : {len(df)}")
print(f"Barrages : {df['barrage'].nunique()}")
print(f"Dates : {df['date'].min().date()} au {df['date'].max().date()}")

# Statistiques par barrage
resume = df.groupby("barrage").agg(
    jours=("date", "nunique"),
    capacite_mm3=("capacite_mm3", "first"),
    reserve_min=("reserve_mm3", "min"),
    reserve_max=("reserve_mm3", "max"),
    reserve_moyenne=("reserve_mm3", "mean"),
    reserve_debut=("reserve_mm3", "first"),
    reserve_fin=("reserve_mm3", "last"),
    taux_debut=("taux_remplissage_pct", "first"),
    taux_fin=("taux_remplissage_pct", "last")
)

resume["variation_mm3"] = (
    resume["reserve_fin"] - resume["reserve_debut"]
)

resume["variation_taux_points"] = (
    resume["taux_fin"] - resume["taux_debut"]
)

print("\n=== STATISTIQUES PAR BARRAGE ===")
print(resume.round(2).to_string())

# Vérifier les dates manquantes à l'intérieur de chaque série
df["ecart_jours"] = (
    df.groupby("barrage")["date"].diff().dt.days
)

ruptures = df[
    df["ecart_jours"].notna()
    & (df["ecart_jours"] != 1)
]

print(f"\nRuptures dans les dates : {len(ruptures)}")

# Contrôle des capacités et réserves
anomalies = df[
    (df["capacite_mm3"] <= 0)
    | (df["reserve_mm3"] < 0)
    | (df["reserve_mm3"] > df["capacite_mm3"])
]

print(f"Valeurs hors capacite normale : {len(anomalies)}")

# Sauvegarder le tableau des statistiques
resume.round(3).to_csv(
    REPORT_DIR / "resume_barrages.csv",
    encoding="utf-8-sig"
)

# Graphique : évolution du taux de remplissage
tableau = df.pivot(
    index="date",
    columns="barrage",
    values="taux_remplissage_pct"
)

ax = tableau.plot(figsize=(12, 6), linewidth=2)

ax.set_title(
    "Evolution du taux de remplissage des barrages du Tensift"
)
ax.set_xlabel("Date")
ax.set_ylabel("Taux de remplissage (%)")
ax.grid(True, alpha=0.3)
ax.legend(title="Barrage")

plt.tight_layout()

fichier_graphique = REPORT_DIR / "evolution_remplissage.png"
plt.savefig(fichier_graphique, dpi=160)
plt.close()

print(f"\nTableau : {REPORT_DIR / 'resume_barrages.csv'}")
print(f"Graphique : {fichier_graphique}")
print("\n=== ANALYSE TERMINEE ===")
