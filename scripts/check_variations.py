
import pandas as pd

df = pd.read_csv(
    "data/processed/barrages_tensift_2026.csv",
    parse_dates=["date"]
)

df = df.sort_values(["barrage", "date"]).copy()

# Calculer les changements d'un jour au suivant
df["variation_pct_points"] = (
    df.groupby("barrage")["taux_remplissage_pct"].diff()
)

df["variation_mm3"] = (
    df.groupby("barrage")["reserve_mm3"].diff()
)

# Détecter les variations importantes
anomalies = df[
    df["variation_pct_points"].abs() >= 2
].copy()

anomalies["amplitude"] = (
    anomalies["variation_pct_points"].abs()
)

anomalies = anomalies.sort_values(
    "amplitude", ascending=False
)

print("\n=== VARIATIONS IMPORTANTES (>= 2 POINTS) ===")
print("Nombre de variations :", len(anomalies))

print(
    anomalies[
        ["date", "barrage", "variation_pct_points",
         "variation_mm3", "source_fichier"]
    ].round(3).to_string(index=False)
)

# Examiner particulièrement la transition septembre-octobre
print("\n=== TRANSITION SEPTEMBRE / OCTOBRE ===")

transition = df[
    df["date"].isin(
        pd.to_datetime(["2026-09-30", "2026-10-01"])
    )
]

print(
    transition[
        ["date", "barrage", "reserve_mm3",
         "taux_remplissage_pct", "variation_pct_points"]
    ].round(3).to_string(index=False)
)

print("\n=== CONTROLE TERMINE ===")
