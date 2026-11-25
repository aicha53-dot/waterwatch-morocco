
from pathlib import Path
from datetime import date
import re
import unicodedata

import pandas as pd
from openpyxl import load_workbook


RAW_DIR = Path("data/raw")
OUT_FILE = Path("data/processed/barrages_tensift_2026.csv")


def normaliser(texte):
    if texte is None:
        return ""

    texte = str(texte)
    texte = unicodedata.normalize("NFKD", texte)
    texte = "".join(
        c for c in texte if not unicodedata.combining(c)
    )
    return " ".join(texte.upper().split())


def periode_fichier(fichier):
    nom = fichier.stem.lower()
    correspondance = re.search(
        r"(aout|sept|oct)_(20\d{2})$",
        nom
    )

    if not correspondance:
        raise ValueError(f"Nom de fichier inattendu : {fichier}")

    mois = {"aout": 8, "sept": 9, "oct": 10}
    return int(correspondance.group(2)), mois[correspondance.group(1)]


def extraire_fichier(fichier):
    annee, mois = periode_fichier(fichier)

    wb = load_workbook(
        fichier, read_only=True, data_only=True
    )

    try:
        ws = wb.active
        lignes = list(ws.iter_rows(values_only=True))

        # Localiser l'en-tête JOUR
        entete = next(
            i for i, ligne in enumerate(lignes)
            if normaliser(ligne[0]) == "JOUR"
        )

        # Chaque barrage possède une paire :
        # RESERVE puis TAUX DE REMPLISSAGE
        colonnes_reserve = [
            j for j, valeur in enumerate(lignes[entete])
            if normaliser(valeur).startswith("RESERVE")
        ]

        if not colonnes_reserve:
            raise ValueError(
                f"Aucune colonne RESERVE dans {fichier.name}"
            )

        observations = []

        for col in colonnes_reserve:
            titre_taux = normaliser(
                lignes[entete][col + 1]
            )

            if "TAUX" not in titre_taux:
                raise ValueError(
                    f"Paire de colonnes invalide : {fichier.name}, "
                    f"colonne {col + 1}"
                )

            barrage = str(lignes[0][col]).strip()

            if not barrage or barrage == "None":
                raise ValueError(
                    f"Nom de barrage manquant : {fichier.name}"
                )

            capacite = pd.to_numeric(
                lignes[entete - 1][col],
                errors="coerce"
            )

            for ligne in lignes[entete + 1:]:
                jour = ligne[0]

                # Ignorer les lignes vides ou de total
                if not isinstance(jour, (int, float)):
                    continue

                if int(jour) != jour:
                    continue

                date_mesure = date(
                    annee, mois, int(jour)
                )

                observations.append({
                    "date": date_mesure.isoformat(),
                    "barrage": barrage,
                    "capacite_mm3": capacite,
                    "reserve_mm3": pd.to_numeric(
                        ligne[col], errors="coerce"
                    ),
                    "taux_remplissage_pct": pd.to_numeric(
                        ligne[col + 1], errors="coerce"
                    ),
                    "source_fichier": fichier.name
                })

        return observations

    finally:
        wb.close()


def main():
    fichiers = sorted(RAW_DIR.glob("*.xlsx"))

    if len(fichiers) != 3:
        raise ValueError(
            f"3 fichiers attendus, {len(fichiers)} trouves"
        )

    donnees = []

    for fichier in fichiers:
        print(f"Traitement : {fichier.name}")
        donnees.extend(extraire_fichier(fichier))

    df = pd.DataFrame(donnees)

    if df.empty:
        raise ValueError("Aucune observation extraite")

    df = df.sort_values(
        ["date", "barrage"]
    ).reset_index(drop=True)

    # Contrôles de qualité
    doublons = df.duplicated(
        subset=["date", "barrage"]
    ).sum()

    manquants = df[
        ["capacite_mm3", "reserve_mm3",
         "taux_remplissage_pct"]
    ].isna().sum()

    taux_invalides = (
        (df["taux_remplissage_pct"] < 0) |
        (df["taux_remplissage_pct"] > 100)
    ).sum()

    # Comparaison avec le taux recalculé
    taux_calcule = (
        df["reserve_mm3"] /
        df["capacite_mm3"] * 100
    )

    ecarts = (
        (taux_calcule - df["taux_remplissage_pct"])
        .abs() > 0.5
    ).sum()

    OUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(
        OUT_FILE, index=False, encoding="utf-8-sig"
    )

    print("\n=== RAPPORT DE PREPARATION ===")
    print(f"Observations : {len(df)}")
    print(f"Barrages uniques : {df['barrage'].nunique()}")
    print(f"Date minimale : {df['date'].min()}")
    print(f"Date maximale : {df['date'].max()}")
    print(f"Doublons : {doublons}")
    print(f"Taux hors [0,100] : {taux_invalides}")
    print(f"Ecarts de taux > 0.5 point : {ecarts}")

    print("\nValeurs manquantes :")
    print(manquants.to_string())

    print("\nObservations par fichier :")
    print(
        df.groupby("source_fichier").agg(
            lignes=("date", "size"),
            jours=("date", "nunique"),
            barrages=("barrage", "nunique")
        ).to_string()
    )

    print(f"\nFichier produit : {OUT_FILE}")


if __name__ == "__main__":
    main()
