
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw")
fichiers = sorted(DATA_DIR.glob("*.xlsx"))

print("=== AUDIT DES DONNEES WATERWATCH ===")
print(f"Nombre de fichiers : {len(fichiers)}")

for fichier in fichiers:
    print(f"\nFICHIER : {fichier.name}")
    print(f"Taille : {fichier.stat().st_size:,} octets")

    try:
        excel = pd.ExcelFile(fichier)

        print(f"Feuilles : {excel.sheet_names}")

        for feuille in excel.sheet_names:
            print(f"\n--- Feuille : {feuille} ---")

            df = pd.read_excel(
                excel,
                sheet_name=feuille,
                header=None,
                nrows=8
            )

            print(df.to_string(index=False, header=False))

    except Exception as erreur:
        print(f"ERREUR : {erreur}")

print("\n=== FIN DE L'AUDIT ===")
