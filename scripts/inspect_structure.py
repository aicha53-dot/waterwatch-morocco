
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

DATA_DIR = Path("data/raw")

for fichier in sorted(DATA_DIR.glob("*.xlsx")):
    wb = load_workbook(
        fichier,
        read_only=True,
        data_only=True
    )
    ws = wb.active

    print(f"\n{'=' * 60}")
    print(f"FICHIER : {fichier.name}")
    print(f"FEUILLE : {ws.title}")
    print(f"Dimensions declarees : {ws.max_row} lignes x {ws.max_column} colonnes")
    print("=" * 60)

    # Afficher les 8 premières lignes,
    # avec les coordonnées des cellules Excel.
    for ligne in ws.iter_rows(
        min_row=1,
        max_row=8,
        max_col=30
    ):
        elements = []

        for cellule in ligne:
            if cellule.value is not None:
                valeur = str(cellule.value).replace("\n", " ").strip()

                if valeur:
                    adresse = f"{get_column_letter(cellule.column)}{cellule.row}"
                    elements.append(f"{adresse}: {valeur[:65]}")

        print(" | ".join(elements) if elements else "(ligne vide)")

    wb.close()

print("\nINSPECTION TERMINEE")
