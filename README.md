# WaterWatch Morocco · Aqua Intelligence

Projet d’Aicha EL BEKALI et Malak ACHARI, réalisé à l’EMSI pour le module Déploiement d’applications intelligentes de Pr. Hafssa NACIRI.

WaterWatch suit les réserves de cinq barrages du bassin du Tensift. Il permet de comparer leur remplissage, d’explorer les relevés et de calculer une prévision expérimentale à J+1. Le projet utilise 460 observations sur 92 jours, du 1er août au 31 octobre 2026. L’Agence du bassin hydraulique du Tensift publie ces relevés journaliers dans des fichiers mensuels. [Jeu de données officiel et licence ODbL](https://data.gov.ma/data/dataset/situation-journaliere-des-barrages-dans-le-bassin-du-tensift)

## Architecture

```mermaid
flowchart LR
    A[Excel officiels] --> B[DVC · préparation]
    B --> C[CSV des relevés]
    C --> D[DVC · variables et entraînement Ridge]
    D --> E[Modèle et métadonnées]
    D -. protocole chronologique séparé .-> F[Rapports et suivi MLflow local]
    C --> G[FastAPI]
    E --> G
    C --> H[Streamlit]
    G -->|POST /predict| H
```

Git conserve le code, les rapports versionnés et les pointeurs DVC. DVC suit les classeurs, les données préparées, les variables et le modèle. MLflow conserve l’historique des expériences dans SQLite. GitHub Actions exécute les tests sans artefacts DVC.

## Installation sous Windows PowerShell

Les dépendances directes sont fixées aux versions vérifiées avec Python 3.13.13. Depuis la racine du dépôt, dans un nouvel environnement local, exécuter les commandes suivantes.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

### Préparer ou récupérer les artefacts

Sur un poste disposant du cache DVC, `dvc checkout` restaure les versions documentées par les pointeurs et le verrou. Sur un clone sans cache ni stockage partagé, récupérer les trois classeurs officiels et les placer dans `data/raw/` avec les noms ci-dessous en conservant leur contenu d’origine.

- `data_barrages_tensift_aout_2026.xlsx`
- `data_barrages_tensift_sept_2026.xlsx`
- `data_barrages_tensift_oct_2026.xlsx`

```powershell
dvc repro
dvc status
```

Le pipeline prépare les relevés, construit 445 observations étiquetées et produit `models/ridge_delta_j1.joblib` avec `models/metadata.json`. Si DVC signale un problème de droits sous `ProgramData`, choisir un répertoire de cache accessible pour la session PowerShell, par exemple `$env:DVC_SITE_CACHE_DIR = Join-Path $env:LOCALAPPDATA 'WaterWatch\dvc-cache'`.

Le dépôt ne dispose actuellement d’aucun stockage distant DVC partagé. Pour le binôme, utiliser un dossier commun synchronisé par un espace Drive ou OneDrive institutionnel accessible aux deux autrices. Chacune configure le chemin local vers ce dossier sur son poste, après synchronisation. La première exécute `dvc push` et la seconde attend la synchronisation avant `dvc pull`.

```powershell
$dossierPartage = Read-Host 'Chemin local du dossier partagé synchronisé'
dvc remote add --local -d binome "$dossierPartage"
```

La configuration locale et les accès au stockage restent hors de Git. Pour partager les expériences MLflow, conserver ensemble une copie de la base SQLite et du répertoire d’artefacts de l’expérience.

### Démarrer les services

Activer le même environnement dans deux terminaux ouverts à la racine du dépôt.

```powershell
# Terminal 1
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Terminal 2
python -m streamlit run dashboard/app.py
```

Le dashboard est disponible sur [localhost:8501](http://localhost:8501) et Swagger sur [localhost:8000/docs](http://localhost:8000/docs). Pour utiliser un autre port API, définir `$env:WATERWATCH_API_URL = 'http://127.0.0.1:18000'` dans le terminal Streamlit et démarrer Uvicorn sur le port correspondant.

- **Vue générale** présente les derniers relevés et le taux global pondéré par capacité. La surveillance utilise un seuil pédagogique et signale les taux strictement inférieurs à ce seuil.
- **Explorer** affiche les séries et permet d’exporter les relevés filtrés en CSV. Les marqueurs ambre indiquent des variations journalières d’au moins deux points de pourcentage.
- **Prévision J+1** appelle FastAPI et affiche les dates, la variation prévue, le contrôle physique et la projection orange sur l’historique officiel.

### Vérifier et consulter les expériences

```powershell
python -m pytest -m "not integration" -q
python -m pytest -q
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

La suite complète requiert les artefacts DVC. Les tests comparent les cinq résultats de `POST /predict` au rapport issu de `python scripts/predict_next_day.py`. L’interface MLflow utilise la base locale du poste.

## Résultats et limites

Le test final couvre le 16 au 31 octobre 2026, soit 80 observations, après entraînement sur 365 observations dont les dates cibles vont jusqu’au 15 octobre.

| Modèle | MAE (Mm³) | RMSE (Mm³) |
|---|---:|---:|
| Baseline naïve, dernière réserve connue | 0,0768 | 0,1081 |
| Ridge, alpha = 1,0 | 0,0395 | 0,0659 |

Ces scores mesurent le modèle évalué avant le réentraînement sur les 445 observations étiquetées. Le modèle déployé estime la variation de réserve et l’ajoute au niveau du dernier relevé. Le contrôle physique vérifie seulement que la réserve prévue est comprise entre zéro et la capacité. Le périmètre est limité à cinq barrages et trois mois de relevés, et aucun intervalle de confiance n’a été estimé. La prévision historique affichée correspond au **1er novembre 2026**, à partir des observations du **31 octobre 2026**. [Résultats du test final](reports/ml/final/metriques_test.csv)

## Conteneurs et soutenance

Le fichier Compose décrit deux services et monte les artefacts préparés en lecture seule. Le dashboard utilise `http://api:8000` sur le réseau Compose. La configuration Compose a été validée. Le démarrage des conteneurs reste à vérifier sur un poste où Docker Desktop est opérationnel. [Vérification Docker et déroulé de soutenance](docs/soutenance.md)
