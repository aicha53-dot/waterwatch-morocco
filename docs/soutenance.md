# Soutenance WaterWatch Morocco · 15 minutes

| Temps | Sujet | Démonstration |
|---|---|---|
| 0–2 min | Besoin et périmètre | Expliquer la publication mensuelle des relevés journaliers, les cinq barrages et la période août–octobre 2026. |
| 2–5 min | Suivi des réserves | Ouvrir Vue générale. Lire 149,4 Mm³ et 74,0 %. Passer de 70 % à 60 % puis 80 % pour montrer successivement 2, 1 et 4 barrages sous le seuil pédagogique. |
| 5–7 min | Lecture des séries | Dans Explorer, filtrer Lalla Takerkoust puis Yacoub El Mansour autour de la fin septembre. Survoler les points ambre et lancer l’export des relevés. |
| 7–10 min | Protocole ML | Présenter la baseline de persistance, Ridge et Random Forest. Montrer le test chronologique final et expliquer le réentraînement distinct du modèle déployé. |
| 10–13 min | Prévision et API | Ouvrir Swagger puis Prévision J+1. Calculer la projection de Lalla Takerkoust, 30,321 Mm³ au 1er novembre 2026. Montrer le dernier relevé, le segment orange et le contrôle physique. |
| 13–15 min | Reproductibilité et limites | Montrer les étapes de DVC, les runs MLflow, la CI et les résultats de pytest. Rappeler la couverture géographique et temporelle, ainsi que la nature expérimentale du résultat. |

La MAE du test final passe de 0,0768 à 0,0395 Mm³, soit environ 49 % de baisse face à la baseline sur cette période. La RMSE passe de 0,1081 à 0,0659 Mm³. Le modèle déployé exploite les trois derniers relevés consécutifs, la capacité, la variation sur un jour, la moyenne sur trois jours et l’identité du barrage.

## Répétition avant la présentation

- Démarrer les services, ouvrir les trois pages et répéter la démonstration dans le navigateur de projection. Capturer les écrans depuis l’application en fonctionnement.
- Préparer une lecture des résultats depuis le CSV d’inférence si l’API rencontre une panne pendant la présentation. Présenter ce CSV comme un résultat calculé à l’avance.
- Compléter les références du module avec les supports de Pr. Hafssa NACIRI. Aucun support de cours n’a été trouvé dans le dépôt.

## Vérification Docker à réaliser sur un poste équipé

Préparer les artefacts avec DVC avant de démarrer Compose. Les deux ports locaux doivent être libres. Depuis la racine du dépôt, avec le moteur Docker Desktop actif, exécuter la procédure de validation suivante.

```powershell
docker compose config -q
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8501/_stcore/health
```

Vérifier ensuite une prévision depuis Streamlit et arrêter les conteneurs avec `docker compose down`. Seule la validation statique de Compose a été réalisée dans l’environnement de travail.

## Extension Prefect proposée

Déclencher un flux à la réception d’une nouvelle publication mensuelle. Le flux vérifierait le schéma, les dates, les doublons et les capacités, puis appellerait DVC pour produire les données préparées. L’entraînement d’un nouveau modèle serait déclenché après validation du protocole adapté à la nouvelle période, suivi d’un test API avant promotion. Le pipeline historique reste figé avec son découpage et ses 445 observations étiquetées.
