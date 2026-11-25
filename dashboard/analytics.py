import numpy as np
import pandas as pd


def load_observations(path):
    data = pd.read_csv(path, parse_dates=["date"])
    numeric = ["capacite_mm3", "reserve_mm3", "taux_remplissage_pct"]
    required = {"date", "barrage", *numeric}
    if missing := required.difference(data.columns):
        raise ValueError(f"Colonnes manquantes : {', '.join(sorted(missing))}")
    data["date"] = pd.to_datetime(data["date"])
    data[numeric] = data[numeric].apply(pd.to_numeric)
    if (
        data.empty
        or data[["date", "barrage"]].isna().any().any()
        or not np.isfinite(data[numeric].to_numpy()).all()
        or (data["capacite_mm3"] <= 0).any()
        or data.duplicated(["barrage", "date"]).any()
    ):
        raise ValueError("Relevés vides, dupliqués ou incomplets.")
    return data.sort_values(["barrage", "date"])


def latest_observations(data):
    return data.sort_values("date").groupby("barrage").tail(1)


def weighted_fill(observations):
    return 100 * observations["reserve_mm3"].sum() / observations["capacite_mm3"].sum()


def below_threshold(latest, threshold):
    if not 0 <= threshold <= 100:
        raise ValueError("Le seuil doit être compris entre 0 et 100 %.")
    result = latest.loc[latest["taux_remplissage_pct"] < threshold].copy()
    result["ecart_pts"] = threshold - result["taux_remplissage_pct"]
    return result.sort_values("taux_remplissage_pct")


def daily_fill_changes(series):
    consecutive = series["date"].diff().eq(pd.Timedelta(days=1))
    return series["taux_remplissage_pct"].diff().where(consecutive)
