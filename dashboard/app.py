from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.analytics import below_threshold, daily_fill_changes, latest_observations, load_observations, weighted_fill
from dashboard.api_client import PredictionError, fetch_prediction

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data/processed/barrages_tensift_2026.csv"
COLORS = ["#087F8C", "#356BA5", "#D59639", "#8A6AA7", "#2D9C85"]
LABELS = {"Bge My abdrhmane": "Barrage Moulay Abderrahmane"}
DISCLAIMER = "Prévision expérimentale à J+1, basée sur le dernier relevé disponible. Ne constitue pas une mesure en temps réel."

st.set_page_config(page_title="WaterWatch | Aqua Intelligence", page_icon="💧", layout="wide", initial_sidebar_state="expanded")

st.html("""
<style>
.ww-hero {background:#0B1829;color:white;
  border-radius:16px;padding:clamp(18px,3vw,30px);margin-bottom:12px;}
.ww-hero .ww-kicker {font-size:12px;letter-spacing:2px;text-transform:uppercase;color:#A5E0DC;font-weight:700;}
.ww-hero h1 {font-size:2.15rem;margin:8px 0;color:white;line-height:1.2;}
.ww-hero p {font-size:0.96rem;color:#D9E9EE;margin:0;}
</style>
""")

@st.cache_data(show_spinner=False)
def charger_donnees(version):
    return load_observations(DATA_FILE)


def nom_barrage(barrage):
    return LABELS.get(barrage, barrage)


def barrage_index(state_key):
    previous = st.session_state.get(state_key)
    return barrages.index(previous) if previous in barrages else 0


def courbe(series, colonne, unite, couleur="#087F8C", variations=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series["date"], y=series[colonne], mode="lines+markers" if len(series) == 1 else "lines",
                             line=dict(color=couleur, width=3),
                             hovertemplate="%{x|%d/%m/%Y}<br>%{y:.2f} " + unite + "<extra></extra>"))
    if variations is not None and not variations.empty:
        fig.add_trace(go.Scatter(
            x=variations.index, y=series.set_index("date").loc[variations.index, colonne],
            customdata=variations, mode="markers", marker=dict(color="#D59639", size=9),
            hovertemplate="%{x|%d/%m/%Y}<br>%{y:.2f} " + unite
            + "<br>Variation sur un jour : %{customdata:+.2f} points<extra></extra>",
        ))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=18, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      showlegend=False, hovermode="x unified",
                      font=dict(color="#334155"),
                      xaxis=dict(showgrid=False, tickformat="%d/%m"),
                      yaxis=dict(gridcolor="#E8EDF2", zeroline=False, title=unite))
    return fig

try:
    donnees = charger_donnees(DATA_FILE.stat().st_mtime_ns)
except (OSError, ValueError) as err:
    st.error(f"Données indisponibles : {err}. Lance d'abord 'dvc repro'.")
    st.stop()

barrages = sorted(donnees["barrage"].unique().tolist())
latest = latest_observations(donnees)
first = donnees.groupby("barrage").head(1).copy()
date_max = donnees["date"].max().date()
total_volume = latest["reserve_mm3"].sum()
taux_global = weighted_fill(latest)
precedent = weighted_fill(first)

with st.sidebar:
    st.markdown("## 💧 WaterWatch")
    st.caption("AQUA INTELLIGENCE · TENSIFT")
    st.divider()
    page = st.radio("Navigation", ["Vue générale", "Explorer", "Prévision J+1"], label_visibility="collapsed")
    st.divider()
    st.caption(f"Dernières mesures : {date_max:%d/%m/%Y}")
    st.caption("[Relevés officiels sur data.gov.ma](https://data.gov.ma/data/dataset/situation-journaliere-des-barrages-dans-le-bassin-du-tensift)")
    st.caption("Relevés journaliers publiés mensuellement.")

st.html("""
<div class="ww-hero">
  <div class="ww-kicker">WaterWatch Morocco · Bassin du Tensift</div>
  <h1>Intelligence hydrique</h1>
  <p>Explorer les réserves, comprendre les tendances et prévoir à J+1.</p>
</div>
""")

if page == "Vue générale":
    st.subheader("Vue générale")
    st.caption(f"Dernière observation officielle disponible le {date_max:%d/%m/%Y}")
    cols = st.columns(4, gap="medium")
    with cols[0]:
        st.metric("Réserve totale", f"{total_volume:.1f} Mm³", border=True)
    with cols[1]:
        st.metric("Taux global pondéré", f"{taux_global:.1f} %",
                  delta=f"{taux_global - precedent:+.1f} pts depuis le {donnees['date'].min():%d/%m}", border=True)
    with cols[2]:
        st.metric("Barrages suivis", f"{len(barrages)}", border=True)
    with cols[3]:
        st.metric("Historique", f"{donnees['date'].nunique()} jours", border=True)

    st.subheader("Surveillance des seuils")
    with st.container(border=True):
        seuil = st.slider("Seuil de remplissage (%)", 0, 100,
                          st.session_state.get("last_seuil", 70), step=5, key="seuil")
        st.session_state["last_seuil"] = seuil
        st.caption("Repère pédagogique configurable, appliqué au dernier relevé officiel de chaque barrage. Ce seuil n’a pas de valeur réglementaire.")
        alertes = below_threshold(latest, seuil)
        if alertes.empty:
            st.success("Aucun barrage sous le seuil sélectionné.")
        else:
            st.markdown(f"**{len(alertes)} sur {len(barrages)} sous le seuil de {seuil} %**")
            for debut in range(0, len(alertes), 2):
                groupe = alertes.iloc[debut:debut + 2]
                for colonne, ligne in zip(st.columns(2), groupe.itertuples()):
                    colonne.metric(nom_barrage(ligne.barrage), f"{ligne.taux_remplissage_pct:.2f} %",
                                   delta=f"−{ligne.ecart_pts:.2f} pts sous le seuil",
                                   delta_color="off", border=True)

    st.subheader("Évolution des taux de remplissage")
    with st.container(border=True):
        fig = go.Figure()
        for i, barrage in enumerate(barrages):
            s = donnees[donnees["barrage"] == barrage]
            fig.add_trace(go.Scatter(x=s["date"], y=s["taux_remplissage_pct"],
                                     name=nom_barrage(barrage), mode="lines",
                                     hovertemplate="%{x|%d/%m/%Y}<br>%{y:.2f} %",
                                     line=dict(width=2.8, color=COLORS[i % len(COLORS)])))
        fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          hovermode="x unified", legend=dict(orientation="h", y=-0.18),
                          font=dict(color="#334155"),
                          xaxis=dict(showgrid=False, tickformat="%d/%m"),
                          yaxis=dict(title="Remplissage (%)", gridcolor="#E8EDF2"))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Situation par barrage")
    tableau = latest.sort_values("taux_remplissage_pct").assign(barrage=latest["barrage"].map(nom_barrage))
    st.dataframe(tableau, hide_index=True, width="stretch",
                 column_order=["barrage", "reserve_mm3", "capacite_mm3", "taux_remplissage_pct", "date"],
                 column_config={
                     "barrage": "Barrage",
                     "reserve_mm3": st.column_config.NumberColumn("Réserve (Mm³)", format="%.2f"),
                     "capacite_mm3": st.column_config.NumberColumn("Capacité (Mm³)", format="%.2f"),
                     "taux_remplissage_pct": st.column_config.ProgressColumn("Remplissage (%)", min_value=0, max_value=100, format="%.2f"),
                     "date": st.column_config.DateColumn("Relevé officiel", format="DD/MM/YYYY"),
                 })
    st.caption("Le taux global rapporte la somme des réserves à la somme des capacités.")

elif page == "Explorer":
    st.subheader("Exploration historique")
    barrage = st.selectbox("Choisir un barrage", barrages, format_func=nom_barrage, key="explorer_barrage",
                          index=barrage_index("last_explorer"))
    st.session_state["last_explorer"] = barrage
    serie = donnees[donnees["barrage"] == barrage].copy()
    debut = serie["date"].min().date()
    fin = serie["date"].max().date()
    if debut != fin:
        debut, fin = st.slider("Période des relevés", debut, fin, (debut, fin), format="DD/MM/YYYY")
    changements = daily_fill_changes(serie)
    serie = serie.loc[serie["date"].between(pd.Timestamp(debut), pd.Timestamp(fin))]
    if serie.empty:
        st.info("Aucun relevé pour la période sélectionnée.")
        st.stop()
    premier = serie.iloc[0]
    dernier = serie.iloc[-1]
    changements = changements.loc[serie.index]
    variations = changements[changements.abs() >= 2]
    variations.index = serie.loc[variations.index, "date"]
    a, b, c = st.columns(3)
    a.metric("Réserve en fin de période", f"{dernier['reserve_mm3']:.3f} Mm³",
             delta=f"{dernier['reserve_mm3'] - premier['reserve_mm3']:+.3f} Mm³", delta_color="off", border=True)
    b.metric("Remplissage en fin de période", f"{dernier['taux_remplissage_pct']:.1f} %",
             delta=f"{dernier['taux_remplissage_pct'] - premier['taux_remplissage_pct']:+.2f} pts", delta_color="off", border=True)
    c.metric("Capacité normale", f"{dernier['capacite_mm3']:.2f} Mm³", border=True)
    with st.container(border=True):
        st.markdown("**Évolution de la réserve**")
        st.plotly_chart(courbe(serie, "reserve_mm3", "Mm³"), width="stretch")
    with st.container(border=True):
        st.markdown("**Évolution du remplissage**")
        st.plotly_chart(courbe(serie, "taux_remplissage_pct", "%", "#356BA5", variations), width="stretch")
        if not variations.empty:
            st.caption("Les points ambre indiquent des variations d’au moins 2 points de pourcentage entre deux jours consécutifs. Les relevés officiels sont conservés.")
    export = serie[["date", "reserve_mm3", "capacite_mm3", "taux_remplissage_pct", "barrage"]]
    st.download_button("Télécharger les relevés filtrés", export.to_csv(index=False).encode("utf-8-sig"),
                       "waterwatch-releves.csv", mime="text/csv")
    with st.expander("Afficher les relevés"):
        st.dataframe(export.drop(columns="barrage").sort_values("date", ascending=False), hide_index=True,
                     width="stretch", column_config={
                         "date": st.column_config.DateColumn("Relevé officiel", format="DD/MM/YYYY"),
                         "reserve_mm3": st.column_config.NumberColumn("Réserve (Mm³)", format="%.3f"),
                         "capacite_mm3": st.column_config.NumberColumn("Capacité (Mm³)", format="%.2f"),
                         "taux_remplissage_pct": st.column_config.NumberColumn("Remplissage (%)", format="%.2f"),
                     })

else:
    st.subheader("Prévision expérimentale J+1")
    st.info(DISCLAIMER)
    barrage = st.selectbox("Barrage à prévoir", barrages, format_func=nom_barrage, key="prediction_barrage",
                          index=barrage_index("last_prediction"))
    st.session_state["last_prediction"] = barrage
    if st.button("Calculer la prévision", type="primary"):
        st.session_state.pop("ww_prediction", None)
        try:
            with st.spinner("Calcul de la prévision…"):
                st.session_state["ww_prediction"] = fetch_prediction(barrage)
        except PredictionError as exc:
            st.error(str(exc))
    result = st.session_state.get("ww_prediction")
    if result and result["barrage"] == barrage:
        date_observee = pd.Timestamp(result["date_derniere_observation"])
        date_prevue = pd.Timestamp(result["date_prediction"])
        st.caption(f"Relevé du {date_observee:%d/%m/%Y} · Prévision du {date_prevue:%d/%m/%Y}")
        x, y, z, w = st.columns(4)
        x.metric("Réserve observée", f"{result['reserve_actuelle_mm3']:.3f} Mm³", border=True)
        y.metric("Réserve prévue", f"{result['reserve_predite_mm3']:.3f} Mm³", border=True)
        z.metric("Taux prévu", f"{result['taux_predit_pct']:.2f} %", border=True)
        w.metric("Variation prévue", f"{result['variation_predite_mm3']:+.3f} Mm³", border=True)

        # Graphique historique + prediction J+1
        historique = (
            donnees[(donnees["barrage"] == barrage) & (donnees["date"] <= date_observee)]
            .tail(21)
        )
        if historique.empty or historique["date"].iloc[-1] != date_observee:
            st.warning("L’historique local ne contient pas le dernier relevé utilisé par l’API.")

        fig_prevision = go.Figure()

        # Mesures officielles
        fig_prevision.add_trace(go.Scatter(
            x=historique["date"],
            y=historique["reserve_mm3"],
            mode="lines",
            name="Réserves observées",
            line=dict(color="#087F8C", width=3),
            hovertemplate="%{x|%d/%m/%Y}<br>%{y:.3f} Mm³<extra>Observé</extra>"
        ))

        # Projection expérimentale du dernier relevé vers J+1
        fig_prevision.add_trace(go.Scatter(
            x=[date_observee, date_prevue],
            y=[
                result["reserve_actuelle_mm3"],
                result["reserve_predite_mm3"]
            ],
            mode="lines+markers",
            name="Prévision Ridge J+1",
            line=dict(
                color="#D59639",
                width=3,
                dash="dash"
            ),
            marker=dict(size=[0, 10], symbol="diamond"),
            hovertemplate="%{x|%d/%m/%Y}<br>%{y:.3f} Mm³<extra></extra>"
        ))

        fig_prevision.update_layout(
            height=370,
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#334155"),
            hovermode="x unified",
            legend=dict(
                orientation="h",
                y=-0.2
            ),
            xaxis=dict(
                title=None,
                showgrid=False,
                tickformat="%d/%m"
            ),
            yaxis=dict(
                title="Réserve (Mm³)",
                gridcolor="#E8EDF2",
                zeroline=False
            )
        )

        st.markdown("#### Historique et projection J+1")

        with st.container(border=True):
            st.plotly_chart(
                fig_prevision,
                width="stretch"
            )
            st.caption(
                "Ligne turquoise : observations officielles. "
                "Point orange : prévision expérimentale. "
                "Aucun intervalle de confiance n'est estimé."
            )

        if result["prediction_valide"]:
            st.success(
               "Contrôle physique satisfait. La réserve prévue est comprise entre zéro et la capacité du barrage."
            )
        else:
            st.error("Prévision hors limites physiques : ne pas utiliser sans vérification.")
        st.caption(f"Modèle déployé · {result['modele']}")
    else:
        st.caption("Sélectionne un barrage puis lance une prévision pour afficher le résultat.")
    with st.expander("Comment fonctionne le modèle Ridge ?"):
        st.write("Le modèle estime la variation de réserve à partir des trois derniers relevés, de la capacité et de l’identité du barrage. La variation estimée est ajoutée à la dernière réserve observée.")

st.divider()
st.caption("WaterWatch Morocco · Prototype académique MLOps · Aicha EL BEKALI & Malak ACHARI · Source : data.gov.ma")
