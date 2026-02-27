"""RER D"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# Données / modèle
@st.cache_data
def charger_donnees():
    return pd.read_csv("cleaned_dataset.csv")


@st.cache_resource
def charger_modele():
    return joblib.load("model.joblib")


donnees = charger_donnees()
artefact = charger_modele()
modele = artefact["modele"]
encodeurs = artefact["encodeurs"]
variables_modele = artefact["variables_modele"]
metriques = artefact["metriques"]

# Sidebar (filtres)
st.sidebar.title("🔍 Filtres")

# Filtre par année
annees = sorted(donnees["annee"].unique())
annees_selectionnees = st.sidebar.slider(
    "Plage d'années",
    min_value=int(min(annees)),
    max_value=int(max(annees)),
    value=(int(min(annees)), int(max(annees))),
)

# Filtre par mois
noms_mois = {
    1: "Janvier",
    2: "Février",
    3: "Mars",
    4: "Avril",
    5: "Mai",
    6: "Juin",
    7: "Juillet",
    8: "Août",
    9: "Septembre",
    10: "Octobre",
    11: "Novembre",
    12: "Décembre",
}
mois_disponibles = sorted(donnees["mois"].unique())
mois_selectionnes = st.sidebar.multiselect(
    "Mois",
    options=mois_disponibles,
    default=mois_disponibles,
    format_func=lambda x: noms_mois.get(x, str(x)),
)

# Filtre par service
services = ["Tous"] + sorted(donnees["service"].unique().tolist())
service_selectionne = st.sidebar.selectbox("Type de service", services)

# Filtre par gare
toutes_gares = sorted(
    set(donnees["gare_depart"].unique())
    | set(donnees["gare_arrivee"].unique())
)
gare_selectionnee = st.sidebar.selectbox(
    "Filtrer par gare (départ ou arrivée)", ["Toutes"] + toutes_gares
)

# Application des filtres
masque = (
    (donnees["annee"] >= annees_selectionnees[0])
    & (donnees["annee"] <= annees_selectionnees[1])
    & (donnees["mois"].isin(mois_selectionnes))
)
if service_selectionne != "Tous":
    masque &= donnees["service"] == service_selectionne
if gare_selectionnee != "Toutes":
    masque &= (donnees["gare_depart"] == gare_selectionnee) | (
        donnees["gare_arrivee"] == gare_selectionnee
    )

donnees_filtrees = donnees[masque]

# RER D
st.title("RER D")
st.markdown(
    "Vos trains seront peut-être en retard mais vous le saurez toujours à l'heure."
)

# Statistiques clés
st.header("Statistiques clés")

col1, col2, col3, col4 = st.columns(4)

with col1:
    total_trajets = int(donnees_filtrees["nb_trains_prevus"].sum())
    st.metric("Trajets prévus", f"{total_trajets:,}")

with col2:
    retard_moyen = donnees_filtrees["retard_moy_tous_arrivee"].mean()
    st.metric("Retard moyen arrivée", f"{retard_moyen:.2f} min")

with col3:
    ponctualite = donnees_filtrees["taux_ponctualite"].mean() * 100
    st.metric("Taux de ponctualité", f"{ponctualite:.1f}%")

with col4:
    taux_annul = donnees_filtrees["taux_annulation"].mean() * 100
    st.metric("Taux d'annulation", f"{taux_annul:.1f}%")

mois_txt = (
    ", ".join(noms_mois[m] for m in sorted(mois_selectionnes))
    if len(mois_selectionnes) < 12
    else "tous"
)
st.caption(
    f"{len(donnees_filtrees):,} enregistrements "
    f"({annees_selectionnees[0]}–{annees_selectionnees[1]}, "
    f"mois: {mois_txt}, "
    f"service: {service_selectionne}, gare: {gare_selectionnee})"
)

# Visualisations
## Retards
st.header("Distribution des retards")

col_viz1, col_viz2 = st.columns(2)

with col_viz1:
    fig, ax = plt.subplots(figsize=(8, 4))
    donnees_viz = donnees_filtrees["retard_moy_tous_arrivee"]
    ax.hist(donnees_viz, bins=40, edgecolor="black", alpha=0.7, color="steelblue")
    if len(donnees_viz) > 0:
        ax.axvline(
            donnees_viz.mean(),
            color="red",
            linestyle="--",
            label=f"Moyenne : {donnees_viz.mean():.1f} min",
        )
    ax.set_xlabel("Retard moyen à l'arrivée (min)")
    ax.set_ylabel("Fréquence")
    ax.set_title("Distribution des retards moyens")
    ax.legend()
    st.pyplot(fig)
    plt.close()

with col_viz2:
    fig, ax = plt.subplots(figsize=(8, 4))
    etiq_mois = [
        "Jan",
        "Fév",
        "Mar",
        "Avr",
        "Mai",
        "Jun",
        "Jul",
        "Aoû",
        "Sep",
        "Oct",
        "Nov",
        "Déc",
    ]
    retards_mois = donnees_filtrees.groupby("mois")["retard_moy_tous_arrivee"].mean()
    ax.bar(retards_mois.index, retards_mois.values, color="steelblue")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(etiq_mois, fontsize=9)
    ax.set_xlabel("Mois")
    ax.set_ylabel("Retard moyen (min)")
    ax.set_title("Retard moyen par mois")
    for i, v in zip(retards_mois.index, retards_mois.values):
        if not np.isnan(v):
            ax.text(i, v + 0.05, f"{v:.1f}", ha="center", fontsize=8)
    st.pyplot(fig)
    plt.close()

# Heatmap
st.header("Carte de chaleur — Année × Mois")

donnees_heatmap = (
    donnees_filtrees.groupby(["annee", "mois"])["retard_moy_tous_arrivee"]
    .mean()
    .unstack(fill_value=np.nan)
)

if not donnees_heatmap.empty:
    fig, ax = plt.subplots(figsize=(12, max(3, len(donnees_heatmap) * 0.5)))
    etiq = [
        "Jan",
        "Fév",
        "Mar",
        "Avr",
        "Mai",
        "Jun",
        "Jul",
        "Aoû",
        "Sep",
        "Oct",
        "Nov",
        "Déc",
    ]
    sns.heatmap(
        donnees_heatmap,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        xticklabels=etiq,
        ax=ax,
        cbar_kws={"label": "Retard moyen (min)"},
    )
    ax.set_title("Retard moyen à l'arrivée (Année × Mois)")
    ax.set_ylabel("Année")
    ax.set_xlabel("Mois")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
else:
    st.info("Aucune donnée pour les filtres sélectionnés.")

# Prédire les retards
st.header("Prédiction de retard")
st.markdown(
    "Entrez les paramètres du trajet pour obtenir une estimation du retard moyen à l'arrivée."
)

col_pred1, col_pred2 = st.columns(2)

with col_pred1:
    gares_depart = sorted(encodeurs["gare_depart"].classes_.tolist())
    pred_depart = st.selectbox("Gare de départ", gares_depart)

    gares_arrivee = sorted(encodeurs["gare_arrivee"].classes_.tolist())
    pred_arrivee = st.selectbox("Gare d'arrivée", gares_arrivee)

    pred_service = st.selectbox(
        "Type de service", sorted(encodeurs["service"].classes_.tolist())
    )

with col_pred2:
    pred_duree = st.number_input(
        "Durée du trajet (min)", min_value=10, max_value=600, value=120
    )
    pred_trains = st.number_input(
        "Nombre de trains prévus", min_value=1, max_value=1000, value=200
    )
    pred_mois = st.selectbox("Mois", mois_disponibles)
    pred_annee = st.slider("Année", int(min(annees)), int(max(annees)), 2025)

if st.button("Prédire le retard", type="primary"):
    try:
        est_intl = 1 if pred_service == "International" else 0

        dep_enc = encodeurs["gare_depart"].transform([pred_depart])[0]
        arr_enc = encodeurs["gare_arrivee"].transform([pred_arrivee])[0]
        svc_enc = encodeurs["service"].transform([pred_service])[0]

        variables = pd.DataFrame(
            [
                [
                    dep_enc,
                    arr_enc,
                    svc_enc,
                    pred_duree,
                    pred_trains,
                    pred_mois,
                    pred_annee,
                    est_intl,
                ]
            ],
            columns=variables_modele,
        )

        prediction = modele.predict(variables)[0]

        st.success(f"**Retard moyen prédit à l'arrivée : {prediction:.2f} minutes**")

        st.markdown("**Contexte de la prédiction :**")
        st.markdown(
            f"- Trajet : {pred_depart} → {pred_arrivee}\n"
            f"- Service : {pred_service} | Mois : {noms_mois[pred_mois]} | Année : {pred_annee}\n"
            f"- Durée : {pred_duree} min | Trains prévus : {pred_trains}"
        )

        st.caption(
            f"Modèle : Gradient Boosting | R²={metriques['r2']:.3f} | "
            f"RMSE={metriques['rmse']:.2f} min | MAE={metriques['mae']:.2f} min"
            f"Le modèle peut faire des erreurs vérifier toujours vos trajets."
        )

    except ValueError as e:
        st.error(
            f"Erreur de prédiction : {e}. "
            "La gare ou le service sélectionné n'est peut-être pas dans les données d'entraînement."
        )
