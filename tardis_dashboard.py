""" RER D """

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

# Chargement données et modèles
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_dataset.csv", sep=";")
    df["Date"] = pd.to_datetime(df["Date"])
    return df

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

data = load_data()
model = load_model()

# Sidebar (Option filtres)
st.sidebar.title("Filtres")

services = sorted(data["Service"].unique())
selected_services = st.sidebar.multiselect("Service", services, default=services)

years = sorted(data["annee"].unique())
selected_years = st.sidebar.multiselect("Année", years, default=years)

available_months = sorted(data[data["annee"].isin(selected_years)]["mois"].unique())
all_month_labels = {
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

month_options = {all_month_labels.get(m, str(m)): int(m) for m in available_months}
selected_month_labels = st.sidebar.multiselect(
    "Mois",
    list(month_options.keys()),
    default=list(month_options.keys()),
)
selected_months = [month_options[label] for label in selected_month_labels]

stations = sorted(data["Gare de départ"].unique())
selected_stations = st.sidebar.selectbox("Gare de départ", ["Toutes"] + stations)

filtered = data[
    (data["Service"].isin(selected_services))
    & (data["annee"].isin(selected_years))
    & (data["mois"].isin(selected_months))
]
if selected_stations != "Toutes":
    filtered = filtered[filtered["Gare de départ"] == selected_stations]

# Titre + KPIs
st.title("RER D")
st.markdown("Vos trains seront peut-être en retard mais vous le saurez toujours à l'heure.")

col1, col2, col3 = st.columns(3)

avg_delay = filtered["Retard moyen de tous les trains à l'arrivée"].mean()
col1.metric("Retard moyen (min)", f"{avg_delay:.2f} min")

total_trips = filtered["Nombre de circulations prévues"].sum()
col2.metric("Total de trajets prévus", f"{int(total_trips):,}".replace(",", " "))

total_retard = filtered["Nombre de trains en retard à l'arrivée"].sum()
punctuality = (1 - total_retard / total_trips) * 100 if total_trips > 0 else 0.0
col3.metric("Taux de ponctualité", f"{punctuality:.1f}%")
if punctuality < 90:
    col3.warning("Attention, le taux de ponctualité est bas.")
elif punctuality > 99:
    col3.success("Le taux de ponctualité est élevé.")
else:
    col3.info("Le taux de ponctualité est moyen.")

# Visualisations
st.header("Visualisation des retards à l'arrivée")
fig1, ax1 = plt.subplots(figsize=(10, 4))
sns.histplot(
    filtered["Retard moyen de tous les trains à l'arrivée"].dropna(),
    bins=40,
    kde=True,
    ax=ax1,
)
ax1.set_xlabel("Retard moyen (min)")
ax1.set_ylabel("Fréquence")
st.pyplot(fig1)

st.header("Top 15 - Retard moyen par gare de départ")
top_stations = (
    filtered.groupby("Gare de départ")[
        "Retard moyen de tous les trains à l'arrivée"
    ]
    .mean()
    .sort_values(ascending=False)
    .head(15)
)
fig2, ax2 = plt.subplots(figsize=(10, 5))
sns.barplot(x=top_stations.values, y=top_stations.index, ax=ax2, palette="Reds_r")
ax2.set_xlabel("Retard moyen (min)")
ax2.set_ylabel("")
st.pyplot(fig2)

# Prédictions
st.header("Prédire le retard d'un trajet")
pred_col1, pred_col2 = st.columns(2)
with pred_col1:
    pred_service = st.selectbox("Service", services, key="pred_service",)
    pred_depart = st.selectbox("Gare de départ", stations, key="pred_depart")
    pred_arrivee = st.selectbox("Gare d'arrivée", sorted(data["Gare d'arrivée"].unique()), key="pred_arrivee",)

with pred_col2:
    pred_duree = st.number_input(
        "Durée moyenne du trajet (min)",
        min_value=10,
        max_value=600,
        value=120,
    )
    pred_circulation = st.number_input(
        "Nombre de circulations prévues",
        min_value=1,
        max_value=5000,
        value=300,
    )
    pred_annee = st.selectbox("Année du trajet", years, key="pred_annee")
    pred_mois = st.selectbox(
        "Mois du trajet",
        list(all_month_labels.keys()),
        format_func=lambda m: all_month_labels[m],
        key="pred_mois",
    )

if st.button("Prédire le retard"):
    pred_date = pd.to_datetime(f"{pred_annee}-{pred_mois:02d}-01")


    pred_date_ordinal = int(pred_date.toordinal())

    input_df = pd.DataFrame(
        {
            "Date": [pred_date_ordinal],
            "Service": [pred_service],
            "Gare de départ": [pred_depart],
            "Gare d'arrivée": [pred_arrivee],
            "Durée moyenne du trajet": [pred_duree],
            "Nombre de circulations prévues": [pred_circulation],
        }
    )

    input_encoded = pd.get_dummies(input_df, dtype=int)
    input_encoded = input_encoded.reindex(
        columns=model.feature_names_in_,
        fill_value=0,
    )

    prediction = model.predict(input_encoded)[0]
    st.success(f"Retard estimé : **{prediction:.2f} minutes**")