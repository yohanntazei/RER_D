# TARDIS - RER D
Ce dépot contient un projet de Data Science autour des retards lors de trajets en train : exploration des données, entraînement des modèles de Machine Learning, puis une application Streamlit pour visualiser les retards et faire réaliser une prédiction de retard.

## Contenu du dépot
```bash
├── README.md             # Documentation du projet
├── cleaned_dataset.csv   # Dataset nettoyé
├── dataset.csv           # Dataset de base
├── model.joblib          # Modèles entraînés
├── requirements.txt      # Dépendances Phython
├── tardis_dashboard.py   # Application Streamlit
├── tardis_eda.ipynb      # Notebook d'exploration (EDA)
└── tardis_model.ipynb    # Notebook d'entraînement des modèles
```

## Prérequis
- `python3`
- `pip`

## Installation

### Clôner le dépôt
```bash
# Clôner le dépôt
git clone git@github.com:EpitechBachelorPromo2028/B-DAT-200-PAR-2-1-tardis-5.git
# Aller dans le répertoire
cd git@github.com:EpitechBachelorPromo2028/B-DAT-200-PAR-2-1-tardis-5.git
```
### Lancer l'environnement virtuel et les dépendances
```bash
# Créer l'environnement virtuel
python3 -m venv .venv
# Lancer l'environnement virtuel
source .venv/bin/activate
# Installer les dépendances
pip install -r requirements.txt
```

### Lancer l'application Streamlit
```bash
# Lancer l'environnement virtuel avec les dépendances
source .venv/bin/activate
# Lancer l'application Streamlit
streamlit run tardis_dashboard.py
# Suiver l'URL local
```

### Utilisation de l'application
L'application propose :
- des *filtres* en fonction du service, de l'année, du mois, de la gare de départ.
- des *KPIs* : retard moyen, volume de circulations, taux de ponctualité.
- des *graphiques de visualisations* : Retards, Top gares.
- un module de *prédiction* afin de prédire les retards entre deux gares (avec des filtres).

## Qualité
Formattage des fichiers Python avec **ruff**.
```bash
source .venv/bin/activate
ruff check .
```

## Licence
Contributeurs : [Amed Bakayoko](https://github.com/amd1-7), [Ahmed Nour Meziane](https://github.com/ahmednourmeziane48-ui), [Yohann Falana](https://github.com/yohanntazei).