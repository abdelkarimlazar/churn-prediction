"""Application Streamlit : prédiction de l'attrition client.

Lancement : streamlit run app.py
Le modèle est chargé depuis models/. Il n'est jamais réentraîné ici.
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from churn_utils import CATEGORICAL, FEATURES, LABELS, clean, explain, make_explainer

ROOT = Path(__file__).parent
BLUE, ORANGE = "#1F5C66", "#E0763A"
INTERNET_OPTIONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                    "TechSupport", "StreamingTV", "StreamingMovies"]
FR = {
    "Yes": "Oui", "No": "Non", "Female": "Femme", "Male": "Homme",
    "Month-to-month": "Mensuel", "One year": "1 an", "Two year": "2 ans",
    "Fiber optic": "Fibre", "DSL": "DSL", "No internet service": "Pas d'internet",
    "No phone service": "Pas de téléphone", "Electronic check": "Chèque électronique",
    "Mailed check": "Chèque postal", "Bank transfer (automatic)": "Virement automatique",
    "Credit card (automatic)": "Carte bancaire automatique",
}
BASE = {"gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "tenure": 2, "MonthlyCharges": 85.0, **dict.fromkeys(INTERNET_OPTIONS, "No")}
PROFILES = {
    "Nouveau client, contrat mensuel": BASE,
    "Client ancien, contrat de 2 ans": {
        **BASE, "Partner": "Yes", "Dependents": "Yes", "InternetService": "DSL",
        "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "TechSupport": "Yes", "Contract": "Two year",
        "PaperlessBilling": "No", "PaymentMethod": "Credit card (automatic)",
        "tenure": 60, "MonthlyCharges": 65.0},
}


def fr(value):
    return FR.get(value, value)


@st.cache_resource
def load_model():
    pipeline = joblib.load(ROOT / "models" / "churn_pipeline.joblib")
    metadata = json.loads((ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))
    return pipeline, metadata, make_explainer(pipeline)


def load_profile():
    for key, value in PROFILES[st.session_state["profile"]].items():
        st.session_state[key] = value


def shap_figure(row: pd.Series, contributions: pd.Series):
    top = contributions[contributions.abs().sort_values().index[-8:]]
    names = []
    for col in top.index:
        value = row[col]
        text = f"{value:g}" if isinstance(value, float) else fr(value)
        names.append(f"{LABELS[col]} : {text}")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(names, top, color=[ORANGE if v > 0 else BLUE for v in top])
    ax.axvline(0, color="#1B2A2E", lw=0.8)
    ax.set_xlabel("← vers la fidélité        contribution SHAP (log-odds)        vers le départ →")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    fig.tight_layout()
    return fig


def show_prediction(X: pd.DataFrame):
    proba = float(pipeline.predict_proba(X)[0, 1])
    leaves = proba >= threshold
    with st.container(border=True):
        a, b, c = st.columns(3)
        a.metric("Prédiction", "Va partir" if leaves else "Va rester")
        b.metric("Probabilité de départ", f"{proba:.0%}".replace("%", " %"))
        c.metric("Probabilité de rester", f"{1 - proba:.0%}".replace("%", " %"))
        st.progress(proba)
        st.caption(f"Le client est signalé à partir de {threshold:.1%} de probabilité de départ "
                   "(seuil choisi sur les données de validation).".replace("%", " %").replace(".", ",", 1))
    st.subheader("Pourquoi cette prédiction ?")
    fig = shap_figure(X.iloc[0], explain(pipeline, explainer, X).iloc[0])
    st.pyplot(fig)
    plt.close(fig)
    st.caption("En orange : ce qui augmente le risque. En bleu : ce qui le réduit. "
               "Ces contributions décrivent le modèle, pas les causes réelles d'un départ.")


st.set_page_config(page_title="Attrition client", page_icon="📡", layout="wide")
pipeline, metadata, explainer = load_model()
threshold = metadata["threshold"]
options = metadata["categories"]

st.title("Ce client va-t-il partir ?")
st.write("Estimez le risque de résiliation d'un client télécom et voyez ce qui l'explique.")
tab_one, tab_csv = st.tabs(["Un client", "Fichier CSV"])

with tab_one:
    for key, value in BASE.items():
        st.session_state.setdefault(key, value)
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.selectbox("Partir d'un profil type", list(PROFILES), key="profile", on_change=load_profile)

        st.subheader("Abonnement")
        a, b = st.columns(2)
        a.selectbox(LABELS["Contract"], options["Contract"], format_func=fr, key="Contract")
        b.slider(LABELS["tenure"], 0, 72, key="tenure")
        a.number_input("Facture mensuelle ($)", 15.0, 125.0, step=5.0, key="MonthlyCharges")
        b.selectbox(LABELS["PaymentMethod"], options["PaymentMethod"], format_func=fr, key="PaymentMethod")

        st.subheader("Services")
        a, b = st.columns(2)
        a.selectbox(LABELS["InternetService"], options["InternetService"], format_func=fr, key="InternetService")
        b.selectbox(LABELS["PhoneService"], ["Yes", "No"], format_func=fr, key="PhoneService")
        has_internet = st.session_state["InternetService"] != "No"
        has_phone = st.session_state["PhoneService"] == "Yes"
        for i, col in enumerate(INTERNET_OPTIONS):
            (a, b)[i % 2].selectbox(LABELS[col], ["Yes", "No"], format_func=fr, key=col, disabled=not has_internet)
        a.selectbox(LABELS["MultipleLines"], ["Yes", "No"], format_func=fr, key="MultipleLines", disabled=not has_phone)
        b.selectbox(LABELS["PaperlessBilling"], ["Yes", "No"], format_func=fr, key="PaperlessBilling")

        st.subheader("Client")
        a, b = st.columns(2)
        for i, col in enumerate(["gender", "SeniorCitizen", "Partner", "Dependents"]):
            (a, b)[i % 2].selectbox(LABELS[col], options[col], format_func=fr, key=col)

    client = {col: st.session_state[col] for col in FEATURES if col != "TotalCharges"}
    # Le total facturé est estimé ; il reste inconnu (puis imputé) pour un client à 0 mois.
    client["TotalCharges"] = client["tenure"] * client["MonthlyCharges"] if client["tenure"] else None
    if not has_internet:
        client.update(dict.fromkeys(INTERNET_OPTIONS, "No internet service"))
    if not has_phone:
        client["MultipleLines"] = "No phone service"

    with right:
        show_prediction(clean(pd.DataFrame([client])))

with tab_csv:
    st.write("Le fichier doit avoir les mêmes colonnes que le jeu Telco. `data/exemple_clients.csv` en est un exemple.")
    uploaded = st.file_uploader("Fichier CSV", type="csv")
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
            X = clean(raw)
            if X.empty:
                raise ValueError("Le fichier ne contient aucun client.")
        except (ValueError, UnicodeDecodeError) as error:  # inclut les erreurs de lecture pandas
            st.error(f"Fichier refusé. {error}")
            st.stop()

        unknown = {c: sorted(set(X[c].dropna().astype(str)) - set(options[c])) for c in CATEGORICAL}
        unknown = {c: v for c, v in unknown.items() if v}
        if unknown:
            st.warning("Valeurs inconnues du modèle, ignorées dans le calcul : "
                       + " ; ".join(f"{c} = {', '.join(v)}" for c, v in unknown.items()))

        proba = pipeline.predict_proba(X)[:, 1]
        ids = raw["customerID"].astype(str) if "customerID" in raw else "Ligne " + (raw.index + 2).astype(str)
        table = pd.DataFrame({
            "Client": ids, "Probabilité de départ": proba,
            "Prédiction": ["Va partir" if p >= threshold else "Va rester" for p in proba],
            "Contrat": X["Contract"].map(fr), "Ancienneté (mois)": X["tenure"],
            "Facture mensuelle": X["MonthlyCharges"],
        }).sort_values("Probabilité de départ", ascending=False)

        a, b = st.columns(2)
        a.metric("Clients analysés", len(table))
        b.metric("Clients signalés à risque", int((proba >= threshold).sum()))
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "Probabilité de départ": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent")})
        st.download_button("Télécharger les prédictions", table.to_csv(index=False).encode("utf-8-sig"),
                           "predictions.csv", "text/csv")

        choice = st.selectbox("Expliquer un client", table.index, format_func=lambda i: table.loc[i, "Client"])
        show_prediction(X.loc[[choice]])
