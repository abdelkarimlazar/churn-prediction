"""Fonctions partagées par le notebook et l'application."""
import numpy as np
import pandas as pd
import shap

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Churn"

LABELS = {
    "tenure": "Ancienneté (mois)", "MonthlyCharges": "Facture mensuelle",
    "TotalCharges": "Total facturé", "gender": "Genre",
    "SeniorCitizen": "Senior", "Partner": "En couple",
    "Dependents": "Personnes à charge", "PhoneService": "Téléphone",
    "MultipleLines": "Lignes multiples", "InternetService": "Internet",
    "OnlineSecurity": "Sécurité en ligne", "OnlineBackup": "Sauvegarde en ligne",
    "DeviceProtection": "Protection des appareils", "TechSupport": "Support technique",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming films",
    "Contract": "Contrat", "PaperlessBilling": "Facture électronique",
    "PaymentMethod": "Moyen de paiement",
}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Vérifie les colonnes et corrige les types. Ne calcule aucune statistique :
    l'imputation est apprise dans le Pipeline, sur l'entraînement seulement."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError("Colonnes manquantes : " + ", ".join(missing))
    out = df[FEATURES].copy()
    for col in NUMERIC:
        # TotalCharges contient des chaînes vides : elles deviennent NaN
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    senior = {"0": "No", "1": "Yes", "0.0": "No", "1.0": "Yes"}
    out["SeniorCitizen"] = out["SeniorCitizen"].astype(str).replace(senior)
    for col in CATEGORICAL:
        values = out[col].astype(object)
        out[col] = values.where(values.notna(), np.nan)
    return out


def dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def make_explainer(pipeline) -> shap.TreeExplainer:
    """Explainer SHAP pour le modèle d'arbres placé à la fin du pipeline."""
    return shap.TreeExplainer(pipeline.named_steps["model"])


def explain(pipeline, explainer, X: pd.DataFrame) -> pd.DataFrame:
    """Contributions SHAP (en log-odds), regroupées par variable d'origine.
    Les colonnes one-hot d'une même variable sont additionnées."""
    prep = pipeline.named_steps["prep"]
    values = np.asarray(explainer.shap_values(dense(prep.transform(X))))
    origin = []
    for name in prep.get_feature_names_out():
        name = name.split("__", 1)[1]
        origin.append(name if name in NUMERIC else name.split("_", 1)[0])
    return pd.DataFrame(values, columns=origin, index=X.index).T.groupby(level=0).sum().T[FEATURES]
