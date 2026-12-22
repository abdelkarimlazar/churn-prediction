# Prédiction de l'attrition client

Projet final du cours Python Advanced AI Libraries (cas 1 : classification sur données tabulaires).
Le modèle estime la probabilité qu'un client télécom résilie son contrat. Une application Streamlit affiche la prédiction et son explication SHAP.

**Groupe :** Abdelkarim Lazar, Abderrahim Arahoui, Saad Mohamed, Aymane Marouan, Javier Alejandro

**Vidéo de démonstration :** [presentation.mp4](presentation.mp4)

## Installation

Python 3.12 ou plus récent est nécessaire (projet testé avec Python 3.13).

```bash
git clone https://github.com/abdelkarimlazar/churn-prediction.git
cd churn-prediction
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Lancer l'application

```bash
streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501. Elle charge le modèle sauvegardé, sans réentraînement.

- **Un client** : remplissez le formulaire ou partez d'un profil type.
- **Fichier CSV** : déposez un fichier, par exemple `data/exemple_clients.csv`.

## Réentraîner le modèle (facultatif)

```bash
jupyter notebook notebooks/churn_model.ipynb
```

Exécutez toutes les cellules. Le notebook recrée les fichiers de `models/` et les figures de `reports/`.

## Résultats sur l'ensemble de test (1 409 clients)

| Accuracy | Précision | Rappel | F1 | ROC AUC |
|---|---|---|---|---|
| 0,784 | 0,574 | 0,722 | 0,640 | 0,845 |

Modèle : gradient boosting (scikit-learn), seuil de décision de 0,356 choisi sur la validation.

## Contenu du dépôt

| Chemin | Rôle |
|---|---|
| `app.py` | Application Streamlit |
| `churn_utils.py` | Nettoyage et calculs SHAP, partagés par le notebook et l'application |
| `notebooks/churn_model.ipynb` | Exploration, entraînement, évaluation, SHAP, export ONNX |
| `models/churn_pipeline.joblib` | Pipeline entraîné (prétraitement et modèle) |
| `models/churn_pipeline.onnx` | Version ONNX (bonus) |
| `models/metadata.json` | Seuil de décision et catégories connues |
| `data/` | Jeu de données et exemple de CSV |
| `reports/` | Figures, captures et métriques |
| `report.pdf`, `presentation.pptx`, `presentation.mp4` | Rapport, présentation et vidéo de démonstration |

## Données

*Telco Customer Churn*, jeu d'exemple publié par IBM : [GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d) et [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
