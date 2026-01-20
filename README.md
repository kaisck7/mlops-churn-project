# Churn Prediction Project

## 1. Présentation du projet
Ce projet a pour objectif de prédire la résiliation (churn) des clients d'une entreprise de télécommunications à partir de données tabulaires.  
Il suit la méthodologie **CRISP-DM** et intègre **DVC** pour la gestion des données, ainsi que **MLflow** pour le suivi des modèles et leur déploiement via une API FastAPI.

---

## 2. Structure du projet

mlops-churn-project/
│
├── data/
│   ├── raw/                # Données brutes
│   └── processed/          # Données prétraitées
│
├── src/
│   ├── features/
│   │   └── preprocess.py   # Prétraitement des features
│   └── models/
│       └── train.py        # Entraînement du modèle
│
├── api/
│   └── main.py             # API FastAPI pour la prédiction
│
├── requirements.txt        # Dépendances Python
├── dvc.yaml                # Pipelines DVC
├── README.md               # Ce fichier
└── .gitignore

---

## 3. Installation

1. Cloner le projet :
```bash
git clone <URL_DU_PROJET>
cd mlops-churn-project

	2.	Créer un environnement virtuel et l’activer :

python3 -m venv venv
source venv/bin/activate

	3.	Installer les dépendances :

pip install -r requirements.txt

	4.	Installer DVC et MLflow si nécessaire :

brew install dvc
pip install mlflow


⸻

4. Gestion des données avec DVC
	1.	Initialiser DVC :

dvc init
git add .dvc .gitignore
git commit -m "Initialisation de DVC"

	2.	Ajouter les données au suivi DVC :

dvc add data/raw/churn.csv
git add data/raw/churn.csv.dvc
git commit -m "Ajout du dataset brut"

	3.	Exécuter le pipeline DVC :

dvc repro


⸻

5. Entraînement du modèle

Le modèle est entraîné via src/models/train.py.
Les métriques et le modèle sont automatiquement loggés dans MLflow pour permettre un suivi précis et reproductible.

⸻

6. MLflow
	1.	Lancer l’interface MLflow :

mlflow ui

Accès par défaut : http://127.0.0.1:5000
	2.	Vérifier le modèle dans Model Registry (churn_model) et définir la version souhaitée comme Production.

⸻

7. API FastAPI
	1.	Lancer l’API :

uvicorn api.main:app --reload

	2.	Vérifier le endpoint racine :

curl http://127.0.0.1:8000/

Exemple de réponse :

{"message":"Churn Prediction API is running!"}

	3.	Tester la prédiction :

curl -X POST "http://127.0.0.1:8000/predict" \
-H "Content-Type: application/json" \
-d '{
  "gender": 1,
  "SeniorCitizen": 0,
  "Partner": 1,
  "Dependents": 0,
  "tenure": 12,
  "PhoneService": 1,
  "MultipleLines": 0,
  "InternetService": 1,
  "OnlineSecurity": 0,
  "OnlineBackup": 1,
  "DeviceProtection": 0,
  "TechSupport": 0,
  "StreamingTV": 1,
  "StreamingMovies": 0,
  "Contract": 1,
  "PaperlessBilling": 1,
  "PaymentMethod": 2,
  "MonthlyCharges": 70.5,
  "TotalCharges": 845.0
}'

Exemple de réponse :

{
  "prediction": 0,
  "probability": 0.38
}


⸻

8. Méthodologie CRISP-DM
	1.	Business Understanding : Identifier le problème de churn.
	2.	Data Understanding : Explorer et analyser les données clients.
	3.	Data Preparation : Nettoyer et transformer les données, créer les features (src/features/preprocess.py).
	4.	Modeling : Entraîner les modèles ML et les loggés dans MLflow (src/models/train.py).
	5.	Evaluation : Évaluer les performances du modèle (accuracy, AUC, rapport de classification).
	6.	Deployment : Déployer le modèle via FastAPI et suivre les versions via MLflow.

⸻

9. Notes importantes
	•	Vérifiez que la version du modèle est bien en Production dans MLflow.
	•	Respectez l’ordre des étapes DVC et MLflow pour obtenir des résultats reproductibles.
	•	Les métriques et modèles sont versionnés pour assurer la traçabilité et la fiabilité.
