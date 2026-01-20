import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import mlflow
import mlflow.sklearn

# --------------------------
# Charger les données
# --------------------------
train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

# Séparer features et target
X_train = train.drop("Churn", axis=1)
y_train = train["Churn"]
X_test = test.drop("Churn", axis=1)
y_test = test["Churn"]

# --------------------------
# Paramètres du modèle
# --------------------------
params = {
    "n_estimators": 100,
    "max_depth": 5,
    "random_state": 42
}

# --------------------------
# Début experiment MLflow
# --------------------------
mlflow.set_experiment("churn_prediction")

with mlflow.start_run():

    # Entraîner le modèle
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    # Prédictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]

    # Calcul des métriques
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    # Afficher métriques
    print(f"Accuracy: {acc:.4f}")
    print(f"AUC: {auc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # --------------------------
    # Logging MLflow
    # --------------------------
    mlflow.log_params(params)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("auc", auc)
    mlflow.sklearn.log_model(model, "churn_model")

    print("Model and metrics logged to MLflow!")