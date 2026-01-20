import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

# Créer dossier processed si inexistant
os.makedirs("data/processed", exist_ok=True)

# Charger le dataset
data = pd.read_csv("data/raw/churn.csv")

# Nettoyage de base
data = data.drop(columns=["customerID"])  # si présent
data = data.dropna()  # supprimer les lignes avec valeurs manquantes

# Encodage des variables catégorielles
le = LabelEncoder()
for col in data.select_dtypes(include="object").columns:
    data[col] = le.fit_transform(data[col])

# Séparation train/test
train, test = train_test_split(data, test_size=0.2, random_state=42)

# Normalisation des colonnes numériques
scaler = StandardScaler()
num_cols = train.select_dtypes(include="float64").columns
train[num_cols] = scaler.fit_transform(train[num_cols])
test[num_cols] = scaler.transform(test[num_cols])

# Sauvegarder les fichiers traités
train.to_csv("data/processed/train.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

print("Data preprocessing complete. Train/test CSV saved in data/processed/")
