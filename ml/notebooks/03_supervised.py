import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# --- 1. Connexion à la base de données ---
DB_USER = 'postgres'
DB_PASSWORD = 'VOTRE_MOT_DE_PASSE' # <--- A REMPLACER
DB_HOST = 'localhost'
DB_PORT = '5432'
DB_NAME = 'repropredict_db'

engine = create_engine(f'postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}')
print("✅ Connexion réussie.")

# --- 2. Extraction des données ---
requete = "SELECT * FROM donnees_vaches;"
df = pd.read_sql(requete, engine)
print(f"Données extraites : {df.shape[0]} lignes.")

# --- 3. Préparation des données ---
# La Target est 'NS' (Nombre de Services)
# Les features sont les colonnes qui décrivent la mère et la fille
# On exclut les identifiants (dams, HY_anon, dam_anon) et la Target
target = 'NS'

# Liste des features (on garde tout sauf la target et les IDs)
colonnes_a_exclure = [target, 'dams', 'HY_anon', 'dam_anon', 'Calf_sex', 'Cluster_KMeans', 'Cluster_DBSCAN', 'Cluster_Agglo']
features = [col for col in df.columns if col not in colonnes_a_exclure]

X = df[features].copy()
y = df[target].copy()

# Gestion des valeurs manquantes dans X (imputation par la médiane)
for col in X.columns:
    if X[col].isnull().sum() > 0:
        X[col] = X[col].fillna(X[col].median())

# Gestion des valeurs manquantes dans y (suppression des lignes sans target)
mask = y.notnull()
X = X[mask]
y = y[mask]

print(f"Données après nettoyage : {X.shape[0]} lignes, {X.shape[1]} features.")
print(f"Target 'NS' : {y.shape[0]} valeurs.")

# --- 4. Séparation Train / Test ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 5. Modélisation ---
print("\n--- Entraînement des modèles ---")

# Modèle 1 : Régression Linéaire
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)
print(f"Régression Linéaire - RMSE: {rmse_lr:.2f}, R2: {r2_lr:.2f}")

# Modèle 2 : Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)
print(f"Random Forest - RMSE: {rmse_rf:.2f}, R2: {r2_rf:.2f}")

# --- 6. Choix du meilleur modèle ---
if r2_rf > r2_lr:
    meilleur_modele = rf
    nom_modele = "Random Forest"
    score = r2_rf
else:
    meilleur_modele = lr
    nom_modele = "Régression Linéaire"
    score = r2_lr

print(f"\n🏆 Le meilleur modèle est : {nom_modele} (R2 : {score:.2f})")

# --- 7. Sauvegarde du modèle ---
joblib.dump(meilleur_modele, '../../backend/models/modele_reproduction.pkl')
print("✅ Modèle sauvegardé dans backend/models/modele_reproduction.pkl")