# --- 1. Configuration ---
import os
os.environ["JOBLIB_TEMP_FOLDER"] = "C:/temp_joblib"
os.makedirs("C:/temp_joblib", exist_ok=True)

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from pycaret.regression import RegressionExperiment
import joblib

# --- 2. Connexion à la base de données ---
DB_USER = 'postgres'
DB_PASSWORD = 'VOTRE_MOT_DE_PASSE'  # <--- A REMPLACER
DB_HOST = 'localhost'
DB_PORT = '5432'
DB_NAME = 'repropredict_db'

engine = create_engine(f'postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}')
print("✅ Connexion réussie.")

# --- 3. Extraction des données ---
requete = "SELECT * FROM donnees_vaches;"
df = pd.read_sql(requete, engine)
print(f"Données extraites : {df.shape[0]} lignes.")

# --- 4. Préparation ---
target = 'NS'
colonnes_a_exclure = [target, 'dams', 'HY_anon', 'dam_anon', 'Calf_sex', 'Cluster_KMeans', 'Cluster_DBSCAN', 'Cluster_Agglo']
features = [col for col in df.columns if col not in colonnes_a_exclure]

df_ml = df.dropna(subset=[target]).copy()
df_ml = df_ml[features + [target]]

for col in features:
    if df_ml[col].isnull().sum() > 0:
        df_ml[col] = df_ml[col].fillna(df_ml[col].median())

# --- ÉCHANTILLONNAGE À 30 000 LIGNES ---
if len(df_ml) > 30000:
    df_ml = df_ml.sample(n=30000, random_state=42)
    print(f"✅ Échantillonnage effectué : {df_ml.shape[0]} lignes conservées.")
else:
    print(f"✅ Données conservées : {df_ml.shape[0]} lignes (moins de 30 000).")

print(f"Données prêtes : {df_ml.shape[0]} lignes, {df_ml.shape[1]} colonnes.")

# --- 5. PyCaret 4.0 AVEC n_jobs=1 ---
print("\n--- Initialisation de PyCaret 4.0 (mode séquentiel) ---")
exp = RegressionExperiment(target=target, session_id=123, n_jobs=1)
exp.fit(df_ml)

print("\n--- Comparaison de tous les modèles ---")
result = exp.compare_models(sort='R2')

# --- 6. SAUVEGARDE IMMÉDIATE DU LEADERBOARD ---
print("\n==========================================")
print("SAUVEGARDE DU LEADERBOARD")
print("==========================================")

try:
    leaderboard_df = result.leaderboard
    leaderboard_df.to_csv('leaderboard_results.csv', index=False)
    print("✅ Fichier 'leaderboard_results.csv' créé avec succès.")
    print("\n--- Aperçu des 20 premiers modèles ---")
    print(leaderboard_df.head(20).to_string())
except Exception as e:
    print(f"❌ Erreur lors de la sauvegarde : {e}")

# --- 7. Meilleur modèle et sauvegarde ---
best_model = result.best
print(f"\n🏆 Le meilleur modèle est : {best_model}")

try:
    exp.save_model(best_model, '../../backend/models/modele_reproduction_final')
    print("✅ Modèle sauvegardé dans backend/models/")
except Exception as e:
    print(f"❌ Erreur lors de la sauvegarde du modèle : {e}")