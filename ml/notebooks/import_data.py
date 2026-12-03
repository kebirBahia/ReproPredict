import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import os

# --- 1. Paramètres de connexion ---
# J'utilise le nom de votre base de données vu sur la capture : repropredict_db
DB_USER = 'postgres'
DB_PASSWORD = 'VOTRE_MOT_DE_PASSE'  # <--- REMPLACEZ CECI PAR VOTRE MOT DE PASSE POSTGRES
DB_HOST = 'localhost'
DB_PORT = '5432'
DB_NAME = 'repropredict_db' 

# Création du moteur de connexion
try:
    engine = create_engine(f'postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}')
    print("✅ Connexion à la base de données réussie.")
except Exception as e:
    print(f"❌ Erreur de connexion : {e}")
    exit()

# --- 2. Chargement et nettoyage des données ---
# Le chemin dépend de l'endroit où vous exécutez le script. 
# Si le script est dans ml/notebooks/, le chemin est '../../data/df_1000.xlsx'
# Si vous êtes à la racine, c'est 'data/df_1000.xlsx'
chemin_fichier = r"D:\Wahiba_Espace\cegep bois de boulogne\stage\Stage Final\Stage_KB\ReproPredict\ml\notebooks\all_data.xlsx"

print(f"Chargement du fichier : {chemin_fichier}...")
try:
    df = pd.read_excel(chemin_fichier)
    print(f"Fichier chargé. {df.shape[0]} lignes et {df.shape[1]} colonnes.")
except Exception as e:
    print(f"❌ Erreur lors de la lecture du fichier Excel : {e}")
    exit()

# Remplacer les points par des NaN
df = df.replace('.', np.nan)

# Convertir les colonnes en numérique (sauf Calf_sex qui est du texte)
for col in df.columns:
    if col != 'Calf_sex':
        df[col] = pd.to_numeric(df[col], errors='coerce')

# --- 3. Importation dans la base de données ---
# On nomme la table 'donnees_vaches'
nom_table = 'donnees_vaches'

print(f"Importation des données dans la table '{nom_table}'...")
try:
    # if_exists='replace' va écraser la table si elle existe déjà
    df.to_sql(nom_table, engine, if_exists='replace', index=False)
    print(f"✅ Données importées avec succès dans la table '{nom_table}' !")
except Exception as e:
    print(f"❌ Erreur lors de l'importation : {e}")

# --- 4. Vérification ---
print("\n--- Vérification dans la base de données ---")
requete = f"SELECT * FROM {nom_table} LIMIT 5;"
df_verif = pd.read_sql(requete, engine)
print(df_verif)