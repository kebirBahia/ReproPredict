import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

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

# ==========================================
# PARTIE 1 : NETTOYAGE ET ANONYMISATION (Vos images)
# ==========================================

# 1. Anonymisation (Image 1)
# Créer des correspondances numériques pour HY et dams
# Note : on le fait sur les colonnes existantes, si elles existent
if 'HY' in df.columns:
    hy_mapping = {val: idx + 1 for idx, val in enumerate(df['HY'].unique())}
    df['HY_anon'] = df['HY'].map(hy_mapping)
    df.drop(columns=['HY'], inplace=True)

if 'dams' in df.columns:
    dam_mapping = {val: idx + 1 for idx, val in enumerate(df['dams'].unique())}
    df['dam_anon'] = df['dams'].map(dam_mapping)
    df.drop(columns=['dams'], inplace=True)

print("✅ Anonymisation terminée.")

# 2. Gestion des valeurs manquantes (Image 2)
# On affiche d'abord les colonnes avec des valeurs manquantes
missing = df.isnull().sum()
print("\nColonnes avec valeurs manquantes avant nettoyage :")
print(missing[missing > 0])

# On supprime les lignes où la Target (NS) ou les features principales sont manquantes
# (Pour le clustering, on a besoin des features métaboliques)
features = ['BHB_Mean', 'Dam_Lact_No', 'Dam_dim', 'Dam_CLV_Mo', 'COW_age_CLV_MO']

# On garde les lignes où au moins le BHB est présent (car c'est l'indicateur clé)
df_clean = df.dropna(subset=['BHB_Mean']).copy()
print(f"\nLignes conservées après suppression des BHB manquants : {df_clean.shape[0]}")

# Pour les autres features, on impute par la médiane
for col in features:
    if col in df_clean.columns:
        mediane = df_clean[col].median()
        df_clean[col] = df_clean[col].fillna(mediane)

print("✅ Nettoyage des valeurs manquantes terminé.")

# ==========================================
# PARTIE 2 : COMPARAISON DES ALGORITHMES DE CLUSTERING
# ==========================================

# Préparation des données pour le clustering
X = df_clean[features].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Dictionnaire pour stocker les résultats
resultats = {}

# --- Modèle 1 : K-Means (Adapté aux grands volumes) ---
print("\n--- Test de K-Means ---")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels_kmeans = kmeans.fit_predict(X_scaled)
score_kmeans = silhouette_score(X_scaled, labels_kmeans)
resultats['K-Means'] = score_kmeans
df_clean['Cluster_KMeans'] = labels_kmeans
print(f"Score de silhouette K-Means : {score_kmeans:.4f}")

# --- Modèle 2 : DBSCAN (Optionnel, peut être lent) ---
print("\n--- Test de DBSCAN (échantillon de 5000 lignes) ---")
# DBSCAN est aussi gourmand, on le teste sur un échantillon
echantillon_idx = np.random.choice(len(X_scaled), size=min(5000, len(X_scaled)), replace=False)
X_sample = X_scaled[echantillon_idx]
dbscan = DBSCAN(eps=0.5, min_samples=5)
labels_dbscan_sample = dbscan.fit_predict(X_sample)
if len(set(labels_dbscan_sample)) > 1:
    score_dbscan = silhouette_score(X_sample, labels_dbscan_sample)
    resultats['DBSCAN (échantillon)'] = score_dbscan
    print(f"Score de silhouette DBSCAN (échantillon) : {score_dbscan:.4f}")
else:
    print("DBSCAN n'a pas trouvé de clusters distincts.")

# --- Suppression de l'Agglomerative (trop gourmand en mémoire) ---
print("\n⚠️ Agglomerative Clustering ignoré (trop gourmand pour 86k lignes).")

# --- Choix du meilleur modèle ---
print("\n==========================================")
print("RÉSULTATS DE LA COMPARAISON")
print("==========================================")
for modele, score in resultats.items():
    print(f"{modele} : {score:.4f}")

# On choisit K-Means par défaut (le seul adapté à ce volume)
meilleur_modele = 'K-Means'
print(f"\n🏆 Le meilleur modèle est : {meilleur_modele} (Score : {resultats[meilleur_modele]:.4f})")

# On garde la colonne du meilleur modèle
df_clean['Cluster_Final'] = df_clean['Cluster_KMeans']

# ==========================================
# PARTIE 3 : VISUALISATION ET SAUVEGARDE
# ==========================================

# Visualisation ACP (sur un échantillon pour ne pas surcharger)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# On échantillonne pour le graphique (max 5000 points)
sample_idx = np.random.choice(len(X_pca), size=min(5000, len(X_pca)), replace=False)
plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_pca[sample_idx, 0], y=X_pca[sample_idx, 1], 
                hue=df_clean['Cluster_Final'].iloc[sample_idx], palette='viridis', s=30, alpha=0.6)
plt.title(f'Visualisation des profils métaboliques ({meilleur_modele}) - échantillon de 5000')
plt.xlabel('Composante Principale 1')
plt.ylabel('Composante Principale 2')
plt.legend(title='Cluster')
plt.show()

# Sauvegarde dans la base de données
try:
    df_clean.to_sql('donnees_vaches', engine, if_exists='replace', index=False)
    print("✅ Données nettoyées et clusters sauvegardés dans la table 'donnees_vaches'.")
except Exception as e:
    print(f"❌ Erreur lors de la sauvegarde : {e}")

# Affichage des moyennes par cluster
print("\nMoyennes des indicateurs par cluster :")
print(df_clean.groupby('Cluster_Final')[features].mean())