import pandas as pd
import numpy as np
import warnings
import os
import time
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import joblib

warnings.filterwarnings('ignore')

# ==========================================
# 1. CHARGEMENT ET NETTOYAGE
# ==========================================
print("⏳ Chargement des données...")
FILE_PATH = r"D:\Wahiba_Espace\cegep bois de boulogne\stage\Stage Final\Stage_KB\ReproPredict\data\df_1000.xlsx"

if not os.path.exists(FILE_PATH):
    print(f"❌ ERREUR : Le fichier {FILE_PATH} est introuvable.")
    exit()

df = pd.read_excel(FILE_PATH)
df = df.replace('.', np.nan)

cols_to_numeric = ['BHB_Mean', 'MUN_Mean', 'Fat_lac_ratio', 'Fat_prot_ratio', 
                   'BWT40', 'DAM_HY_DEV', 'COW_CLV_MO', 'Dam_CLV_Mo', 'NS']
for col in cols_to_numeric:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Supprimer les lignes sans cible (NS)
df = df.dropna(subset=['NS'])
print(f"✅ Données chargées : {len(df)} lignes avec un NS connu.")

# ==========================================
# 2. CLUSTERING (Non Supervisé) - COMPARAISON
# ==========================================
print("\n🔍 Étape 1 : Comparaison des algorithmes de Clustering")

metabolic_cols = ['BHB_Mean', 'MUN_Mean', 'Fat_lac_ratio', 'Fat_prot_ratio', 'DAM_HY_DEV']
df_meta = df.dropna(subset=metabolic_cols, how='all').copy()

if len(df_meta) > 0:
    imputer = SimpleImputer(strategy='median')
    X_meta = imputer.fit_transform(df_meta[metabolic_cols])
    scaler = StandardScaler()
    X_meta_scaled = scaler.fit_transform(X_meta)

    # Initialisation des modèles
    clustering_models = {
        "K-Means": KMeans(n_clusters=3, random_state=42, n_init=10),
        "Agglomerative (Hiérarchique)": AgglomerativeClustering(n_clusters=3),
        "DBSCAN": DBSCAN(eps=1.5, min_samples=5)
    }

    best_silhouette = -1
    best_cluster_name = ""
    best_cluster_labels = None

    for name, model in clustering_models.items():
        print(f" -> Test de {name}...")
        try:
            labels = model.fit_predict(X_meta_scaled)
            # Le score de Silhouette évalue la qualité du clustering (proche de 1 = parfait)
            if len(set(labels)) > 1: # Il faut au moins 2 clusters
                score = silhouette_score(X_meta_scaled, labels)
                print(f"    Score Silhouette : {score:.3f}")
                if score > best_silhouette:
                    best_silhouette = score
                    best_cluster_name = name
                    best_cluster_labels = labels
            else:
                print("    ⚠️ DBSCAN n'a trouvé qu'un seul cluster (bruit). Ignoré.")
        except Exception as e:
            print(f"    ❌ Erreur avec {name} : {e}")

    print(f"🏆 Meilleur Clustering : {best_cluster_name} (Silhouette: {best_silhouette:.3f})")
    
    # Ajout des meilleurs clusters au dataset
    df_meta['Cluster_Metabolique'] = best_cluster_labels
    df = df.merge(df_meta[['dams', 'Cluster_Metabolique']], on='dams', how='left')
    df['Cluster_Metabolique'] = df['Cluster_Metabolique'].fillna(-1) 
else:
    print("⚠️ Pas assez de données pour le clustering.")
    df['Cluster_Metabolique'] = -1

# ==========================================
# 3. PRÉPARATION DU SUPERVISÉ
# ==========================================
print("\n🧠 Étape 2 : Préparation du modèle supervisé")

X = df.drop(columns=['NS', 'dams', 'Calf_sex', 'Dam_Lact_No'])
y = df['NS']
groups = df['HY']

cat_cols = ['HY', 'Dam_dim_3cat']
num_cols = [col for col in X.columns if col not in cat_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])

# ==========================================
# 4. SUPERVISÉ (Régression) - COMPARAISON
# ==========================================
print("\n⚙️ Étape 3 : Comparaison des algorithmes de Régression (Prédiction du NS)")

# Dictionnaire des modèles à tester
models = {
    "Régression Linéaire": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=100, random_state=42, objective='reg:squarederror'),
    "LightGBM": LGBMRegressor(n_estimators=100, random_state=42, verbose=-1),
    "SVM (SVR)": SVR(kernel='rbf')
}

# On va stocker les résultats
results = []
cv = GroupKFold(n_splits=5)

for name, model in models.items():
    print(f"\n⏳ Entraînement de {name} (5-fold CV)...")
    start_time = time.time()
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    
    # Validation croisée
    scores = cross_validate(pipeline, X, y, cv=cv, groups=groups, 
                            scoring=('neg_mean_absolute_error', 'neg_mean_squared_error', 'r2'),
                            n_jobs=-1)
    
    # Calcul des métriques moyennes
    mae = -scores['test_neg_mean_absolute_error'].mean()
    rmse = np.sqrt(-scores['test_neg_mean_squared_error'].mean())
    r2 = scores['test_r2'].mean()
    
    # Sauvegarde pour comparaison
    results.append({
        "Modèle": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Temps (s)": time.time() - start_time
    })
    
    print(f" ✅ {name} : MAE = {mae:.3f} | RMSE = {rmse:.3f} | R² = {r2:.3f}")

# ==========================================
# 5. TABLEAU COMPARATIF ET SAUVEGARDE
# ==========================================
print("\n" + "="*50)
print("📊 RÉSULTATS FINAUX")
print("="*50)

# Création d'un DataFrame pour afficher le classement
df_results = pd.DataFrame(results).sort_values(by="MAE").reset_index(drop=True)
print(df_results.to_string())

# Le gagnant est celui qui a le plus petit MAE
best_model_name = df_results.iloc[0]["Modèle"]
print(f"\n🏆 LE MEILLEUR MODÈLE EST : {best_model_name}")

# On ré-entraîne le gagnant sur TOUTES les données
print(f"💾 Entraînement final de {best_model_name} sur toutes les données...")
best_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', models[best_model_name])
])
best_pipeline.fit(X, y)

# Création du dossier models s'il n'existe pas
os.makedirs("models", exist_ok=True)
joblib.dump(best_pipeline, f'models/best_model_{best_model_name.replace(" ", "_")}.joblib')
print(f"✅ Modèle sauvegardé sous : models/best_model_{best_model_name.replace(' ', '_')}.joblib")