import pandas as pd
import numpy as np
import warnings
import os
import glob
import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')

# ==========================================
# 1. CHARGEMENT DU MODÈLE ET DES DONNÉES
# ==========================================
print("⏳ Chargement des données et du modèle...")

# Trouver le modèle sauvegardé automatiquement
model_files = glob.glob('models/best_model_*.joblib')
if not model_files:
    print("❌ Aucun modèle trouvé dans le dossier models/. Lance d'abord train_model.py")
    exit()
model_path = model_files[0]
print(f"✅ Modèle chargé : {model_path}")
best_pipeline = joblib.load(model_path)

# Recharger les données (même nettoyage que train_model.py)
df = pd.read_excel("data/df_1000.xlsx")
df = df.replace('.', np.nan)
cols_to_numeric = ['BHB_Mean', 'MUN_Mean', 'Fat_lac_ratio', 'Fat_prot_ratio', 
                   'BWT40', 'DAM_HY_DEV', 'COW_CLV_MO', 'Dam_CLV_Mo', 'NS']
for col in cols_to_numeric:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=['NS'])

# On recrée X (les features) exactement comme à l'entraînement
# ⚠️ Assure-toi d'inclure le Cluster_Metabolique si tu l'as utilisé
X = df.drop(columns=['NS', 'dams', 'Calf_sex', 'Dam_Lact_No'])
y = df['NS']

# On prend un échantillon de 1000 vaches pour que SHAP calcule vite
X_sample = X.sample(min(1000, len(X)), random_state=42)

# ==========================================
# 2. PRÉPARATION POUR SHAP
# ==========================================
# On doit extraire le préprocesseur et le modèle du pipeline pour SHAP
preprocessor = best_pipeline.named_steps['preprocessor']
model = best_pipeline.named_steps['model']

# Transformation des données
X_transformed = preprocessor.transform(X_sample)

# Récupération des noms de colonnes après transformation (OneHotEncoder crée plein de colonnes)
feature_names = preprocessor.get_feature_names_out()

# Conversion en DataFrame pour que SHAP affiche les bons noms
X_transformed_df = pd.DataFrame(X_transformed, columns=feature_names, index=X_sample.index)

# ==========================================
# 3. CALCUL ET VISUALISATION AVEC SHAP
# ==========================================
print("\n🔍 Calcul des valeurs SHAP (cela peut prendre 1 minute)...")

# On utilise TreeExplainer car tes modèles (Random Forest, XGBoost) sont basés sur des arbres
if 'RandomForest' in model_path or 'XGBoost' in model_path or 'LightGBM' in model_path:
    explainer = shap.TreeExplainer(model)
else:
    # Pour la Régression Linéaire ou SVM, on utilise KernelExplainer (plus lent)
    explainer = shap.KernelExplainer(model.predict, X_transformed_df)

shap_values = explainer.shap_values(X_transformed_df)

# --- Graphique 1 : Importance globale des variables ---
print("📊 Génération du graphique d'importance globale...")
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_transformed_df, show=False)
plt.title("Impact des facteurs métaboliques de la mère sur le NS de la fille")
plt.tight_layout()
plt.savefig("models/shap_summary_plot.png")
print("✅ Graphique sauvegardé : models/shap_summary_plot.png")

# --- Graphique 2 : Explication d'une vache en particulier ---
print("\n🕵️ Explication d'une prédiction individuelle (Vache n°1 du sample)...")
plt.figure(figsize=(10, 6))
shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                     base_values=explainer.expected_value, 
                                     data=X_transformed_df.iloc[0], 
                                     feature_names=X_transformed_df.columns.tolist()), show=False)
plt.title("Pourquoi cette vache a-t-elle ce score de NS ?")
plt.tight_layout()
plt.savefig("models/shap_waterfall_plot.png")
print("✅ Graphique individuel sauvegardé : models/shap_waterfall_plot.png")

print("\n🎉 Terminé ! Ouvre les images générées dans le dossier models/ pour voir les résultats.")