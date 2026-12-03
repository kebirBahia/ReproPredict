import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sqlalchemy import create_engine
import os

# --- Configuration de la page ---
st.set_page_config(page_title="ReproPredict", page_icon="🐄", layout="wide")

# --- Connexion à la base de données ---
@st.cache_resource
def get_engine():
    DB_USER = 'postgres'
    DB_PASSWORD = 'VOTRE_MOT_DE_PASSE'  # <--- A REMPLACER
    DB_HOST = 'localhost'
    DB_PORT = '5432'
    DB_NAME = 'repropredict_db'
    return create_engine(f'postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}')

engine = get_engine()

# --- Chargement du modèle ---
@st.cache_resource
def load_model():
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, '..', 'backend', 'models', 'modele_reproduction_final.pkl')
        model_path = os.path.normpath(model_path)
        
        if os.path.exists(model_path):
            return joblib.load(model_path)
        else:
            st.error(f"Modèle non trouvé au chemin : {model_path}")
            return None
    except Exception as e:
        st.error(f"Erreur de chargement du modèle : {e}")
        return None

# --- APPEL DE LA FONCTION ---
model = load_model()

# --- Interface Utilisateur ---
st.title("🐄 ReproPredict")
st.markdown("### Prédiction des performances reproductives des filles")
st.markdown("---")

st.sidebar.header("Paramètres d'entrée")

# Formulaire de saisie
with st.sidebar.form("prediction_form"):
    st.write("Caractéristiques de la mère :")
    bhb = st.number_input("BHB Moyen (mmol/L)", min_value=0.0, max_value=2.0, value=0.12, step=0.01)
    lact_no = st.number_input("Numéro de lactation", min_value=1, max_value=10, value=1)
    dam_dim = st.number_input("Dimension (Dam_dim)", min_value=0, max_value=100, value=20)
    dam_clv = st.number_input("Mois de vêlage (Dam_CLV_Mo)", min_value=0, max_value=12, value=6)
    age = st.number_input("Âge au vêlage (mois)", min_value=20, max_value=40, value=25)
    
    # Champ pour le cluster métabolique
    cluster = st.selectbox(
        "Profil Métabolique de la mère (Cluster)",
        options=[0, 1, 2],
        format_func=lambda x: {0: "Standard (BHB bas)", 1: "Grand troupeau (BHB bas)", 2: "Multipare (BHB élevé)"}[x]
    )
    
    st.write("Caractéristiques de la fille :")
    cow_clv = st.number_input("Mois de vêlage (COW_CLV_MO)", min_value=0, max_value=12, value=6)
    cow_age = st.number_input("Âge au vêlage (COW_age_CLV_MO)", min_value=20, max_value=40, value=25)
    
    submit = st.form_submit_button("Prédire")

# --- Prédiction ---
if submit:
    if model is None:
        st.error("Le modèle n'est pas disponible. Veuillez d'abord l'entraîner (Étape 3).")
    else:
        # Préparer les données d'entrée (dans le même ordre que l'entraînement)
        input_data = pd.DataFrame({
            'BHB_Mean': [bhb],
            'Dam_Lact_No': [lact_no],
            'Dam_dim': [dam_dim],
            'Dam_CLV_Mo': [dam_clv],
            'COW_age_CLV_MO': [age],
            'COW_CLV_MO': [cow_clv],
            'dam_YOB': [2008],
            'DAM_HY_DEV': [0.0],
            'Cluster_Final': [cluster]
        })
        
        # Faire la prédiction
        try:
            prediction = model.predict(input_data)[0]
            st.success(f"### Nombre de services prédit : **{prediction:.1f}**")
            st.info("⚠️ **Note importante** : Cette prédiction est basée sur un modèle prototype entraîné sur un échantillon de 30 000 lignes. Les performances sont limitées (R²=0.0055) et doivent être interprétées avec prudence. Le modèle est un outil d'aide à la décision, pas une garantie de résultat.")
        except Exception as e:
            st.error(f"Erreur lors de la prédiction : {e}")

# --- Visualisation des données ---
st.markdown("---")
st.markdown("### Aperçu des données de la base")

try:
    df = pd.read_sql("SELECT * FROM donnees_vaches LIMIT 100;", engine)
    st.dataframe(df)
except Exception as e:
    st.warning(f"Impossible de charger les données : {e}")

# --- Pied de page ---
st.markdown("---")
st.markdown("*Projet ReproPredict - Prototype - Lactanet & Cégep de Bois-de-Boulogne*")