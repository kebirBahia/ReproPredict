# 🐄 ReproPredict : Prédiction des performances reproductives des filles

## 📋 Description du projet

**ReproPredict** est un projet de Data Science et de Machine Learning appliqué à l'élevage bovin laitier. Il vise à prédire les performances reproductives des vaches (filles) à partir du statut métabolique de leurs mères. 

Ce projet a été réalisé dans le cadre du cours **420-A62-BB** (Projet de synthèse) au Cégep de Bois-de-Boulogne, en partenariat avec **Lactanet**.

### Objectifs
- Analyser les données métaboliques et reproductives des vaches laitières.
- Identifier des profils métaboliques (clustering non supervisé).
- Prédire le nombre de services (`NS`) des filles (modélisation supervisée).
- Fournir une application web d'aide à la décision pour les éleveurs.

---

## 🏗️ Architecture du projet

Le projet est structuré en plusieurs modules :

ReproPredict/
│
├── backend/ # API et modèles
│ └── models/ # Modèle ML sauvegardé
│
├── data/ # Données brutes (Excel)
│
├── frontend/ # Application Streamlit
│ └── app.py # Interface utilisateur
│
├── ml/ # Pipeline Machine Learning
│ └── notebooks/ # Scripts d'importation, clustering, modélisation
│ ├── import_data.py
│ ├── 02_clustering.py
│ └── 03_supervised_all.py
│
├── .venv/ # Environnement virtuel Python
├── README.md # Ce fichier
└── requirements.txt # Dépendances Python


---

## 🛠️ Technologies utilisées

- **Base de données** : PostgreSQL
- **Langage** : Python 3.12
- **Librairies ML** : PyCaret 4.0, scikit-learn, pandas, numpy
- **Application web** : Streamlit
- **Visualisation** : Matplotlib, Seaborn
- **ORM** : SQLAlchemy

---

## 🚀 Installation et lancement

### Prérequis
- Python 3.12
- PostgreSQL (avec pgAdmin)
- Git

### 1. Cloner le projet

```bash
git clone https://github.com/votre_nom/ReproPredict.git
cd ReproPredict


2. Créer et activer l'environnement virtuel
bash
# Créer l'environnement
python -m venv .venv

# Activer (Windows)
.venv\Scripts\activate

# Activer (Mac/Linux)
source .venv/bin/activate
3. Installer les dépendances
bash
pip install -r requirements.txt
(Si le fichier requirements.txt n'existe pas encore, créez-le avec les librairies listées dans la section "Technologies").

4. Configurer la base de données
Ouvrez pgAdmin et créez une base de données nommée repropredict_db.

Dans les scripts Python (import_data.py, 02_clustering.py, 03_supervised_all.py, app.py), remplacez DB_PASSWORD par votre mot de passe PostgreSQL.

5. Importer les données
bash
cd ml/notebooks
python import_data.py
6. Lancer le clustering
bash
python 02_clustering.py
7. Lancer la modélisation
bash
python 03_supervised_all.py
8. Lancer l'application Streamlit
bash
cd ../../frontend
streamlit run app.py
L'application s'ouvrira automatiquement dans votre navigateur à l'adresse http://localhost:8501.

📊 Résultats et performances
Données : 131 342 lignes importées, 86 074 lignes conservées après nettoyage (suppression des BHB manquants).

Clustering : 3 profils métaboliques identifiés (K-Means, score de silhouette : 0.18).

Modélisation : Le meilleur modèle (Régression Linéaire) a un R² de 0.0055.

Note : Ce score est faible, ce qui indique que les features actuelles ne suffisent pas à prédire précisément le NS. Le modèle est un prototype et doit être amélioré avec plus de données ou d'autres variables.

⚠️ Limites et perspectives
Limites actuelles
Faible performance du modèle : Le R² est très bas (0.0055), ce qui signifie que le modèle n'explique que 0.55% de la variance.

Données manquantes : 45 268 valeurs de BHB étaient manquantes, ce qui a réduit l'échantillon.

Features limitées : Nous n'avons utilisé que 10 variables. D'autres indicateurs (MUN, ratios, etc.) pourraient améliorer le modèle.

Perspectives d'amélioration
Intégrer plus de données (MUN, ratios gras/protéine, etc.).

Tester d'autres algorithmes (XGBoost, LightGBM) avec feature engineering.

Passer d'une régression à une classification (Fertile/Infertile).

Déployer l'application sur le cloud (Heroku, Streamlit Cloud).

👥 Auteurs
KEBIR BAHIA

Abdelkader AMEUR

Cours :  Projet de synthèse
Institution : Cégep de Bois-de-Boulogne
Partenaire : Lactanet

📄 Licence
Ce projet est réalisé dans un cadre académique. Toute utilisation commerciale doit être autorisée par les auteurs et Lactanet.

