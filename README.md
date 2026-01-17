# 🌿 Détecteur Intelligent de Maladies des Plantes

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Gradio](https://img.shields.io/badge/Interface-Gradio-green.svg)

Ce projet utilise le **Deep Learning** (réseaux de neurones convolutifs - CNN) pour identifier automatiquement les maladies des plantes à partir de photos de feuilles. Initialement basé sur l'expérience MNIST, ce modèle a été étendu pour traiter des patterns biologiques complexes sur la tomate, la pomme de terre et le poivron.

## 🚀 Fonctionnalités
- **Pipeline de données automatisé** : Téléchargement, classement et répartition (Train/Val/Test).
- **Modèle CNN robuste** : Utilisation de la Data Augmentation et du Dropout pour une précision de **94%+**.
- **Interface Utilisateur** : Application web interactive avec Gradio pour un diagnostic instantané.

## 📁 Structure du Projet
```text
├── data/               # Datasets (ignoré par git)
├── model/              # Modèles entraînés .keras (ignoré par git)
├── notebooks/          # Exploration et tests
├── scripts/
│   ├── download_data.py
│   ├── train_model.py
│   └── demonstration.py # Interface Gradio
└── README.md