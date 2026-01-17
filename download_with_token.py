import os

os.environ['KAGGLE_API_TOKEN'] = 'Your apiToken'

# Créer les dossiers
os.makedirs("data/raw", exist_ok=True)
try:
    # Méthode avec kaggle library
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    # Télécharger
    api.dataset_download_files(
        'emmarex/plantdisease',
        path='data/raw',
        unzip=True,
        quiet=False
    )

except Exception as e:
    print(f"Erreur: {e}")
