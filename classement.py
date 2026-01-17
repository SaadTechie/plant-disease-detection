import os

# Liste des classes (selon votre structure)
classes = [
    "Pepper_bell__Bacterial_spot",
    "Pepper_bell__healthy",
    "Potato__Early_blight",
    "Potato__healthy",
    "Potato__Late_blight",
    "Tomato_Target_Spot",
    "Tomato_Tomato_mosaic_virus",
    "Tomato_Tomato.YellowLeaf_Curl_Virus",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite"
]

# Les splits (train, val, test)
splits = ["train", "val", "test"]

# Créer tous les dossiers
for split in splits:
    for class_name in classes:
        os.makedirs(f"data/processed/{split}/{class_name}", exist_ok=True)