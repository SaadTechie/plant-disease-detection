import os
import random
import shutil

# Chemins
source_dir = "data/raw/PlantVillage"
target_dir = "data/processed"

# Vérifier que le dossier source existe
if not os.path.exists(source_dir):
    print(f"Dossier source non trouvé : {source_dir}")
    exit()

# Pour chaque classe dans le dossier source
for class_name in os.listdir(source_dir):
    class_path = os.path.join(source_dir, class_name)

    # Vérifier que c'est un dossier
    if not os.path.isdir(class_path):
        continue

    print(f"\nTraitement de : {class_name}")

    # Lister les images
    images = [f for f in os.listdir(class_path)
              if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

    if not images:
        print(f"  Aucune image trouvée")
        continue

    print(f"  {len(images)} images trouvées")

    # Mélanger
    random.shuffle(images)

    # Calculer les tailles
    total = len(images)
    train_end = int(total * 0.8)
    val_end = train_end + int(total * 0.1)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    print(f"  Train: {len(train_images)}, Val: {len(val_images)}, Test: {len(test_images)}")

    # Créer les dossiers de destination
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(target_dir, split, class_name), exist_ok=True)

    # Déplacer les images
    for img in train_images:
        shutil.move(
            os.path.join(class_path, img),
            os.path.join(target_dir, "train", class_name, img)
        )

    for img in val_images:
        shutil.move(
            os.path.join(class_path, img),
            os.path.join(target_dir, "val", class_name, img)
        )

    for img in test_images:
        shutil.move(
            os.path.join(class_path, img),
            os.path.join(target_dir, "test", class_name, img)
        )

    print(f"  Terminé")

print(f"\n Toutes les images ont été réparties avec succès !")