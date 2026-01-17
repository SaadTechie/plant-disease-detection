import tensorflow as tf
import numpy as np
import os
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

# 1. Configuration et Chargement
model_path = "model/plant_disease_cnn_aug_v2.keras"
model = tf.keras.models.load_model(model_path)
img_size = 224
class_labels = sorted(os.listdir("data/processed/train"))


def predict_and_show(img_path):
    # 2. Prétraitement
    img_raw = image.load_img(img_path)  # Pour l'affichage original
    img_resized = image.load_img(img_path, target_size=(img_size, img_size))

    img_array = image.img_to_array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # 3. Prédiction
    predictions = model.predict(img_array)
    class_index = np.argmax(predictions)
    label = class_labels[class_index]
    confidence = float(predictions[0][class_index])

    # 4. Affichage Graphique
    plt.figure(figsize=(8, 6))
    plt.imshow(img_raw)

    # Couleur du titre : vert si confiance > 80%, orange sinon
    color = 'green' if confidence > 0.8 else 'orange'

    plt.title(f"Résultat : {label}\nConfiance : {confidence * 100:.2f}%",
              fontsize=14, color=color)
    plt.axis('off')  # Cache les axes x et y
    plt.show()


# Test sur votre image
predict_and_show("data/processed/test/Tomato__Tomato_mosaic_virus/0f47e5f6-7271-45c8-8364-e962dedd83c9___PSU_CG 2148.JPG")