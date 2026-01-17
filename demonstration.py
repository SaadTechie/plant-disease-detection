import gradio as gr
import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing import image

# Chargement du modèle et des labels
model = tf.keras.models.load_model("model/plant_disease_cnn_aug_v2.keras")
class_labels = sorted(os.listdir("data/processed/train"))


def predict_plants(img):
    # Prétraitement de l'image venant de l'interface
    img = img.resize((224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prédiction
    predictions = model.predict(img_array)[0]

    # Création d'un dictionnaire {Nom de la maladie: Probabilité}
    # Gradio affichera automatiquement les meilleurs résultats
    return {class_labels[i]: float(predictions[i]) for i in range(len(class_labels))}


# Création de l'interface
interface = gr.Interface(
    fn=predict_plants,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="Détecteur de Maladies des Plantes",
    description="Téléchargez une photo d'une feuille pour obtenir un diagnostic instantané."
)

interface.launch()