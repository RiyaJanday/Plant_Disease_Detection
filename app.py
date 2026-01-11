import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import os


model = tf.keras.models.load_model("model/plant_disease_model.h5")
class_names = sorted(os.listdir("dataset/train"))

st.title("Plant Disease Detector")
st.write("Upload an image of a plant leaf to detect disease.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Leaf Image", use_container_width=True)

    img = image.resize((150, 150))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    pred_label = class_names[np.argmax(prediction)]

    st.success(f"Prediction: **{pred_label}**")