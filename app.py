import tensorflow as tf
from tensorflow.keras.preprocessing import image # type: ignore
import numpy as np
import streamlit as st  # Import Streamlit

# Load trained model
@st.cache_resource  # Cache the model to avoid reloading it multiple times
def load_model():
    return tf.keras.models.load_model("real_fake_classifier_new.h5")

model = load_model()

# Function to predict image
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

    prediction = model.predict(img_array)[0][0]
    return "Real" if prediction > 0.5 else "Fake"
