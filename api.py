# Ensure you have Flask installed in the correct environment: pip install flask flask-cors

from flask import Flask, request, jsonify
from flask_cors import CORS  # Add this import
import tensorflow as tf
from tensorflow.keras.preprocessing import image # type: ignore
import numpy as np
import os

app = Flask(__name__)
CORS(app)  # Add this line to enable CORS

# Load trained model
model = tf.keras.models.load_model("real_fake_classifier_new.h5")

# Function to predict image
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

    prediction = model.predict(img_array)[0][0]
    return "Real" if prediction > 0.5 else "Fake"

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    temp_path = "temp_image.jpg"
    file.save(temp_path)

    prediction = predict_image(temp_path)
    os.remove(temp_path)

    return jsonify({"prediction": prediction})

if __name__ == '__main__':
    app.run(debug=True)
