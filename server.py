from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # This will enable CORS for all routes

@app.route('/predict', methods=['POST'])
def predict():
    # Your prediction logic here
    return jsonify({'prediction': 'some_prediction'})

if __name__ == '__main__':
    app.run(debug=True)