from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return "Disease Prediction API is running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["features"]
    prediction = model.predict([np.array(data)])
    result = "Disease Detected" if prediction[0] == 0 else "No Disease"
    return jsonify({"prediction": result})

if __name__ == "__main__":
    app.run(debug=True)
