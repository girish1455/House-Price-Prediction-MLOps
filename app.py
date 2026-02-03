
from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)
model = joblib.load("model.joblib")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    features = [[
        data['bedrooms'],
        data['bathrooms'],
        data['sqft_living'],
        data['floors']
    ]]
    prediction = model.predict(features)[0]
    return jsonify({"predicted_price": prediction})

if __name__ == "__main__":
    app.run(debug=True)
