
from flask import Flask, render_template, request
import joblib
import numpy as np

model = joblib.load("pm25_model.pkl")
scaler = joblib.load("scaler.pkl")

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        pm10 = float(request.form["pm10"])
        o3 = float(request.form["o3"])
        no2 = float(request.form["no2"])
        so2 = float(request.form["so2"])
        co = float(request.form["co"])
        month = int(request.form["month"])
        weekday = int(request.form["weekday"])
        year = int(request.form["year"])

        features = np.array([[pm10, o3, no2, so2, co, month, weekday, year]])
        scaled_features = scaler.transform(features)
        prediction = model.predict(scaled_features)[0]
        predicted_value = round(prediction, 2)

        if predicted_value <= 50:
            category = "Good ✅"
        elif predicted_value <= 100:
            category = "Satisfactory 🟢"
        elif predicted_value <= 200:
            category = "Moderate ⚠️"
        elif predicted_value <= 300:
            category = "Poor 😷"
        elif predicted_value <= 400:
            category = "Very Poor 🔴"
        else:
            category = "Severe 🚨"

        return render_template("index.html", prediction=predicted_value, category=category)

    return render_template("index.html", prediction=None, category=None)

if __name__ == "__main__":
    app.run(debug=True)
