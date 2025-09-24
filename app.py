from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib

# -------------------------------
# Load model and scaler
# -------------------------------
model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")

# -------------------------------
# Flask App
# -------------------------------
app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = {
            "age": float(request.form["age"]),
            "gender": request.form["gender"],
            "bmi": float(request.form["bmi"]),
            "daily_steps": float(request.form["daily_steps"]),
            "sleep_hours": float(request.form["sleep_hours"]),
            "water_intake_l": float(request.form["water_intake_l"]),
            "calories_consumed": float(request.form["calories_consumed"]),
            "smoker": int(request.form["smoker"]),
            "alcohol": int(request.form["alcohol"]),
            "resting_hr": float(request.form["resting_hr"]),
            "systolic_bp": float(request.form["systolic_bp"]),
            "diastolic_bp": float(request.form["diastolic_bp"]),
            "cholesterol": float(request.form["cholesterol"]),
            "family_history": int(request.form["family_history"])
        }

        # Encode gender
        data["gender"] = 0 if data["gender"].lower() == "male" else 1

        # Convert to DataFrame
        df = pd.DataFrame([data])

        # Scale features
        df_scaled = scaler.transform(df)

        # Predict
        prediction = model.predict(df_scaled)[0]
        prediction_proba = model.predict_proba(df_scaled)[0][1]

        # Prepare output
        if prediction == 1:
            result_text = f"You have diseases. Probability: {prediction_proba:.2f}"
        else:
            result_text = f"You don't have diseases. Probability: {1 - prediction_proba:.2f}"

        return render_template("index.html", result=result_text)

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)
