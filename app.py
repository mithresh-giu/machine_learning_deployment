
from flask import Flask, request, jsonify
import pickle
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load trained model
MODEL_PATH = "logistic_regression_diabetes_model.pkl"

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

# Expected input columns
required_columns = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "Diabetes Prediction API is running"
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON"}), 400

        missing = [
            col for col in required_columns
            if col not in data
        ]

        if missing:
            return jsonify({
                "error": "Missing fields",
                "fields": missing
            }), 400

        input_df = pd.DataFrame(
            [[data[col] for col in required_columns]],
            columns=required_columns
        )

        numeric_columns = [
            "age", "hypertension", "heart_disease",
            "bmi", "HbA1c_level", "blood_glucose_level"
        ]

        for col in numeric_columns:
            input_df[col] = pd.to_numeric(
                input_df[col], errors="raise"
            )

        if not np.isfinite(
            input_df[numeric_columns].to_numpy(dtype=float)
        ).all():
            return jsonify({"error": "Invalid numeric values"}), 400

        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        classes = list(model.classes_)

        return jsonify({
            "diabetes_prediction": int(prediction),
            "probability_no_diabetes": float(
                probabilities[classes.index(0)]
            ),
            "probability_diabetes": float(
                probabilities[classes.index(1)]
            )
        })

    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed"}), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )
