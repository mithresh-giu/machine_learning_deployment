
# ==========================================
# DIABETES PREDICTION USING LOGISTIC REGRESSION
# COMPLETE ML + FLASK API
# ==========================================

# 1. Import libraries
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from flask import Flask, request, jsonify
import threading

# 2. Load dataset
df = pd.read_csv('/content/diabetes_prediction_dataset.csv')

print("Dataset Loaded Successfully!")
print(df.head())
print("\nDataset Information:")
print(df.info())

# 3. Remove duplicate and missing values
df = df.drop_duplicates()
df = df.dropna()

# 4. Separate features and target
X = df.drop('diabetes', axis=1)
y = df['diabetes']

# 5. Identify categorical and numerical columns
categorical_columns = ['gender', 'smoking_history']

numerical_columns = [
    'age',
    'hypertension',
    'heart_disease',
    'bmi',
    'HbA1c_level',
    'blood_glucose_level'
]

# 6. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_columns),
        ('cat', OneHotEncoder(handle_unknown='ignore'),
         categorical_columns)
    ]
)

# 7. Create Logistic Regression pipeline
model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# 8. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 9. Train model
print("\nTraining AI Model...")

model_pipeline.fit(X_train, y_train)

print("Model Training Completed!")

# 10. Evaluate model
y_pred = model_pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 11. Save trained model
model_path = 'logistic_regression_diabetes_model.pkl'

with open(model_path, 'wb') as file:
    pickle.dump(model_pipeline, file)

print("\nModel Saved Successfully!")

# 12. Create Flask application
flask_app_code = '''
from flask import Flask, request, jsonify
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load trained model
with open("logistic_regression_diabetes_model.pkl", "rb") as file:
    model = pickle.load(file)

required_columns = [
    "gender", "age", "hypertension", "heart_disease",
    "smoking_history", "bmi", "HbA1c_level",
    "blood_glucose_level"
]

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Diabetes Prediction API is running!"
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON input"}), 400

        missing = [col for col in required_columns if col not in data]

        if missing:
            return jsonify({
                "error": "Missing fields",
                "missing_fields": missing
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

        response = {
            "diabetes_prediction": int(prediction),
            "probability_no_diabetes": float(
                probabilities[classes.index(0)]
            ),
            "probability_diabetes": float(
                probabilities[classes.index(1)]
            )
        }

        return jsonify(response), 200

    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
'''

# 13. Save Flask application
with open('app.py', 'w') as file:
    file.write(flask_app_code)

print("\nFlask app.py created successfully!")

# 14. Start Flask API in background
def run_flask():
    app = Flask(__name__)

    @app.route("/", methods=["GET"])
    def home():
        return jsonify({"message": "Diabetes Prediction API is running!"})

    @app.route("/predict", methods=["POST"])
    def predict():
        try:
            data = request.get_json(silent=True)

            if not isinstance(data, dict):
                return jsonify({"error": "Invalid JSON"}), 400

            missing = [c for c in required_columns if c not in data]

            if missing:
                return jsonify({"error": "Missing fields", "fields": missing}), 400

            input_df = pd.DataFrame(
                [[data[c] for c in required_columns]],
                columns=required_columns
            )

            numeric_columns = [
                "age", "hypertension", "heart_disease",
                "bmi", "HbA1c_level", "blood_glucose_level"
            ]

            for col in numeric_columns:
                input_df[col] = pd.to_numeric(input_df[col], errors="raise")

            if not np.isfinite(input_df[numeric_columns].to_numpy(dtype=float)).all():
                return jsonify({"error": "Invalid numeric values"}), 400

            prediction = model_pipeline.predict(input_df)[0]
            probabilities = model_pipeline.predict_proba(input_df)[0]
            classes = list(model_pipeline.classes_)

            return jsonify({
                "diabetes_prediction": int(prediction),
                "probability_no_diabetes": float(probabilities[classes.index(0)]),
                "probability_diabetes": float(probabilities[classes.index(1)])
            })

        except (ValueError, TypeError) as e:
            return jsonify({"error": str(e)}), 400

        except Exception:
            app.logger.exception("Prediction failed")
            return jsonify({"error": "Internal server error"}), 500

    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)

# 15. Run API
print("\nStarting Flask API...")
print("API endpoint: http://127.0.0.1:5000/predict")

thread = threading.Thread(target=run_flask)
thread.daemon = True
thread.start()

print("\nALL STEPS COMPLETED!")
