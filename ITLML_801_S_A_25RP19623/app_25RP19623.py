from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("best_model.pkl")
features = joblib.load("features.pkl")
classes = joblib.load("classes.pkl")

@app.route("/")
def home():
    return render_template("index_25RP19623.html", features=features)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form.to_dict()
        
        for f in features:
            if f not in data or data[f] == "":
                return jsonify({"error": f"Missing value for {f}"}), 400

        input_df = pd.DataFrame([data])
        input_df = input_df.astype(float)

        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        result = {
            "prediction": str(prediction),
            "probabilities": {
                str(classes[i]): float(probabilities[i]) 
                for i in range(len(classes))
            }
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
