import requests

API_URL = "http://127.0.0.1:5000/predict"

sample_patients = [
    {
        "age": 45,
        "trestbps": 135,
        "chol": 220,
        "thalach": 160,
        "oldpeak": 0.5,
        "ca": 1,
        "sex": "male",
        "cp": "atypical angina",
        "fbs": "false",
        "restecg": "LV Hypertrophy",
        "exang": "no",
        "slope": "flat",
        "thal": "fixed defect"
    },
    {
        "age": 50,
        "trestbps": 150,
        "chol": 240,
        "thalach": 155,
        "oldpeak": 1.2,
        "ca": 0,
        "sex": "female",
        "cp": "asymptomatic",
        "fbs": "true",
        "restecg": "normal",
        "exang": "yes",
        "slope": "downsloping",
        "thal": "reversible defect"
    },
    {
        "age": 65,
        "trestbps": 145,
        "chol": 270,
        "thalach": 130,
        "oldpeak": 2.0,
        "ca": 3,
        "sex": "male",
        "cp": "typical angina",
        "fbs": "false",
        "restecg": "ST-T Abnormality",
        "exang": "yes",
        "slope": "upsloping",
        "thal": "normal"
    }
]

sex_map = {"male": 1, "female": 0}
cp_map = {"typical angina": 0, "atypical angina": 1, "non-anginal pain": 2, "asymptomatic": 3}
fbs_map = {"true": 1, "false": 0}
restecg_map = {"normal": 0, "st-t abnormality": 1, "lv hypertrophy": 2}
exang_map = {"yes": 1, "no": 0}
slope_map = {"upsloping": 0, "flat": 1, "downsloping": 2}
thal_map = {"normal": 1, "fixed defect": 2, "reversible defect": 3}

def convert_to_numeric(patient):
    patient_num = patient.copy()
    patient_num["sex"] = sex_map[patient["sex"].strip().lower()]
    patient_num["cp"] = cp_map[patient["cp"].strip().lower()]
    patient_num["fbs"] = fbs_map[patient["fbs"].strip().lower()]
    patient_num["restecg"] = restecg_map[patient["restecg"].strip().lower()]
    patient_num["exang"] = exang_map[patient["exang"].strip().lower()]
    patient_num["slope"] = slope_map[patient["slope"].strip().lower()]
    patient_num["thal"] = thal_map[patient["thal"].strip().lower()]
    return patient_num


def print_probabilities(prob_dict):
    for cls, prob in prob_dict.items():
        print(f"{cls}: {prob*100:.2f}%")

def test_api():
    for i, patient in enumerate(sample_patients, 1):
        numeric_patient = convert_to_numeric(patient)
        response = requests.post(API_URL, data=numeric_patient)
        print(f"\nSample {i}")
        print("="*35)
        if response.status_code == 200:
            data = response.json()
            predicted_class = data['prediction']
            confidence = max(data['probabilities'].values())
            print(f"Prediction: {predicted_class}")
            print(f"Model Confidence: {confidence*100:.2f}%\n")
            print("Per-Class Probabilities:")
            print_probabilities(data['probabilities'])
        else:
            print(f"Error {response.status_code}: {response.text}")

if __name__ == "__main__":
    test_api()
