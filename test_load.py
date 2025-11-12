import joblib
import pickle
import pandas as pd

# Load everything
model = joblib.load('stroke_prediction_model.pkl')
scaler = joblib.load('scaler.pkl')
pca = joblib.load('pca.pkl')
with open('preprocess_artifacts.pkl', 'rb') as f:
    artifacts = pickle.load(f)

# Reuse your predict_stroke function (copy it here, replacing globals with loaded vars)
# e.g., bmi_median_value = artifacts['bmi_median_value'], etc.

# Test with your sample input
new_sample_input = {
    'gender': 'Male',
    'age': 72.0,
    'hypertension': 1,
    'heart_disease': 0,
    'ever_married': 'Yes',
    'work_type': 'Private',
    'Residence_type': 'Rural',
    'avg_glucose_level': 210.5,
    'bmi': 32.1,
    'smoking_status': 'smokes'
}
# Call predict_stroke(new_sample_input) and print the result