import streamlit as st
import pandas as pd
import joblib
import pickle

# Load the model and artifacts
@st.cache_resource  # Caches loading for performance
def load_components():
    model = joblib.load('stroke_prediction_model.pkl')
    scaler = joblib.load('scaler.pkl')
    pca = joblib.load('pca.pkl')
    with open('preprocess_artifacts.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    return model, scaler, pca, artifacts

model, scaler, pca, artifacts = load_components()

bmi_median_value = artifacts['bmi_median_value']
categorical_cols = artifacts['categorical_cols']
all_encoded_cols = artifacts['all_encoded_cols']
selected_features = artifacts['selected_features']
numerical_cols_to_scale = artifacts['numerical_cols_to_scale']

# Prediction function (adapted from your code)
def predict_stroke(raw_input_features):
    input_df = pd.DataFrame([raw_input_features])
    
    # Handle 'Other' gender
    if 'gender' in input_df.columns:
        input_df['gender'] = input_df['gender'].replace('Other', 'Female')
    
    # Impute missing 'bmi'
    if 'bmi' in input_df.columns and input_df['bmi'].isnull().any():
        input_df['bmi'] = input_df['bmi'].fillna(bmi_median_value)
    
    # One-hot encoding
    input_df_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)
    
    # Align columns
    missing_cols = set(all_encoded_cols) - set(input_df_encoded.columns)
    for c in missing_cols:
        if c.startswith(('gender_', 'ever_married_', 'work_type_', 'Residence_type_', 'smoking_status_')):
            input_df_encoded[c] = False
        else:
            input_df_encoded[c] = 0
    for col in input_df_encoded.select_dtypes(include='bool').columns:
        input_df_encoded[col] = input_df_encoded[col].astype(int)
    input_df_aligned = input_df_encoded[all_encoded_cols]
    
    # Scale numerical features
    cols_to_transform = [col for col in numerical_cols_to_scale if col in input_df_aligned.columns]
    input_df_aligned[cols_to_transform] = scaler.transform(input_df_aligned[cols_to_transform])
    
    # Select features
    features_for_selection = [f for f in selected_features if f in input_df_aligned.columns]
    X_processed = input_df_aligned[features_for_selection]
    
    # Apply PCA
    X_pca_transformed = pca.transform(X_processed)
    
    # Predict
    prediction = model.predict(X_pca_transformed)
    return prediction[0]

# Streamlit UI
st.title("Stroke Risk Prediction App")
st.write("Enter clinical features to predict stroke risk (0 = No Stroke, 1 = Stroke).")

# Input fields (based on your features)
gender = st.selectbox("Gender", ["Male", "Female", "Other"])
age = st.slider("Age", min_value=0.0, max_value=100.0, value=50.0)
hypertension = st.selectbox("Hypertension (1=Yes, 0=No)", [0, 1])
heart_disease = st.selectbox("Heart Disease (1=Yes, 0=No)", [0, 1])
ever_married = st.selectbox("Ever Married", ["Yes", "No"])
work_type = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])
avg_glucose_level = st.slider("Average Glucose Level", min_value=50.0, max_value=300.0, value=100.0)
bmi = st.slider("BMI", min_value=10.0, max_value=60.0, value=25.0)
smoking_status = st.selectbox("Smoking Status", ["formerly smoked", "never smoked", "smokes", "Unknown"])

# Collect inputs
input_data = {
    'gender': gender,
    'age': age,
    'hypertension': hypertension,
    'heart_disease': heart_disease,
    'ever_married': ever_married,
    'work_type': work_type,
    'Residence_type': residence_type,
    'avg_glucose_level': avg_glucose_level,
    'bmi': bmi,
    'smoking_status': smoking_status
}

# Predict button
if st.button("Predict Stroke Risk"):
    result = predict_stroke(input_data)
    st.success(f"Predicted Stroke Risk: {result}")
    if result == 1:
        st.warning("High risk! Consult a doctor.")
    else:
        st.info("Low risk.")