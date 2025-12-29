import streamlit as st
import joblib
import numpy as np

# Load model and scaler
rf = joblib.load('models/heart_disease_model.pkl')
scaler = joblib.load('models/scaler.pkl')

st.title("Heart Disease Prediction App")

age = st.number_input("Age", 20, 100)
sex = st.selectbox('Sex', [0, 1])
cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", 80, 200)
chol = st.number_input("Cholesterol", 100, 600)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
restecg = st.selectbox("Resting ECG", [0, 1, 2])
thalach = st.number_input("Max Heart Rate Achieved", 60, 220)
exang = st.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.number_input("ST Depression Induced", 0.0, 6.0, step=0.1)
slope = st.selectbox("Slope of Peak Exercise ST", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3])
thal = st.selectbox("Thalassemia (1=normal; 2=fixed defect; 3=reversable defect)", [1, 2, 3])

if st.button('Predict'):
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                            thalach, exang, oldpeak, slope, ca, thal]])
    input_data_scaled = scaler.transform(input_data)
    prediction = rf.predict(input_data_scaled)
    st.write("Prediction:", "Disease" if prediction[0] == 1 else "No Disease")
