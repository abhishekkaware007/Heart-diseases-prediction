import streamlit as st
import pandas as pd
import joblib

model = joblib.load('logistic_model_heart.pkl')
scaler = joblib.load('scaler.pkl')
columns = joblib.load('columns.pkl')

st.title("Heart Stroke prediction by Abhishek ❤️")
st.markdown("Provide the following details")

age = st.slider("age",18,100,40)
sex = st.selectbox("Sex", ["M", "F"])
chest_pain = st.selectbox("Chest pain type", ["ATA" , "NAP" , "TA" , "ASY"]) 
resting_bp = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=120)
cholestrol = st.number_input("Cholestrol (mg/dL)",100,600,200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL" , [0,1])
resting_ecg = st.selectbox("Resting ECG" , ["Normal" , "ST" , "LVH"])
max_hr = st.number_input("MAX Heart Rate" , 60 ,220 , 150)
exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
oldpeak = st.slider("Oldpeak (ST Depression)" , 0.0 , 6.0 , 1.0)
st_slope = st.selectbox("ST Slope",["Up" , "Flat" , "Down"])


if st.button("Predict"):

    raw_input = {
        "Age": age,
        "Sex": sex,
        "ChestPainType": chest_pain,
        "RestingBP": resting_bp,
        "Cholesterol": cholestrol,
        "FastingBS": fasting_bs,
        "RestingECG": resting_ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak,
        "ST_Slope": st_slope
    }

    input_df = pd.DataFrame([raw_input])

    # ✅ Convert categorical variables
    input_df = pd.get_dummies(input_df)

    # ✅ Align with training columns
    input_df = input_df.reindex(columns=columns, fill_value=0)

    # ✅ Scale input (VERY IMPORTANT if used in training)
    scaled_input = scaler.transform(input_df)

    # ✅ Predict
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")
