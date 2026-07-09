import streamlit as st
import pandas as pd 
import joblib

model=joblib.load("Diabetes.pkl")
scaler=joblib.load("scaler.pkl")
expected_columns=joblib.load("columns.pkl")


st.title("🩺 Diabetes Prediction by Prince ❤️")
st.markdown("Provide the following details")

age=st.slider("Age",21,81,30)
Pregnancies=st.number_input("Pregnancies",0,17)
Glucose=st.number_input("Glucose",0,199)
BloodPressure=st.number_input("BloodPressure",0,122)
SkinThickness=st.number_input("SkinThickness",0,99)
Insulin=st.number_input("Insulin",0,846)
BMI=st.number_input("BMI",0.0,67.1)
DiabetesPedigreeFunction=st.number_input("DiabetesPedigreeFunction",0.078,2.420)

if st.button("Predict"):
    raw_input={
        'Age':age,
        'Pregnancies': Pregnancies,
        'Glucose':Glucose,
        'BloodPressure':BloodPressure,
        'SkinThickness':SkinThickness,
        'Insulin':Insulin,
        'BMI':BMI,
        'DiabetesPedigreeFunction':DiabetesPedigreeFunction
               

    }

    input_df=pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col]=0
    input_df=input_df[expected_columns]
    input=scaler.transform(input_df)
    prediction=model.predict(input)[0]

    if prediction==1:
        st.error("⚠️ High Risk of Diabetes")
    else:
        st.success("✅Low Risk of Diabetes")
