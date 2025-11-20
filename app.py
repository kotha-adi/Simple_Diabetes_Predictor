import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Simple Diabetes Predictor", page_icon="🩺", layout="wide")

# Load model and scaler
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("diabetes_scaler.pkl")

# UI
st.markdown(
    """
    <h1 style='text-align:center; color:#00c3ff;'>
        🩺 Simple Diabetes Predictor
    </h1>
    <p style='text-align:center; font-size:18px;'>
        AI-powered tool to estimate diabetes risk based on medical data.
    </p>
    """,
    unsafe_allow_html=True
)

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["🔹 Manual Prediction", "🔹 Bulk Prediction (CSV)"])

# Manual Prediction
if page == "🔹 Manual Prediction":
    st.subheader("Enter Medical Details for Prediction")

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=2)
        glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
        blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)

    with col2:
        skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
        insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80)
        bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
        age = st.number_input("Age", min_value=1, max_value=110, value=30)

    if st.button("Predict Diabetes Risk 🔍"):
        input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                                insulin, bmi, dpf, age]])

        scaled_data = scaler.transform(input_data)
        prediction = model.predict(scaled_data)[0]

        if prediction == 1:
            st.error("🩸 Result: High chance of Diabetes")
        else:
            st.success("🟢 Result: Low chance of Diabetes")

# CSV Upload
elif page == "🔹 Bulk Prediction (CSV)":
    st.subheader("Upload CSV to Predict for Multiple Patients")
    st.write("CSV must contain columns: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age")

    upload = st.file_uploader("Upload CSV file", type=["csv"])
    if upload:
        df = pd.read_csv(upload)
        st.write("Preview of uploaded data:")
        st.dataframe(df.head())

        scaled_bulk = scaler.transform(df)
        predictions = model.predict(scaled_bulk)
        df["PredictedOutcome"] = predictions

        st.write("Prediction Completed!")
        st.dataframe(df)

        csv_export = df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download Results CSV", csv_export, "diabetes_predictions.csv", "text/csv")
