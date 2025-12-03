
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ----------------------------
# App Config
# ----------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

MODEL_PATH = "outputs_project/best_model_calibrated_pipeline.pkl"

# ----------------------------
# Load Model
# ----------------------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("❌ Model not found. Train the model first!")
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

st.title("❤️ Heart Disease Prediction App")
st.write("### Built using Machine Learning (Logistic Regression)")

st.markdown("""
This app uses your trained & calibrated ML model to predict the probability of a patient having **heart disease**.
""")

# ----------------------------
# Sidebar Options
# ----------------------------
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Go to:",
    ["🔮 Make Prediction", "📊 Dataset Overview", "📈 EDA Visuals", "📚 About Project"]
)

# ----------------------------
# Page 1 — Prediction
# ----------------------------
if page == "🔮 Make Prediction":

    st.subheader("Enter Patient Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 18, 100, 45)
        sex = st.selectbox("Sex", [0, 1])
        cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
        trestbps = st.number_input("Resting BP (trestbps)", 80, 200, 120)

    with col2:
        chol = st.number_input("Cholesterol (chol)", 100, 600, 240)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", [0, 1])
        restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2])
        thalach = st.number_input("Max Heart Rate (thalach)", 60, 250, 150)

    with col3:
        exang = st.selectbox("Exercise Induced Angina (exang)", [0, 1])
        oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0, step=0.1)
        slope = st.selectbox("Slope", [0, 1, 2])
        ca = st.selectbox("Number of vessels (ca)", [0, 1, 2, 3])
        thal = st.selectbox("Thal", [1, 2, 3])

    # Convert to DataFrame
    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    if model:
        if st.button("🔍 Predict"):
            proba = model.predict_proba(input_data)[0][1]
            pred = model.predict(input_data)[0]

            st.success(f"### 🔎 Probability of Heart Disease: **{proba:.2f}**")
            
            if pred == 1:
                st.error("### ❗ Patient is likely to have Heart Disease")
            else:
                st.success("### ✔ Patient is NOT likely to have Heart Disease")

# ----------------------------
# Page 2 — Dataset Overview
# ----------------------------
elif page == "📊 Dataset Overview":
    st.subheader("Dataset Used for Training")

    data_path = "heart (1).csv"
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        st.dataframe(df.head())
        st.write(f"Shape: {df.shape}")
    else:
        st.error("Dataset not found!")

# ----------------------------
# Page 3 — EDA Visuals
# ----------------------------
elif page == "📈 EDA Visuals":

    st.subheader("Exploratory Data Analysis Outputs")
    st.write("These visuals were generated during training.")

    eda_files = [
        "target_count.png",
        "correlation_heatmap.png",
        "box_age_by_target.png",
        "box_chol_by_target.png",
        "box_thalach_by_target.png",
        "model_comparison_roc.png"
    ]

    for file in eda_files:
        fpath = f"outputs_project/{file}"
        if os.path.exists(fpath):
            st.image(fpath, caption=file)
        else:
            st.warning(f"{file} not found.")

# ----------------------------
# Page 4 — About
# ----------------------------
else:
    st.subheader("Project Overview")

    st.markdown("""
    ### 🎯 Project: Heart Disease Prediction  
    **Goal:** Predict whether a patient has heart disease (target = 1)  
    using multiple ML models:
    - Logistic Regression  
    - Decision Tree  
    - Random Forest  
    - Neural Network (MLP)  
    - SHAP Interpretability  
    - Hyperparameter Tuning (GridSearchCV)

    ### ✔ Features Used
    Age, sex, chest pain type, cholesterol, blood pressure, ECG, thal, and more.

    ### ✔ Technologies
    - Python  
    - Scikit-learn  
    - Streamlit  
    - SHAP  
    - Joblib  
    - Matplotlib / Seaborn  

    ### 
    """)

