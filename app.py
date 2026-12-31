from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
TYPES = {"School": 0, "College": 1, "Working student": 2}

st.set_page_config(page_title="Student Stress Check", page_icon="📚", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE / "student_stress_model.pkl")
    scaler_path = BASE / "scaler.pkl"
    if not scaler_path.exists():
        scaler_path = BASE / "scaler__1_.pkl"
    return model, joblib.load(scaler_path)


try:
    model, scaler = load_artifacts()
except FileNotFoundError:
    st.error("Model files nahi mili. student_stress_model.pkl aur scaler.pkl ko app.py ke folder me rakhein.")
    st.stop()

st.title("📚 Student Stress Check")
st.write("Apni daily routine bharein aur dekhein ki model stress level kya batata hai.")

with st.form("stress_form"):
    student_type = st.radio("Student type", list(TYPES), horizontal=True)

    st.subheader("Daily routine")
    sleep = st.slider("Sleep (hours per day)", 2.0, 10.0, 6.5, 0.5)
    study = st.slider("Study (hours per day)", 0.0, 16.0, 4.5, 0.5)
    social = st.slider("Social media (hours per day)", 0.0, 10.0, 3.5, 0.5)
    attendance = st.slider("Attendance (%)", 0, 100, 80)

    st.subheader("Pressure aur support")
    pressure = st.slider("Exam pressure (1 = bahut kam, 10 = bahut zyada)", 1, 10, 5)
    support = st.slider("Family support (1 = bahut kam, 10 = bahut zyada)", 1, 10, 6)

    submitted = st.form_submit_button("Check stress level", type="primary", use_container_width=True)

if submitted:
    if sleep + study + social > 24:
        st.warning("Sleep, study aur social media ka total 24 ghante se zyada hai.")
        st.stop()

    # Column names aur order training data jaisa hona zaroori hai
    row = pd.DataFrame(
        [[TYPES[student_type], sleep, study, social, attendance, pressure, support]],
        columns=scaler.feature_names_in_,
    )
    scaled = pd.DataFrame(scaler.transform(row), columns=row.columns)
    prob = float(model.predict_proba(scaled)[0, 1])

    if model.predict(scaled)[0] == 1:
        st.error("**High stress**")
    else:
        st.success("**Low stress**")
    st.progress(prob, text=f"High stress ki probability: {prob:.0%}")
    st.caption("Ye ek ML model ka andaza hai, medical diagnosis nahi. "
               "Agar stress bhaari lag raha ho to kisi bharose wale vyakti ya counsellor se baat karein.")
