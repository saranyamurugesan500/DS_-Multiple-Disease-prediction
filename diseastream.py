import streamlit as st
import pickle
import numpy as np

st.title("🧠 Multiple Disease Prediction App")

# ---------------- Load Models ----------------
with open("kidney_model.pkl", "rb") as f:
    kidney_model = pickle.load(f)
with open("kidney_scaler.pkl", "rb") as f:
    kidney_scaler = pickle.load(f)
with open("liver_scaler.pkl", "rb") as f:
    liver_scaler = pickle.load(f)
with open("liver_model.pkl", "rb") as f:
    liver_model = pickle.load(f)
with open("parkinson_model.pkl", "rb") as f:
    parkinson_model = pickle.load(f)

# ---------------- Sidebar ----------------
st.sidebar.header("Select Disease")
if "disease" not in st.session_state:
    st.session_state.disease = None

if st.sidebar.button("💊 Kidney Disease"):
    st.session_state.disease = "kidney"
if st.sidebar.button("🧬 Liver Disease"):
    st.session_state.disease = "liver"
if st.sidebar.button("🧠 Parkinson's Disease"):
    st.session_state.disease = "parkinson"

disease = st.session_state.disease

# ---------------- Kidney Section ----------------
if disease == "kidney":
    st.subheader("🩺 Kidney Disease Prediction")

    # Numeric inputs
    name = st.text_input("Enter Patient Name or ID")
    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    bp = st.number_input("Blood Pressure", min_value=50, max_value=200, value=80)
    sg = st.number_input("Specific Gravity", min_value=1.005, max_value=1.030, value=1.02)
    al = st.number_input("Albumin", min_value=0, max_value=5, value=1)
    su = st.number_input("Sugar", min_value=0, max_value=5, value=0)
    bgr = st.number_input("Blood Glucose Random", min_value=50, max_value=500, value=100)
    bu = st.number_input("Blood Urea", min_value=5, max_value=200, value=30)
    sc = st.number_input("Serum Creatinine", min_value=0.1, max_value=20.0, value=1.0)
    sod = st.number_input("Sodium", min_value=100, max_value=200, value=140)
    pot = st.number_input("Potassium", min_value=2, max_value=10, value=4)
    hemo = st.number_input("Hemoglobin", min_value=5, max_value=20, value=15)
    pcv = st.number_input("Packed Cell Volume", min_value=10, max_value=60, value=40)
    wc = st.number_input("White Blood Cell Count", min_value=2000, max_value=20000, value=8000)
    rc = st.number_input("Red Blood Cell Count", min_value=2.0, max_value=8.0, value=5.0)

    # Encoded categorical inputs
    rbc_encoded = 0 if st.selectbox("Red Blood Cells", ["normal", "abnormal"]) == "normal" else 1
    pc_encoded = 0 if st.selectbox("Pus Cell", ["normal", "abnormal"]) == "normal" else 1
    pcc_encoded = 0 if st.selectbox("Pus Cell Clumps", ["notpresent", "present"]) == "notpresent" else 1
    ba_encoded = 0 if st.selectbox("Bacteria", ["notpresent", "present"]) == "notpresent" else 1
    htn_encoded = 0 if st.selectbox("Hypertension", ["no", "yes"]) == "no" else 1
    dm_encoded = 0 if st.selectbox("Diabetes Mellitus", ["no", "yes"]) == "no" else 1
    cad_encoded = 0 if st.selectbox("Coronary Artery Disease", ["no", "yes"]) == "no" else 1
    appet_encoded = 0 if st.selectbox("Appetite", ["poor", "good"]) == "poor" else 1
    pe_encoded = 0 if st.selectbox("Pedal Edema", ["no", "yes"]) == "no" else 1
    ane_encoded = 0 if st.selectbox("Anemia", ["no", "yes"]) == "no" else 1

    if st.button("🔍 Predict Kidney Disease"):
        X_input = np.array([[age, bp, sg, al, su, rbc_encoded, pc_encoded, pcc_encoded, ba_encoded,
                             bgr, bu, sc, sod, pot, hemo, pcv, wc, rc,
                             htn_encoded, dm_encoded, cad_encoded,
                             appet_encoded, pe_encoded, ane_encoded]])
        x_scaled = kidney_scaler.transform(X_input)
        prediction = kidney_model.predict(x_scaled)[0]
        prob_disease = kidney_model.predict_proba(x_scaled)[0][0]  # probability of 'ckd' class (0)

        result = "Kidney Disease Detected" if prediction == 0 else "No Kidney Disease"        
        
        risk = "High" if prob_disease >= 0.75 else "Moderate" if prob_disease >= 0.5 else "Low"

        st.subheader("Prediction Results")
        if prediction == 1:
            st.error(f"Prediction: {result}")
        else:
            st.success(f"Prediction: {result}")
        st.write(f"Probability of Disease: {prob_disease:.2f}")
        st.write(f"Risk Level: {risk}")

# ---------------- Liver Section ----------------
elif disease == "liver":
    st.subheader("🧬 Liver Disease Prediction")
    feature_names = ['Age', 'Gender', 'Total_Bilirubin', 'Direct_Bilirubin',
                     'Alkaline_Phosphotase', 'Alamine_Aminotransferase',
                     'Aspartate_Aminotransferase', 'Total_Proteins',
                     'Albumin', 'Albumin_and_Globulin_Ratio']
    input_data = []
    for feature in feature_names:
        if feature == 'Gender':
            gender = st.selectbox("Select Gender", ["Female", "Male"])
            # Map to same encoding used during training (0 = Female, 1 = Male)
            value = 0 if gender == "Female" else 1
        else:
            value = st.number_input(f"Enter {feature}", min_value=0.0, value=0.0)
        input_data.append(value)

    if st.button("🔍 Predict Liver Disease"):
        X_input = np.array(input_data).reshape(1, -1)
        x_scaled = liver_scaler.transform(X_input)
        prediction = liver_model.predict(x_scaled)[0]
        prob_disease = liver_model.predict_proba(x_scaled)[0][1]  # assuming class 1 = has disease
        result = "Liver Disease Detected" if prediction == 1 else "No Liver Disease"
        risk = "High" if prob_disease >= 0.75 else "Moderate" if prob_disease >= 0.5 else "Low"

        st.subheader("Prediction Results")
        if prediction == 1:
            st.error(f"Prediction: {result}")
        else:
            st.success(f"Prediction: {result}")
        st.write(f"Probability of Disease: {prob_disease:.2f}")
        st.write(f"Risk Level: {risk}")

# ---------------- Parkinson’s Section ----------------
# Parkinson's section

# Load label encoder for name (created and saved during training)
name_encoder = pickle.load(open("name_label_encoder.pkl", "rb"))

st.subheader("🧠 Parkinson's Disease Prediction")

# Input for name/ID with encoding
patient_name = st.text_input("Enter Patient ID or Name")
if patient_name:
    try:
        name_encoded = name_encoder.transform([patient_name])[0]
    except Exception:
        st.warning("Name not found in encoder, defaulting to 0")
        name_encoded = 0
else:
    name_encoded = 0  # default or prompt for input

# Input numeric features as before
feature_names = ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)',
                 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3',
                 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA',
                 'spread1', 'spread2', 'D2', 'PPE']

input_data = [name_encoded]  # start with encoded name

for feature in feature_names:
    val = st.number_input(f"Enter {feature}", format="%.6f", value=0.0)
    input_data.append(val)

if st.button("🔍 Predict Parkinson's Disease"):
    input_array = np.array(input_data).reshape(1, -1)  # shape (1, 23)
    prediction = parkinson_model.predict(input_array)[0]
    if hasattr(parkinson_model, "predict_proba"):
        probability = parkinson_model.predict_proba(input_array)[0][1]
    else:
        probability = 1.0 if prediction == 1 else 0.0

    result = "Parkinson's Disease Detected" if prediction == 1 else "No Parkinson's Disease"
    risk = "High" if probability >= 0.75 else "Moderate" if probability >= 0.5 else "Low"

    st.subheader("Prediction Results")
    if prediction == 1:
        st.error(f"Prediction: {result}")
    else:
        st.success(f"Prediction: {result}")

    st.write(f"Probability of Disease: {probability:.2f}")
    st.write(f"Risk Level: {risk}")