import streamlit as st
import pandas as pd
import joblib

# Load model and encoders
model = joblib.load("../backend/models/model.pkl")
label_encoders = joblib.load("../backend/models/label_encoders.pkl")

# Load best model name (we saved it as part of encoders for simplicity)
best_model_name = joblib.load("../backend/models/best_model_name.pkl") if \
    "../backend/models/best_model_name.pkl" else "Unknown"

# Custom CSS Styling
import streamlit as st

st.markdown(
    """
    <style>
    body {
        background-color: #28405c;
        color: #94C4C1;
    }
    .stTextInput > div > div > input {
        background-color: #42899B;
        color: #94C4C1;
    }
    .stButton > button {
        background-color: #42899B;
        color: #94C4C1;
        border-radius: 10px;
        border: none;
        padding: 8px 16px;
        cursor: pointer;
    }
    .stButton > button:hover {
        background-color: #94C4C1;
        color: #28405c;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# Title
st.title("🌾 Crop Yield Prediction Using ML")

st.markdown(f"**Currently using: {best_model_name} model**")

st.subheader("Enter Crop & Field Details")

# --- User Inputs (below title now) ---
soil_type = st.selectbox("Soil Type", label_encoders["Soil_Type"].classes_)
avg_rainfall = st.number_input("Average Rainfall (mm)", min_value=0.0, max_value=5000.0, value=1000.0)
avg_temp = st.number_input("Average Temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0)
avg_humidity = st.slider("Average Humidity (%)", 0, 100, 60)

crop_type = st.selectbox("Crop Type", label_encoders["Crop_Type"].classes_)
fertiliser_used = st.selectbox("Fertiliser Used", label_encoders["Fertiliser_Used"].classes_)
state = st.selectbox("State", label_encoders["State"].classes_)
area = st.number_input("Area of Field (acres)", min_value=0.1, max_value=1000.0, value=5.0)

previous_yield = st.number_input("Previous Season Yield (tonnes/acre)", min_value=0.0, max_value=20.0, value=2.0)
previous_crop = st.selectbox("Previous Crop", label_encoders["Previous_Crop"].classes_)

# --- Convert input to DataFrame ---
input_dict = {
    "Soil_Type": soil_type,
    "Avg_Rainfall_mm": avg_rainfall,
    "Avg_Temperature_C": avg_temp,
    "Avg_Humidity_%": avg_humidity,
    "Crop_Type": crop_type,
    "Fertiliser_Used": fertiliser_used,
    "State": state,
    "Area_acres": area,
    "Previous_Yield_tonnes_per_acre": previous_yield,
    "Previous_Crop": previous_crop
}
input_df = pd.DataFrame([input_dict])

# Encode categorical columns
for col, le in label_encoders.items():
    input_df[col] = le.transform(input_df[col])

# --- Prediction ---
if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    st.success(f"🌱 Predicted Crop Yield: **{prediction:.2f} tonnes/acre**")
