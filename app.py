"""
House Price Prediction — Streamlit App
Run with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import joblib
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE, "Model")

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    location_encoder = joblib.load(os.path.join(MODEL_DIR, "location_encoder.pkl"))
    metadata = joblib.load(os.path.join(MODEL_DIR, "metadata.pkl"))
    return model, scaler, location_encoder, metadata

model, scaler, location_encoder, metadata = load_artifacts()
feature_cols = metadata["feature_cols"]
best_model_name = metadata["best_model_name"]
locations = metadata["locations"]

st.title("🏠 House Price Prediction System")
st.caption(f"Powered by {best_model_name} | Trained on synthetic real-estate data")
st.write("Enter the property details below to get an estimated price.")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Area (sq ft)", min_value=300, max_value=10000, value=1500, step=50)
    bedrooms = st.slider("Bedrooms", 1, 6, 3)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)
    stories = st.slider("Stories", 1, 4, 2)

with col2:
    house_age = st.number_input("Age of Property (years)", min_value=0, max_value=80, value=10)
    location = st.selectbox("Location", locations)
    furnishing = st.selectbox("Furnishing Status", ["Furnished", "Semi-Furnished", "Unfurnished"])

st.markdown("**Amenities**")
c1, c2, c3, c4 = st.columns(4)
has_parking = c1.checkbox("Parking", value=True)
has_garden = c2.checkbox("Garden")
near_school = c3.checkbox("Near School")
main_road = c4.checkbox("Main Road Access", value=True)

if st.button("Predict Price", type="primary"):
    location_encoded = location_encoder.transform([location])[0]
    total_rooms = bedrooms + bathrooms

    input_dict = {
        "area_sqft": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "has_parking": int(has_parking),
        "has_garden": int(has_garden),
        "near_school": int(near_school),
        "main_road_access": int(main_road),
        "house_age": house_age,
        "total_rooms": total_rooms,
        "location_encoded": location_encoded,
        "furnishing_status_Semi-Furnished": 1 if furnishing == "Semi-Furnished" else 0,
        "furnishing_status_Unfurnished": 1 if furnishing == "Unfurnished" else 0,
    }

    input_df = pd.DataFrame([input_dict])[feature_cols]

    if best_model_name == "Linear Regression":
        input_processed = scaler.transform(input_df)
    else:
        input_processed = input_df

    prediction = model.predict(input_processed)[0]

    st.success(f"### Estimated Price: ₹ {prediction:,.0f}")
    st.caption("This is an estimate based on a trained ML model and should not be used as a formal valuation.")

st.divider()
st.caption("Capstone Project — AIML Summer Internship 2026, IIHMF, MNNIT Allahabad")
