import streamlit as st
import pickle
import numpy as np

# Load model
with open("uber_fare_model.pkl", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Uber Fare Prediction", page_icon="🚕")

st.title("🚕 Uber Fare Prediction App")
st.write("Predict fare using distance, duration, and surge pricing")

# User inputs
distance = st.slider("Trip Distance (km)", 0.5, 20.0, 5.0)
duration = st.slider("Trip Duration (minutes)", 5, 60, 20)
surge = st.selectbox("Surge Multiplier", [1.0, 1.1, 1.2, 1.3, 1.5, 1.8, 2.0])

# Prediction
if st.button("Predict Fare"):
    features = np.array([[distance, duration, surge]])
    fare = model.predict(features)[0]
    st.success(f"💰 Estimated Fare: ₹ {fare:.2f}")
