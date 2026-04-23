import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# -----------------------
# Load dataset
# -----------------------
data = pd.read_csv("crop_recommendation_dataset.csv")
X = data.drop("crop", axis=1)
y = data["crop"]

model = RandomForestClassifier()
model.fit(X, y)

# -----------------------
# Page Config
# -----------------------
st.set_page_config(layout="wide")

# -----------------------
# Custom CSS (UI Design)
# -----------------------
st.markdown("""
<style>
.main {background-color: #f5f5f5;}
.left-panel {
    background-color: #4CAF50;
    padding: 30px;
    border-radius: 10px;
    color: white;
}
.title {
    font-size: 50px;
    font-weight: bold;
}
.subtitle {
    font-size: 18px;
    margin-top: 10px;
}
.input-box {
    padding: 10px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------
# Layout
# -----------------------
col1, col2 = st.columns([1,2])

# -----------------------
# Left Panel
# -----------------------
with col1:
    st.markdown('<div class="left-panel">', unsafe_allow_html=True)
    st.markdown('<div class="title">cropify</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Crop Recommendation System using Random Forest Algorithm</div>', unsafe_allow_html=True)
    st.write("This system helps farmers choose the best crop based on soil and weather conditions.")
    st.markdown('</div>', unsafe_allow_html=True)

# -----------------------
# Right Panel
# -----------------------
with col2:
    st.markdown("## Please input the feature values to predict the best crop to plant")

    colA, colB = st.columns(2)

    with colA:
        N = st.number_input("Insert N (kg/ha)", 0, 150)
        P = st.number_input("Insert P (kg/ha)", 0, 150)
        K = st.number_input("Insert K (kg/ha)", 0, 150)

    with colB:
        humidity = st.number_input("Insert Humidity (%)", 0.0, 100.0)
        ph = st.number_input("Insert pH value", 0.0, 14.0)
        rainfall = st.number_input("Insert Rainfall (mm)", 0.0, 300.0)

    temperature = st.number_input("Insert Temperature (°C)", 0.0, 50.0)

    # -----------------------
    # Prediction
    # -----------------------
    if st.button("Recommend Crop"):
        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        prediction = model.predict(input_data)
        st.success(f"🌾 Recommended Crop: {prediction[0]}")