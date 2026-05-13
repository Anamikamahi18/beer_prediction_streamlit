import streamlit as st
import pandas as pd
import joblib

# Page title
st.set_page_config(
    page_title="Beer Alcohol Prediction App", page_icon="🍺", layout="centered"
)

# Title
st.title("🍺 Beer Alcohol Prediction App")

# Welcome text
st.write(
    "Welcome! Enter beer consumption details "
    "to predict total litres of pure alcohol."
)

# Welcome image
st.image("images/beer.jpg", caption="Welcome to Beer Prediction App", width="stretch")

# Load dataset using pd.read_csv
df = pd.read_csv("beer-servings.csv")

# Load trained model
model = joblib.load("model.pkl")

st.subheader("Enter Beer Consumption Details")

# User inputs
beer_servings = st.number_input("Beer Servings", min_value=0.0, value=50.0)

spirit_servings = st.number_input("Spirit Servings", min_value=0.0, value=20.0)

wine_servings = st.number_input("Wine Servings", min_value=0.0, value=10.0)

# Prediction button
if st.button("Predict Total Alcohol"):

    input_data = pd.DataFrame(
        [[beer_servings, spirit_servings, wine_servings]],
        columns=["beer_servings", "spirit_servings", "wine_servings"],
    )

    prediction = model.predict(input_data)

    st.success(f"Predicted Total Litres of Pure Alcohol: " f"{prediction[0]:.2f}")
