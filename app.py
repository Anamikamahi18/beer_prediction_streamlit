import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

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

# EDA Dashboard
df = pd.read_csv("beer-servings.csv")
st.subheader("📊 Beer Servings Dataset Dashboard")

# Dataset preview
st.write("### Dataset Preview")
st.dataframe(df.head())

# Missing values
st.write("### Missing Values")
st.dataframe(
    df.isnull()
    .sum()
    .reset_index()
    .rename(columns={"index": "Column Name", 0: "Missing Values"})
)

# Histogram
st.write("### Distribution of Alcohol Features")

numeric_cols = [
    "beer_servings",
    "spirit_servings",
    "wine_servings",
    "total_litres_of_pure_alcohol",
]

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
df[numeric_cols].hist(ax=axes)
st.pyplot(fig)

# Correlation heatmap
st.write("### Correlation Heatmap")

corr = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(6, 4))

im = ax.imshow(corr)

ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))

ax.set_xticklabels(corr.columns, rotation=45)
ax.set_yticklabels(corr.columns)

plt.colorbar(im)

st.pyplot(fig)

# Scatter plot
st.write("### Beer Servings vs Pure Alcohol")

fig, ax = plt.subplots()

ax.scatter(df["beer_servings"], df["total_litres_of_pure_alcohol"])

ax.set_xlabel("Beer Servings")
ax.set_ylabel("Total Litres of Pure Alcohol")

st.pyplot(fig)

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
