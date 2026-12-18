
import streamlit as st
import pandas as pd
import joblib

# Load files
model = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")
df = pd.read_csv("Country-data.csv")

st.title("🌍 Country Development Clustering")
st.write("Select a country to analyze its development group.")

# Country selection
country = st.selectbox(
    "Select Country",
    sorted(df["country"].tolist())
)

# Get country details
data = df[df["country"] == country].drop("country", axis=1)

st.subheader("Country Indicators")
st.dataframe(data, use_container_width=True)

# Prediction
if st.button("Predict Cluster"):

    scaled_data = scaler.transform(data)

    cluster = int(model.predict(scaled_data)[0])

    names = {
    0: "Developed Economy 🌍",
    1: "Economically Vulnerable Country ⚠️",
    2: "Developing Economy 🌱"
}

    st.success("Analysis Completed!")

    st.subheader(country)

    st.metric("Cluster Number", cluster)

    st.info(names.get(cluster, f"Country Group {cluster}"))

