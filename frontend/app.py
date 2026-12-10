import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="PropVal Analytics",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 PropVal Analytics")
st.caption("California Housing Price Prediction System")

# Fetch model information
try:
    info_response = requests.get(f"{API_URL}/model/info", timeout=5)
    info_response.raise_for_status()
    model_info = info_response.json()

    col1, col2, col3 = st.columns(3)
    col1.metric("Model Version", model_info["model_version"])
    col2.metric("R² Score", model_info["r2"])
    col3.metric("RMSE", model_info["rmse"])

except requests.RequestException:
    st.error("Cannot connect to FastAPI. Make sure API server is running.")
    st.stop()

st.divider()

# Housing input form
st.subheader("Enter Housing Features")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        med_inc = st.number_input("Median Income", min_value=0.01, value=8.3252)
        house_age = st.number_input("House Age", min_value=0.0, value=41.0)
        ave_rooms = st.number_input("Average Rooms", min_value=0.01, value=6.984)
        ave_bedrms = st.number_input("Average Bedrooms", min_value=0.01, value=1.024)

    with col2:
        population = st.number_input("Population", min_value=0.01, value=322.0)
        ave_occup = st.number_input("Average Occupancy", min_value=0.01, value=2.555)
        latitude = st.number_input("Latitude", min_value=32.0, max_value=42.5, value=37.88)
        longitude = st.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-122.23)

    predict_button = st.form_submit_button("Predict House Value")

if predict_button:
    payload = {
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude
    }

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=10
        )
        response.raise_for_status()
        result = response.json()

        st.success("Prediction successful!")
        st.metric(
            "Predicted House Value",
            f"${result['prediction']:.4f} × 100,000"
        )
        st.write("Model Version:", result["model_version"])

    except requests.RequestException as error:
        st.error(f"Prediction failed: {error}")

st.divider()

# Batch statistics
st.subheader("Batch Scoring Statistics")

if st.button("Refresh Batch Statistics"):
    try:
        response = requests.get(f"{API_URL}/stats", timeout=5)
        response.raise_for_status()
        stats = response.json()

        c1, c2, c3 = st.columns(3)
        c1.metric("Records Scored", stats["record_count"])
        c2.metric("Mean Prediction", round(stats["mean_prediction"], 4))
        c3.metric("Extreme Predictions", stats["extreme_prediction_count"])

        st.write("Batch Model Version:", stats["model_version"])
        st.write("Generated At:", stats["generated_at"])

    except requests.RequestException as error:
        st.error(f"Could not load statistics: {error}")

st.divider()

# Reload model
st.subheader("Model Management")

if st.button("Reload Champion Model"):
    try:
        response = requests.post(f"{API_URL}/model/reload", timeout=10)
        response.raise_for_status()
        st.success(response.json()["message"])
        st.write("Current Model Version:", response.json()["model_version"])

    except requests.RequestException as error:
        st.error(f"Model reload failed: {error}")
