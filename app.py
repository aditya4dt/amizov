from datetime import datetime
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "best_model.pkl"

VEHICLE_OPTIONS = ["bicycle", "motorcycle", "scooter", "van"]
WEATHER_OPTIONS = ["Sunny", "Fog", "Windy", "Cloudy", "Stormy", "Sandstorms"]
TRAFFIC_OPTIONS = ["Low", "Medium", "High", "Jam"]
AREA_OPTIONS = ["Urban", "Semi-Urban", "Metropolitian", "Other"]
CATEGORY_OPTIONS = [
    "Apparel",
    "Books",
    "Clothing",
    "Cosmetics",
    "Electronics",
    "Grocery",
    "Home",
    "Jewelry",
    "Kitchen",
    "Outdoors",
    "Pet Supplies",
    "Shoes",
    "Skincare",
    "Snacks",
    "Sports",
    "Toys",
]


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(
            f"Model file `{MODEL_PATH.name}` not found. "
            "Please run `python train.py` first to train and save the model."
        )
        st.stop()
    return joblib.load(MODEL_PATH)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return r * (2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a)))


st.set_page_config(page_title="Amazon Delivery Time Prediction", page_icon="🚚")
st.title("🚚 Amazon Delivery Time Prediction")
st.caption("Predict delivery time using the locally trained scikit-learn preprocessing & regression pipeline.")

model = load_model()

# ----------- Inputs -----------
col1, col2 = st.columns(2)

with col1:
    agent_age = st.number_input("Agent Age", min_value=18, max_value=70, value=30)
    agent_rating = st.slider("Agent Rating", 1.0, 5.0, 4.5, step=0.1)
    store_lat = st.number_input("Store Latitude", value=28.6139, format="%.4f")
    store_long = st.number_input("Store Longitude", value=77.2090, format="%.4f")
    drop_lat = st.number_input("Drop Latitude", value=28.7041, format="%.4f")
    drop_long = st.number_input("Drop Longitude", value=77.1025, format="%.4f")

with col2:
    vehicle = st.selectbox("Vehicle", VEHICLE_OPTIONS)
    weather = st.selectbox("Weather", WEATHER_OPTIONS)
    traffic = st.selectbox("Traffic", TRAFFIC_OPTIONS)
    area = st.selectbox("Area", AREA_OPTIONS)
    category = st.selectbox("Category", CATEGORY_OPTIONS)
    order_date = st.date_input("Order Date")
    order_time = st.time_input("Order Time")

# ----------- Feature Engineering -----------
order_datetime = datetime.combine(order_date, order_time)
order_month = order_datetime.month
order_day = order_datetime.day
distance_km = haversine_km(store_lat, store_long, drop_lat, drop_long)

st.info(f"Calculated Haversine Distance: **{distance_km:.2f} km**")

input_df = pd.DataFrame(
    [
        {
            "Agent_Age": agent_age,
            "Agent_Rating": agent_rating,
            "Store_Latitude": store_lat,
            "Store_Longitude": store_long,
            "Drop_Latitude": drop_lat,
            "Drop_Longitude": drop_long,
            "Order_Month": order_month,
            "Order_Day": order_day,
            "Distance_km": distance_km,
            "Vehicle": vehicle,
            "Weather": weather,
            "Traffic": traffic,
            "Area": area,
            "Category": category,
        }
    ]
)

# ----------- Prediction -----------
if st.button("Predict Delivery Time", type="primary"):
    prediction = model.predict(input_df)[0]
    st.success(f"Estimated Delivery Time: **{prediction:.2f} minutes**")
