import streamlit as st
import pandas as pd
import joblib

st.title("🚗 EV Charging Station Analytics")

# Load trained model
model = joblib.load("wait_time_model.pkl")

st.header("Enter Charging Station Details")

power_output_kw = st.number_input("Power Output (kW)", 0.0, 500.0, 150.0)
ports_total = st.number_input("Total Ports", 1, 50, 8)
ports_available = st.number_input("Available Ports", 0, 50, 2)
ports_occupied = st.number_input("Occupied Ports", 0, 50, 6)
utilization_rate = st.slider("Utilization Rate (%)", 0, 100, 75)
temperature_f = st.number_input("Temperature (F)", 0.0, 120.0, 75.0)
traffic_congestion_index = st.slider("Traffic Congestion", 0, 100, 65)
is_weekend = st.selectbox("Weekend?", [0, 1])
is_peak_hour = st.selectbox("Peak Hour?", [0, 1])
hour_of_day = st.slider("Hour of Day", 0, 23, 18)
day_of_week = st.slider("Day of Week", 0, 6, 5)
month = st.slider("Month", 1, 12, 6)

if st.button("Predict Wait Time"):

    data = pd.DataFrame({
        'timestamp':[0],
        'station_id':[0],
        'station_name':[0],
        'network':[0],
        'city':[0],
        'state':[0],
        'latitude':[0],
        'longitude':[0],
        'location_type':[0],
        'charger_type':[0],
        'power_output_kw':[power_output_kw],
        'amenities_nearby':[0],
        'ports_total':[ports_total],
        'ports_available':[ports_available],
        'ports_occupied':[ports_occupied],
        'ports_out_of_service':[0],
        'utilization_rate':[utilization_rate],
        'station_status':[0],
        'avg_session_duration_mins':[30],
        'current_price':[0.5],
        'pricing_type':[0],
        'temperature_f':[temperature_f],
        'precipitation_mm':[0],
        'weather_condition':[0],
        'gas_price_per_gallon':[3.5],
        'traffic_congestion_index':[traffic_congestion_index],
        'local_event':[0],
        'is_weekend':[is_weekend],
        'is_peak_hour':[is_peak_hour],
        'hour_of_day':[hour_of_day],
        'day_of_week':[day_of_week],
        'month':[month]
    })

    prediction = model.predict(data)

    st.success(
        f"Estimated Wait Time: {prediction[0]:.2f} minutes"
    )