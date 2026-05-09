# TODO: Build an interactive Streamlit dashboard for churn prediction.
# Planned sections:
#   - Sidebar: user inputs customer features via sliders/dropdowns
#   - Main panel tab 1 — Prediction: show churn probability and risk level
#   - Main panel tab 2 — EDA: display pre-generated charts from visuals/
#   - Main panel tab 3 — SHAP: waterfall chart for the live prediction
#   - Load model from models/ at startup (cached with @st.cache_resource)

import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")

st.title("Customer Churn Prediction")
st.write("Dashboard coming soon — model and visuals not yet built.")

# TODO: implement sidebar inputs, prediction logic, and visualisation tabs
