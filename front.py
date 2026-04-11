import streamlit as st
import pandas as pd
import requests
from matplotlib import pyplot as plt
import seaborn as sns

API_URL = "http://127.0.0.1:3000"  # Your Axum API

st.title("ML API Frontend with CSV Feature Selection")

if "file_name" not in st.session_state:
    st.session_state.file_name = None

# ---------- Health Check ----------
if st.button("Check API Health"):
    try:
        res = requests.get(f"{API_URL}/health")
        st.success(f"API Health: {res.text}")
    except Exception as e:
        st.error(f"Error connecting to API: {e}")

# ---------- File Upload ----------
st.header("Upload CSV File")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
if uploaded_file:
    # Preview CSV
    df = pd.read_csv(uploaded_file)
    st.subheader("CSV Preview")
    st.dataframe(df.head())

    uploaded_file.seek(0)  # Reset file pointer to the beginning before uploading

    try:
        res = requests.post(
            f"{API_URL}/upload",
            files={"file": (uploaded_file.name, uploaded_file, "text/csv")}
        )
        json_res = res.json()
        if res.status_code == 200:
            st.success(json_res["message"])
            st.write(f"File saved at: {json_res['file_path']}")
            st.session_state.file_name = json_res["file_path"]
        else:
            st.error(json_res.get("message", "Upload failed"))
    except Exception as e:
        st.error(f"Error uploading file: {e}")

    # Let user select columns to use as features
    st.subheader("Select Feature Columns")
    feature_columns = st.multiselect("Pick columns to use as features", df.select_dtypes(include='number').columns.tolist())

    # Let user select target column
    st.subheader("Select Target Column")
    target_column = st.selectbox("Pick a target column", [col for col in df.select_dtypes(include='number').columns.tolist() if col not in feature_columns])

    # Input row values for prediction
    if feature_columns and target_column:
        st.subheader("Enter Row Values for Prediction")
        row_values = {}
        cols = st.columns(min(len(feature_columns), 4))
        for i, col in enumerate(feature_columns):
            col_min = float(df[col].min())
            col_max = float(df[col].max())
            col_mean = float(df[col].mean())
            row_values[col] = cols[i % len(cols)].number_input(
                col,
                value=col_mean,
                format="%.4f",
                key=f"row_input_{col}"
            )

        # Button to send selected features for prediction
        if st.button("Predict with Selected Features"):
            row = [row_values[col] for col in feature_columns]
            payload = {
                "features": feature_columns,
                "target": target_column,
                "file_name": st.session_state.file_name,
                "row": row
            }

            res = requests.post(f"{API_URL}/predict", json=payload)
            if res.status_code == 200:
                result = res.json()
                st.subheader("Prediction")
                st.success(f"Predicted value: **{result['prediction'][0]:.4f}**")

                st.subheader("Model Metrics (on test set)")
                st.write(f"MSE: {result['metrics'][0]:.4f}")
                st.write(f"R2:  {result['metrics'][1]:.4f}")
                st.write(f"MAE: {result['metrics'][2]:.4f}")
            else:
                st.error(f"Prediction failed: {res.text}")
    else:
        st.info("Select at least one feature column and a target column to enter prediction values.")