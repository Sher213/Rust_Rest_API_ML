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

    # Let user select columns to use as features
    st.subheader("Select Target Column")
    target_column = st.selectbox("Pick a target column", [col for col in df.select_dtypes(include='number').columns.tolist() if col not in feature_columns])

    # Button to send selected features for prediction
    if st.button("Predict with Selected Features"):
        if feature_columns and target_column:
            # Convert selected columns to a list of lists (rows as feature arrays)
            features_list = df[feature_columns].columns.tolist()

            # Call the Axum /predict endpoint for each row
            predictions = []
            payload = {"features": features_list, "target": target_column, "file_name": st.session_state.file_name}

            res = requests.post(f"{API_URL}/predict", json=payload)
            if res.status_code == 200:
                predictions.append(res.json()["prediction"])
            else:
                st.error(f"Prediction failed for row {features_list}: {res.text}")

            st.subheader("Predictions")
            for i, pred in enumerate(predictions):
                st.write(f"Row {i}: {pred}")

            plt.figure(figsize=(10, 6))
            sns.histplot(predictions, kde=True)
            plt.title("Prediction Distribution")
            st.pyplot(plt)

            st.subheader("Metrics")
            st.write(f"MSE: {res.json()['metrics'][0]}")
            st.write(f"R2: {res.json()['metrics'][1]}")
            st.write(f"MAE: {res.json()['metrics'][2]}")
        else:
            st.warning("Please select at least one feature column")