from fastapi import FastAPI, Request

# Core libraries
import numpy as np
import pandas as pd

# Scikit-learn
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Optional: for scaling features if needed
from sklearn.preprocessing import StandardScaler

app = FastAPI()

@app.post("/predict")
async def predict(request: Request):
    data = await request.json()
    file_name = data['file_name']
    features = data['features']
    target = data['target']
    row = data.get('row')  # list of floats for the input row

    df = pd.read_csv(f"uploads/{file_name}")

    df = df.fillna(df.mean(numeric_only=True))

    X = df[features]
    y = df[target]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    # Compute metrics on the test set
    test_predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, test_predictions)
    r2 = r2_score(y_test, test_predictions)
    mae = mean_absolute_error(y_test, test_predictions)

    # Predict on the provided input row
    row_array = np.array(row).reshape(1, -1)
    row_scaled = scaler.transform(row_array)
    row_prediction = model.predict(row_scaled)

    print(f"Row prediction: {row_prediction[0]}")
    print(f"MSE: {mse}, R2: {r2}, MAE: {mae}")

    return {
        "prediction": row_prediction.tolist(),
        "mse": mse,
        "r2": r2,
        "mae": mae
    }