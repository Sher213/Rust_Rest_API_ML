use axum::{
    extract::Multipart,
    response::IntoResponse,
    Json,
    Router, routing::{get, post}
};
use serde::{Serialize, Deserialize};
use reqwest::Client;
use tokio::io::AsyncWriteExt;
use uuid::Uuid;
use std::path::Path;

#[derive(Deserialize, Serialize)]
struct PredictRequest {
    features: Vec<String>,
    target: String,
    file_name: Option<String>,
    row: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct MLPredictionResponse {
    prediction: Vec<f64>,
    mse: f64,
    r2: f64,
    mae: f64,
}

#[derive(Serialize)]
pub struct FileUploadResponse {
    message: String,
    file_path: String,
}

#[derive(Serialize)]
pub struct MessageResponse {
    message: String,
}

#[derive(Serialize)]
struct ApiResponse {
    prediction: Vec<f64>,
    metrics: Vec<f64>,
}

#[tokio::main]
async fn main() {
    let app = Router::new()
        .route("/", get(|| async { "Welcome to the ML API" }))
        .route("/health", get(health_handler))
        .route("/upload", post(upload_handler))
        .route("/predict", post(predict_handler));

    let listener = tokio::net::TcpListener::bind("0.0.0.0:3000").await.unwrap();
    
    axum::serve(listener, app)
        .await
        .unwrap();
}

async fn health_handler() -> &'static str {
    "OK"
}

async fn upload_handler(mut multipart: Multipart) -> impl IntoResponse {
    // Now that the feature is on, 'multipart' is recognized!
    while let Ok(Some(field)) = multipart.next_field().await {
        let file_name = field.file_name()
            .map(|name| name.to_string())
            .unwrap_or_else(|| "file.csv".to_string());

        let unique_name = format!("{}_{}", Uuid::new_v4(), file_name);
        let upload_dir = "../uploads";

        if !Path::new(upload_dir).exists() {
            tokio::fs::create_dir(upload_dir).await.unwrap();
        }

        let file_path = format!("{}/{}", upload_dir, unique_name);
        let mut file = tokio::fs::File::create(&file_path).await.unwrap();

        // With the feature enabled, this type hint works perfectly
        let data = field.bytes().await.unwrap();
        file.write_all(&data).await.unwrap();

        return Json(FileUploadResponse {
            message: "File uploaded successfully".to_string(),
            file_path,
        });
    }

    Json(FileUploadResponse {
        message: "No file uploaded".to_string(),
        file_path: "".to_string(),
    })
}

async fn predict_handler(Json(payload): Json<PredictRequest>,) -> impl IntoResponse {
    
    let client = Client::new();

    let response = client
    .post("http://127.0.0.1:8000/predict")
    .json(&payload)
    .send()
    .await
    .unwrap()
    .json::<MLPredictionResponse>()
    .await
    .unwrap();

    return Json(ApiResponse {
        prediction: response.prediction,
        metrics: vec![ response.mse, response.r2, response.mae],
    });
}