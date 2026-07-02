mod routes;
mod state;

use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use rust_embed::Embed;

#[derive(Embed)]
#[folder = "../dist/"]
struct Assets;

async fn index_handler() -> Result<Response, StatusCode> {
    Assets::get("index.html")
        .map(|content| {
            let mime = mime_guess::from_path("index.html")
                .first_or_octet_stream()
                .to_string();
            (
                [(header::CONTENT_TYPE, mime)],
                content.data.to_vec(),
            )
                .into_response()
        })
        .ok_or(StatusCode::NOT_FOUND)
}

#[tokio::main]
async fn main() {
    let state = state::AppState::new();

    let app = Router::new()
        .route("/", get(index_handler))
        .route("/api/health", get(routes::health))
        .route("/api/browse", get(routes::browse))
        .route("/api/process", post(routes::process))
        .route("/api/stop", post(routes::stop))
        .route("/api/events", get(routes::sse_handler))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:3000")
        .await
        .expect("Failed to bind to 127.0.0.1:3000");

    println!("FileRenamerTool web server running at http://127.0.0.1:3000");

    let _ = open::that("http://127.0.0.1:3000");

    axum::serve(listener, app)
        .await
        .expect("Server error");
}
