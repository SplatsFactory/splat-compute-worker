//! Axum + Hyper HTTP/1.1 & HTTP/2 server (with optional pure-Rust `rustls` TLS)
//! implementing Splats Compute HTTP v1 verbatim.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::{BufReader, SeekFrom, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::header::{self, HeaderName, HeaderValue};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::response::Response;
use axum::routing::{get, post, put};
use axum::Router;
use bytes::Bytes;
use http_body_util::{BodyExt, Limited};
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as AutoConnBuilder;
use hyper_util::service::TowerToHyperService;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_rustls::TlsAcceptor;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

use splat_compute_core::protocol::{
    redact_secrets_in_json, utc_now_iso, JobState, MAX_JSON_BODY_BYTES, MAX_PUT_CHUNK_BYTES,
    PROTOCOL_VERSION,
};
use splat_compute_core::store::{ChunkUploadParams, JobQuery, JobStore, StoreError};

use crate::runners::JobRunner;

pub const DEFAULT_LOG_MAX_BYTES: u64 = 2 * 1024 * 1024; // 2 MiB
pub const DEFAULT_LOG_BACKUP_COUNT: usize = 3;

#[derive(Debug, Error)]
pub enum ServerError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("TLS configuration error: {0}")]
    Tls(String),
    #[error("Invalid bind address {0:?}: {1}")]
    Address(String, String),
}

// ---------------------------------------------------------------------------
// Rotating Structured JSONL Access Logger (zero secrets, 0600 + O_NOFOLLOW)
// ---------------------------------------------------------------------------

pub struct RotatingJsonlLogger {
    log_path: PathBuf,
    max_bytes: u64,
    backup_count: usize,
    lock: Mutex<()>,
}

impl RotatingJsonlLogger {
    pub fn new(log_path: PathBuf, max_bytes: u64, backup_count: usize) -> Self {
        Self {
            log_path,
            max_bytes: max_bytes.max(1024),
            backup_count: backup_count.max(1),
            lock: Mutex::new(()),
        }
    }

    pub fn write(&self, record: Value) {
        let safe = redact_secrets_in_json(&record);
        let mut obj = match safe {
            Value::Object(m) => m,
            other => {
                let mut m = serde_json::Map::new();
                m.insert("value".to_string(), other);
                m
            }
        };
        obj.insert("ts".to_string(), Value::String(utc_now_iso()));
        let Ok(mut line) = serde_json::to_string(&Value::Object(obj)) else {
            return;
        };
        line.push('\n');
        let raw = line.as_bytes();

        let _guard = self.lock.lock().unwrap();
        if let Some(parent) = self.log_path.parent() {
            if fs::create_dir_all(parent).is_err() {
                return;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
            }
        }

        if let Ok(meta) = fs::symlink_metadata(&self.log_path) {
            if meta.file_type().is_symlink() {
                return;
            }
            if meta.len().saturating_add(raw.len() as u64) > self.max_bytes {
                for idx in (1..self.backup_count).rev() {
                    let src = rotated_log_path(&self.log_path, idx);
                    let dst = rotated_log_path(&self.log_path, idx + 1);
                    if src.exists() {
                        let _ = replace_log_file(&src, &dst);
                    }
                }
                let first = rotated_log_path(&self.log_path, 1);
                let _ = replace_log_file(&self.log_path, &first);
            }
        }

        let mut opts = OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        if let Ok(mut file) = opts.open(&self.log_path) {
            let _ = file.write_all(raw);
        }
    }
}

fn rotated_log_path(base: &Path, idx: usize) -> PathBuf {
    let fname = base
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "bridge.jsonl".to_string());
    base.with_file_name(format!("{fname}.{idx}"))
}

fn replace_log_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    if dst.exists() {
        let _ = fs::remove_file(dst);
    }
    fs::rename(src, dst)
}

// ---------------------------------------------------------------------------
// Constant-Time Bearer Auth & Framing Validation
// ---------------------------------------------------------------------------

/// Constant-time bearer token check comparing SHA-256 digests so neither bytes nor length leak timing.
pub fn constant_time_token_eq(provided: &str, expected: &str) -> bool {
    let h1 = Sha256::digest(provided.as_bytes());
    let h2 = Sha256::digest(expected.as_bytes());
    bool::from(h1.as_slice().ct_eq(h2.as_slice())) && provided.len() == expected.len()
}

struct FramingError {
    status: StatusCode,
    error: &'static str,
    message: String,
}

impl FramingError {
    fn into_response(self) -> Response {
        json_response(
            self.status,
            json!({"error": self.error, "message": self.message}),
        )
    }
}

fn parse_and_validate_content_length(
    headers: &HeaderMap,
    max_bytes: usize,
) -> Result<Option<usize>, FramingError> {
    if headers.contains_key(header::TRANSFER_ENCODING) {
        return Err(FramingError {
            status: StatusCode::BAD_REQUEST,
            error: "unsupportedTransferEncoding",
            message: "Transfer-Encoding is not supported; send a single Content-Length header"
                .to_string(),
        });
    }

    let cl_values: Vec<&HeaderValue> = headers.get_all(header::CONTENT_LENGTH).iter().collect();
    if cl_values.len() > 1 {
        return Err(FramingError {
            status: StatusCode::BAD_REQUEST,
            error: "invalidContentLength",
            message: "Content-Length must be a single non-negative decimal integer".to_string(),
        });
    }
    if let Some(val) = cl_values.first() {
        let raw = val.to_str().map_err(|_| FramingError {
            status: StatusCode::BAD_REQUEST,
            error: "invalidContentLength",
            message: "Content-Length must be a single non-negative decimal integer".to_string(),
        })?;
        let trimmed = raw.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
            return Err(FramingError {
                status: StatusCode::BAD_REQUEST,
                error: "invalidContentLength",
                message: "Content-Length must be a single non-negative decimal integer".to_string(),
            });
        }
        let len: usize = trimmed.parse().map_err(|_| FramingError {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            error: "payloadTooLarge",
            message: format!("Request body exceeds maximum allowed size of {max_bytes} bytes"),
        })?;
        if len > max_bytes {
            return Err(FramingError {
                status: StatusCode::PAYLOAD_TOO_LARGE,
                error: "payloadTooLarge",
                message: format!("Request body exceeds maximum allowed size of {max_bytes} bytes"),
            });
        }
        return Ok(Some(len));
    }
    Ok(None)
}

async fn read_bounded_body(
    headers: &HeaderMap,
    body: Body,
    max_bytes: usize,
) -> Result<Bytes, FramingError> {
    let declared = parse_and_validate_content_length(headers, max_bytes)?;
    let collected = Limited::new(body, max_bytes)
        .collect()
        .await
        .map_err(|err| {
            let msg = err.to_string();
            if msg.contains("length limit exceeded") {
                FramingError {
                    status: StatusCode::PAYLOAD_TOO_LARGE,
                    error: "payloadTooLarge",
                    message: format!(
                        "Request body exceeds maximum allowed size of {max_bytes} bytes"
                    ),
                }
            } else {
                FramingError {
                    status: StatusCode::BAD_REQUEST,
                    error: "incompleteBody",
                    message: "Incomplete request body".to_string(),
                }
            }
        })?
        .to_bytes();

    if let Some(expected) = declared {
        if collected.len() != expected {
            return Err(FramingError {
                status: StatusCode::BAD_REQUEST,
                error: "incompleteBody",
                message: "Incomplete request body".to_string(),
            });
        }
    }
    if collected.len() > max_bytes {
        return Err(FramingError {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            error: "payloadTooLarge",
            message: format!("Request body exceeds maximum allowed size of {max_bytes} bytes"),
        });
    }
    Ok(collected)
}

fn json_response(status: StatusCode, payload: Value) -> Response {
    let body = serde_json::to_vec(&payload).unwrap_or_else(|_| b"{}".to_vec());
    let mut resp = Response::new(Body::from(body));
    *resp.status_mut() = status;
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json; charset=utf-8"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

// ---------------------------------------------------------------------------
// Shared AppState & Router
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct AppState {
    pub store: Arc<JobStore>,
    pub runner: Arc<dyn JobRunner>,
    pub bearer_token: Option<String>,
    pub worker_id: String,
    pub heartbeat_interval: Duration,
    pub logger: Arc<RotatingJsonlLogger>,
}

impl AppState {
    fn check_auth(&self, headers: &HeaderMap) -> Result<(), Response> {
        let Some(ref expected) = self.bearer_token else {
            return Ok(());
        };
        if expected.is_empty() {
            return Ok(());
        }
        let auth = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if let Some(rest) = auth.strip_prefix("Bearer ") {
            if constant_time_token_eq(rest.trim(), expected) {
                return Ok(());
            }
            return Err(json_response(
                StatusCode::UNAUTHORIZED,
                json!({"error": "unauthorized", "message": "Invalid bearer token"}),
            ));
        }
        Err(json_response(
            StatusCode::UNAUTHORIZED,
            json!({"error": "unauthorized", "message": "Missing bearer token"}),
        ))
    }

    fn log_request(&self, method: &Method, path: &str, status: StatusCode, started: Instant) {
        let duration_ms = ((started.elapsed().as_secs_f64() * 1000.0) * 100.0).round() / 100.0;
        self.logger.write(json!({
            "event": "http_request",
            "method": method.as_str(),
            "path": path,
            "status": status.as_u16(),
            "durationMs": duration_ms,
        }));
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/health", get(handle_health))
        .route("/v1/status", get(handle_status))
        .route("/v1/jobs", post(handle_create_job).get(handle_list_jobs))
        .route("/v1/jobs/{job_id}", get(handle_get_job))
        .route("/v1/jobs/{job_id}/files", put(handle_put_file))
        .route("/v1/jobs/{job_id}/start", post(handle_start_job))
        .route("/v1/jobs/{job_id}/cancel", post(handle_cancel_job))
        .route("/v1/jobs/{job_id}/events", get(handle_sse_events))
        .route(
            "/v1/jobs/{job_id}/artifacts/{artifact_id}",
            get(handle_artifact_download),
        )
        .fallback(handle_not_found)
        .with_state(state)
}

async fn handle_health(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let resp = match parse_and_validate_content_length(req.headers(), 0) {
        Err(fe) => fe.into_response(),
        Ok(_) => {
            let mut meta = state.runner.health_metadata();
            if let Some(obj) = meta.as_object_mut() {
                obj.entry("ok".to_string()).or_insert(json!(true));
                obj.insert("protocolVersion".to_string(), json!(PROTOCOL_VERSION));
                obj.insert("workerId".to_string(), json!(state.worker_id));
            }
            json_response(StatusCode::OK, meta)
        }
    };
    state.log_request(&method, &path, resp.status(), started);
    resp
}

async fn handle_status(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let resp = match parse_and_validate_content_length(req.headers(), 0) {
        Err(fe) => fe.into_response(),
        Ok(_) => match state.check_auth(req.headers()) {
            Err(unauth) => unauth,
            Ok(()) => json_response(StatusCode::OK, state.runner.status_metadata()),
        },
    };
    state.log_request(&method, &path, resp.status(), started);
    resp
}

async fn handle_create_job(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let resp = if let Err(unauth) = state.check_auth(req.headers()) {
        unauth
    } else {
        let (parts, body) = req.into_parts();
        match read_bounded_body(&parts.headers, body, MAX_JSON_BODY_BYTES).await {
            Err(fe) => fe.into_response(),
            Ok(bytes) => {
                let payload_res: Result<Value, String> = if bytes.is_empty() {
                    Ok(json!({}))
                } else {
                    serde_json::from_slice::<Value>(&bytes)
                        .map_err(|_| "Invalid JSON request body".to_string())
                        .and_then(|v| {
                            if v.is_object() {
                                Ok(v)
                            } else {
                                Err("JSON body must be an object".to_string())
                            }
                        })
                };
                match payload_res {
                    Err(msg) => json_response(
                        StatusCode::BAD_REQUEST,
                        json!({"error": "invalidSubmission", "message": msg}),
                    ),
                    Ok(payload) => {
                        let allowed = state.runner.enabled_refine_models();
                        match state.store.create_or_get_job(&payload, Some(&allowed)) {
                            Ok((rec, created)) => json_response(
                                if created {
                                    StatusCode::CREATED
                                } else {
                                    StatusCode::OK
                                },
                                state.store.creation_response(&rec),
                            ),
                            Err(StoreError::Conflict(msg)) => json_response(
                                StatusCode::CONFLICT,
                                json!({"error": "jobConflict", "message": msg}),
                            ),
                            Err(StoreError::StorageQuota(msg)) => json_response(
                                StatusCode::INSUFFICIENT_STORAGE,
                                json!({"error": "insufficientStorage", "message": msg}),
                            ),
                            Err(StoreError::Validation(msg)) => json_response(
                                StatusCode::BAD_REQUEST,
                                json!({"error": "invalidSubmission", "message": msg}),
                            ),
                            Err(other) => {
                                state.logger.write(json!({
                                    "event": "http_error",
                                    "method": method.as_str(),
                                    "path": path,
                                    "errorType": format!("{other:?}"),
                                }));
                                json_response(
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    json!({"error": "internalError", "message": "Internal server error"}),
                                )
                            }
                        }
                    }
                }
            }
        }
    };
    state.log_request(&method, &path, resp.status(), started);
    resp
}

async fn handle_list_jobs(
    State(state): State<Arc<AppState>>,
    Query(params): Query<HashMap<String, String>>,
    req: Request,
) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let resp = match parse_and_validate_content_length(req.headers(), 0) {
        Err(fe) => fe.into_response(),
        Ok(_) => match state.check_auth(req.headers()) {
            Err(unauth) => unauth,
            Ok(()) => {
                let runs_product_loop = params.get("runsProductLoop").map(|v| {
                    matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes")
                });
                let include_refine = params
                    .get("includeRefine")
                    .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                    .unwrap_or(false);
                let query = JobQuery {
                    attempt_id: params.get("attemptId").cloned(),
                    source_capture_id: params.get("sourceCaptureId").cloned(),
                    capture_session_id: params.get("captureSessionId").cloned(),
                    runs_product_loop,
                    stage: params.get("stage").cloned(),
                    include_refine,
                };
                let jobs = state.store.query_jobs(&query);
                json_response(StatusCode::OK, json!({ "jobs": jobs }))
            }
        },
    };
    state.log_request(&method, &path, resp.status(), started);
    resp
}

async fn handle_get_job(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
    req: Request,
) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let resp = match parse_and_validate_content_length(req.headers(), 0) {
        Err(fe) => fe.into_response(),
        Ok(_) => match state.check_auth(req.headers()) {
            Err(unauth) => unauth,
            Ok(()) => match state.store.get_job(&job_id) {
                None => json_response(StatusCode::NOT_FOUND, json!({"error": "unknownJob"})),
                Some(rec) => json_response(StatusCode::OK, state.store.status_json(&rec)),
            },
        },
    };
    state.log_request(&method, &path, resp.status(), started);
    resp
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> &'a str {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .unwrap_or("")
}

async fn handle_put_file(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
    req: Request,
) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let resp = if let Err(unauth) = state.check_auth(req.headers()) {
        unauth
    } else {
        let (parts, body) = req.into_parts();
        match read_bounded_body(&parts.headers, body, MAX_PUT_CHUNK_BYTES).await {
            Err(fe) => fe.into_response(),
            Ok(data) => {
                let role = header_str(&parts.headers, "x-splat-role").to_string();
                let rel_path = header_str(&parts.headers, "x-splat-relative-path").to_string();
                let offset_parsed = header_str(&parts.headers, "x-splat-offset").parse::<i64>();
                let total_parsed =
                    header_str(&parts.headers, "x-splat-total-bytes").parse::<i64>();
                let expected_sha = header_str(&parts.headers, "x-splat-file-sha256").to_string();
                let is_final = matches!(
                    header_str(&parts.headers, "x-splat-is-final")
                        .to_ascii_lowercase()
                        .as_str(),
                    "1" | "true" | "yes"
                );

                match (offset_parsed, total_parsed) {
                    (Ok(offset), Ok(total_bytes)) if offset >= 0 && total_bytes >= 0 => {
                        let store = state.store.clone();
                        let res = tokio::task::spawn_blocking(move || {
                            store.receive_file_chunk(ChunkUploadParams {
                                job_id: &job_id,
                                role: &role,
                                relative_path: &rel_path,
                                offset: offset as u64,
                                total_bytes: total_bytes as u64,
                                expected_sha256: &expected_sha,
                                is_final,
                                data: &data,
                            })
                        })
                        .await;
                        match res {
                            Ok(Ok(upload_res)) => {
                                json_response(StatusCode::OK, json!(upload_res))
                            }
                            Ok(Err(StoreError::NotFound(_))) => {
                                json_response(StatusCode::NOT_FOUND, json!({"error": "unknownJob"}))
                            }
                            Ok(Err(StoreError::StorageQuota(msg))) => json_response(
                                StatusCode::INSUFFICIENT_STORAGE,
                                json!({"error": "insufficientStorage", "message": msg}),
                            ),
                            Ok(Err(StoreError::Validation(msg))) => json_response(
                                StatusCode::BAD_REQUEST,
                                json!({"error": "transferFailed", "message": msg}),
                            ),
                            Ok(Err(StoreError::InvalidState(msg))) => json_response(
                                StatusCode::CONFLICT,
                                json!({"error": "invalidState", "message": msg}),
                            ),
                            _ => json_response(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                json!({"error": "internalError", "message": "Internal server error"}),
                            ),
                        }
                    }
                    _ => json_response(
                        StatusCode::BAD_REQUEST,
                        json!({"error": "transferFailed", "message": "X-Splat-Offset and X-Splat-Total-Bytes must be non-negative integers"}),
                    ),
                }
            }
        }
    };
    state.log_request(&method, &path, resp.status(), started);
    resp
}

async fn handle_start_job(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
    req: Request,
) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let resp = if let Err(unauth) = state.check_auth(req.headers()) {
        unauth
    } else {
        let (parts, body) = req.into_parts();
        match read_bounded_body(&parts.headers, body, MAX_JSON_BODY_BYTES).await {
            Err(fe) => fe.into_response(),
            Ok(_) => match state.store.get_job(&job_id) {
                None => json_response(StatusCode::NOT_FOUND, json!({"error": "unknownJob"})),
                Some(rec) => {
                    let missing = rec.missing_files();
                    if !missing.is_empty() {
                        json_response(
                            StatusCode::CONFLICT,
                            json!({
                                "error": "missingFiles",
                                "message": format!("{} declared file(s) have not finished uploading", missing.len()),
                                "missingFiles": missing,
                            }),
                        )
                    } else {
                        if rec.state == JobState::Uploading {
                            state.runner.start(job_id.clone());
                        }
                        let current = state.store.get_job(&job_id).unwrap_or(rec);
                        json_response(StatusCode::OK, state.store.status_json(&current))
                    }
                }
            },
        }
    };
    state.log_request(&method, &path, resp.status(), started);
    resp
}

async fn handle_cancel_job(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
    req: Request,
) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let resp = if let Err(unauth) = state.check_auth(req.headers()) {
        unauth
    } else {
        let (parts, body) = req.into_parts();
        match read_bounded_body(&parts.headers, body, MAX_JSON_BODY_BYTES).await {
            Err(fe) => fe.into_response(),
            Ok(_) => match state.store.get_job(&job_id) {
                None => json_response(StatusCode::NOT_FOUND, json!({"error": "unknownJob"})),
                Some(rec) => {
                    if !rec.state.is_terminal() {
                        state.runner.cancel(&job_id);
                        if rec.state == JobState::Uploading {
                            let res = json!({
                                "status": "cancelled",
                                "message": "Cancelled",
                                "artifacts": [],
                            });
                            let _ = state.store.finish_job(
                                &job_id,
                                JobState::Cancelled,
                                json!({
                                    "kind": "cancelled",
                                    "phase": "cancelled",
                                    "detail": "Cancelled",
                                    "result": res,
                                }),
                                Some("Cancelled before execution started".to_string()),
                                Some(res),
                            );
                        }
                    }
                    let current = state.store.get_job(&job_id).unwrap_or(rec);
                    json_response(StatusCode::OK, state.store.status_json(&current))
                }
            },
        }
    };
    state.log_request(&method, &path, resp.status(), started);
    resp
}

async fn handle_sse_events(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
    Query(params): Query<HashMap<String, String>>,
    req: Request,
) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    if let Err(fe) = parse_and_validate_content_length(req.headers(), 0) {
        let r = fe.into_response();
        state.log_request(&method, &path, r.status(), started);
        return r;
    }
    if let Err(unauth) = state.check_auth(req.headers()) {
        state.log_request(&method, &path, unauth.status(), started);
        return unauth;
    }
    if state.store.get_job(&job_id).is_none() {
        let r = json_response(StatusCode::NOT_FOUND, json!({"error": "unknownJob"}));
        state.log_request(&method, &path, r.status(), started);
        return r;
    }

    let after_str = params
        .get("after")
        .map(String::as_str)
        .or_else(|| {
            req.headers()
                .get("last-event-id")
                .and_then(|v| v.to_str().ok())
        })
        .unwrap_or("0");
    let mut cursor: u64 = after_str.trim().parse::<u64>().unwrap_or(0);

    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
    let state_task = state.clone();
    let jid_task = job_id.clone();

    tokio::spawn(async move {
        loop {
            let (events, state_opt) = state_task
                .store
                .wait_for_events(&jid_task, cursor, state_task.heartbeat_interval)
                .await;

            if !events.is_empty() {
                let mut chunk = String::new();
                for ev in events {
                    let seq = ev.get("sequence").and_then(Value::as_u64).unwrap_or(cursor);
                    let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
                    chunk.push_str(&format!("id: {seq}\nevent: job_event\ndata: {data}\n\n"));
                    cursor = cursor.max(seq);
                }
                if tx.send(Ok(Bytes::from(chunk))).await.is_err() {
                    break;
                }
            } else {
                let state_str = state_opt.map(|s| s.as_str()).unwrap_or("unknown");
                let hb = json!({
                    "jobId": jid_task,
                    "state": state_str,
                    "lastEventSequence": cursor,
                    "timestamp": utc_now_iso(),
                });
                let frame = format!("event: heartbeat\ndata: {hb}\n\n");
                if tx.send(Ok(Bytes::from(frame))).await.is_err() {
                    break;
                }
            }

            if state_opt.map(|s| s.is_terminal()).unwrap_or(true) {
                if let Ok(tail) = state_task.store.read_events_after(&jid_task, cursor) {
                    if !tail.is_empty() {
                        let mut chunk = String::new();
                        for ev in tail {
                            let seq = ev.get("sequence").and_then(Value::as_u64).unwrap_or(cursor);
                            let data =
                                serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
                            chunk.push_str(&format!(
                                "id: {seq}\nevent: job_event\ndata: {data}\n\n"
                            ));
                            cursor = cursor.max(seq);
                        }
                        let _ = tx.send(Ok(Bytes::from(chunk))).await;
                    }
                }
                break;
            }
        }
        state_task.log_request(&method, &path, StatusCode::OK, started);
    });

    let stream = ReceiverStream::new(rx);
    let mut resp = Response::new(Body::from_stream(stream));
    *resp.status_mut() = StatusCode::OK;
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp
}

enum ParsedRange {
    Full,
    Partial { start: u64, end: u64 },
    Unsatisfiable,
}

fn parse_byte_range(range_header: Option<&str>, size: u64) -> ParsedRange {
    let Some(raw) = range_header else {
        return ParsedRange::Full;
    };
    let Some(spec_all) = raw.trim().strip_prefix("bytes=") else {
        return ParsedRange::Full;
    };
    if size == 0 {
        return ParsedRange::Unsatisfiable;
    }
    let first_spec = spec_all.split(',').next().unwrap_or("").trim();
    let Some((start_str, end_str)) = first_spec.split_once('-') else {
        return ParsedRange::Unsatisfiable;
    };
    let start_s = start_str.trim();
    let end_s = end_str.trim();

    if !start_s.is_empty() {
        let Ok(start) = start_s.parse::<u64>() else {
            return ParsedRange::Unsatisfiable;
        };
        let end = if end_s.is_empty() {
            size - 1
        } else {
            match end_s.parse::<u64>() {
                Ok(e) => e,
                Err(_) => return ParsedRange::Unsatisfiable,
            }
        };
        if start >= size || end < start {
            return ParsedRange::Unsatisfiable;
        }
        ParsedRange::Partial {
            start,
            end: end.min(size - 1),
        }
    } else {
        // Suffix byte range: `bytes=-N`
        let Ok(suffix) = end_s.parse::<u64>() else {
            return ParsedRange::Unsatisfiable;
        };
        if suffix == 0 {
            return ParsedRange::Unsatisfiable;
        }
        let start = size.saturating_sub(suffix);
        ParsedRange::Partial {
            start,
            end: size - 1,
        }
    }
}

async fn handle_artifact_download(
    State(state): State<Arc<AppState>>,
    AxumPath((job_id, artifact_id)): AxumPath<(String, String)>,
    req: Request,
) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    if let Err(fe) = parse_and_validate_content_length(req.headers(), 0) {
        let r = fe.into_response();
        state.log_request(&method, &path, r.status(), started);
        return r;
    }
    if let Err(unauth) = state.check_auth(req.headers()) {
        state.log_request(&method, &path, unauth.status(), started);
        return unauth;
    }

    let Some((meta, file_path)) = state.store.resolve_artifact_path(&job_id, &artifact_id) else {
        let r = json_response(StatusCode::NOT_FOUND, json!({"error": "unknownArtifact"}));
        state.log_request(&method, &path, r.status(), started);
        return r;
    };

    let Ok(file_meta) = tokio::fs::metadata(&file_path).await else {
        let r = json_response(StatusCode::NOT_FOUND, json!({"error": "unknownArtifact"}));
        state.log_request(&method, &path, r.status(), started);
        return r;
    };
    let size = file_meta.len();
    let range_hdr = req.headers().get(header::RANGE).and_then(|v| v.to_str().ok());

    let (start, length, status, content_range) = match parse_byte_range(range_hdr, size) {
        ParsedRange::Unsatisfiable => {
            let mut resp = Response::new(Body::empty());
            *resp.status_mut() = StatusCode::RANGE_NOT_SATISFIABLE;
            resp.headers_mut().insert(
                header::CONTENT_RANGE,
                HeaderValue::from_str(&format!("bytes */{size}")).unwrap(),
            );
            resp.headers_mut()
                .insert(header::CONTENT_LENGTH, HeaderValue::from_static("0"));
            state.log_request(&method, &path, resp.status(), started);
            return resp;
        }
        ParsedRange::Full => (0u64, size, StatusCode::OK, None),
        ParsedRange::Partial { start, end } => (
            start,
            end - start + 1,
            StatusCode::PARTIAL_CONTENT,
            Some(format!("bytes {start}-{end}/{size}")),
        ),
    };

    let body = if length == 0 {
        Body::empty()
    } else {
        let Ok(mut file) = tokio::fs::File::open(&file_path).await else {
            let r = json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error": "internalError", "message": "Internal server error"}),
            );
            state.log_request(&method, &path, r.status(), started);
            return r;
        };
        if start > 0 && file.seek(SeekFrom::Start(start)).await.is_err() {
            let r = json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error": "internalError", "message": "Internal server error"}),
            );
            state.log_request(&method, &path, r.status(), started);
            return r;
        }
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(8);
        tokio::spawn(async move {
            let mut remaining = length;
            let mut buf = vec![0u8; 256 * 1024];
            while remaining > 0 {
                let to_read = (buf.len() as u64).min(remaining) as usize;
                match file.read(&mut buf[..to_read]).await {
                    Ok(0) => break,
                    Ok(n) => {
                        remaining -= n as u64;
                        if tx.send(Ok(Bytes::copy_from_slice(&buf[..n]))).await.is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(Err(err)).await;
                        break;
                    }
                }
            }
        });
        Body::from_stream(ReceiverStream::new(rx))
    };

    let mut resp = Response::new(body);
    *resp.status_mut() = status;
    let headers = resp.headers_mut();
    if let Ok(ct) = HeaderValue::from_str(&meta.content_type) {
        headers.insert(header::CONTENT_TYPE, ct);
    }
    headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{}\"", meta.sha256)) {
        headers.insert(header::ETAG, etag);
    }
    if let Ok(sha_hdr) = HeaderValue::from_str(&meta.sha256) {
        headers.insert(HeaderName::from_static("x-splat-sha256"), sha_hdr);
    }
    if let Ok(cl) = HeaderValue::from_str(&length.to_string()) {
        headers.insert(header::CONTENT_LENGTH, cl);
    }
    if let Some(cr) = content_range {
        if let Ok(cr_val) = HeaderValue::from_str(&cr) {
            headers.insert(header::CONTENT_RANGE, cr_val);
        }
    }
    state.log_request(&method, &path, status, started);
    resp
}

async fn handle_not_found(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    let resp = match state.check_auth(req.headers()) {
        Err(unauth) => unauth,
        Ok(()) => json_response(StatusCode::NOT_FOUND, json!({"error": "notFound"})),
    };
    state.log_request(&method, &path, resp.status(), started);
    resp
}

// ---------------------------------------------------------------------------
// Server Binding & TLS (`rustls` + pure-Rust `rustls-rustcrypto`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub bearer_token: Option<String>,
    pub worker_id: Option<String>,
    pub heartbeat_interval: Duration,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub log_path: Option<PathBuf>,
}

pub fn load_tls_acceptor(cert_path: &Path, key_path: &Path) -> Result<TlsAcceptor, ServerError> {
    let cert_file = File::open(cert_path)
        .map_err(|e| ServerError::Tls(format!("Failed to open TLS cert {cert_path:?}: {e}")))?;
    let mut cert_reader = BufReader::new(cert_file);
    let certs: Vec<_> = rustls_pemfile::certs(&mut cert_reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| ServerError::Tls(format!("Failed to parse TLS cert PEM: {e}")))?;
    if certs.is_empty() {
        return Err(ServerError::Tls(
            "TLS certificate file contains no PEM certificates".to_string(),
        ));
    }

    let key_file = File::open(key_path)
        .map_err(|e| ServerError::Tls(format!("Failed to open TLS key {key_path:?}: {e}")))?;
    let mut key_reader = BufReader::new(key_file);
    let private_key = rustls_pemfile::private_key(&mut key_reader)
        .map_err(|e| ServerError::Tls(format!("Failed to parse TLS private key PEM: {e}")))?
        .ok_or_else(|| {
            ServerError::Tls("TLS key file contains no PEM private key".to_string())
        })?;

    let provider = Arc::new(rustls_rustcrypto::provider());
    let mut tls_cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| ServerError::Tls(format!("TLS protocol setup failed: {e}")))?
        .with_no_client_auth()
        .with_single_cert(certs, private_key)
        .map_err(|e| ServerError::Tls(format!("Invalid TLS cert/key pair: {e}")))?;
    tls_cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];

    Ok(TlsAcceptor::from(Arc::new(tls_cfg)))
}

pub struct BoundServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    router: Router,
    tls: Option<TlsAcceptor>,
    state: Arc<AppState>,
}

impl BoundServer {
    pub async fn bind(
        config: ServerConfig,
        store: Arc<JobStore>,
        runner: Arc<dyn JobRunner>,
    ) -> Result<Self, ServerError> {
        let tls = match (&config.tls_cert, &config.tls_key) {
            (Some(cert), Some(key)) => Some(load_tls_acceptor(cert, key)?),
            (None, None) => None,
            _ => {
                return Err(ServerError::Tls(
                    "Both --tls-cert and --tls-key must be supplied together".to_string(),
                ));
            }
        };

        let log_path = config
            .log_path
            .unwrap_or_else(|| store.data_dir().join("logs").join("bridge.jsonl"));
        let logger = Arc::new(RotatingJsonlLogger::new(
            log_path,
            DEFAULT_LOG_MAX_BYTES,
            DEFAULT_LOG_BACKUP_COUNT,
        ));
        let logger_cb = logger.clone();
        runner.set_log_callback(Arc::new(move |val| logger_cb.write(val)));

        let worker_id = config
            .worker_id
            .unwrap_or_else(|| format!("worker-{}", &Uuid::new_v4().simple().to_string()[..10]));

        let state = Arc::new(AppState {
            store,
            runner,
            bearer_token: config.bearer_token,
            worker_id,
            heartbeat_interval: config.heartbeat_interval,
            logger,
        });
        let router = build_router(state.clone());

        let bind_str = if config.host.contains(':') && !config.host.starts_with('[') {
            format!("[{}]:{}", config.host, config.port)
        } else {
            format!("{}:{}", config.host, config.port)
        };
        let listener = TcpListener::bind(&bind_str)
            .await
            .map_err(|e| ServerError::Address(bind_str, e.to_string()))?;
        let local_addr = listener.local_addr()?;

        Ok(Self {
            listener,
            local_addr,
            router,
            tls,
            state,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn is_tls(&self) -> bool {
        self.tls.is_some()
    }

    pub fn state(&self) -> &Arc<AppState> {
        &self.state
    }

    pub async fn serve_until<F>(self, shutdown: F) -> Result<(), ServerError>
    where
        F: Future<Output = ()> + Send,
    {
        tokio::pin!(shutdown);
        loop {
            tokio::select! {
                _ = &mut shutdown => {
                    break;
                }
                accept_res = self.listener.accept() => {
                    let Ok((stream, _peer)) = accept_res else {
                        continue;
                    };
                    let router = self.router.clone();
                    let tls = self.tls.clone();
                    tokio::spawn(async move {
                        let service = TowerToHyperService::new(router);
                        let builder = AutoConnBuilder::new(TokioExecutor::new());
                        match tls {
                            Some(acceptor) => {
                                if let Ok(tls_stream) = acceptor.accept(stream).await {
                                    let _ = builder
                                        .serve_connection_with_upgrades(TokioIo::new(tls_stream), service)
                                        .await;
                                }
                            }
                            None => {
                                let _ = builder
                                    .serve_connection_with_upgrades(TokioIo::new(stream), service)
                                    .await;
                            }
                        }
                    });
                }
            }
        }
        self.state.runner.shutdown().await;
        Ok(())
    }
}
