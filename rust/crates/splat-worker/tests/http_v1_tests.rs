//! Comprehensive live localhost HTTP v1, SSE, Range, security, subprocess supervision,
//! kernel runner, and CLI integration tests for `splat-worker`.

use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::process::Command as StdCommand;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::{HeaderMap, Method, Request, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;

use splat_compute_core::ply::validate_splat_ply_file;
use splat_compute_core::protocol::sha256_bytes;
use splat_compute_core::store::JobStore;

use splat_worker::gpu::parse_nvidia_smi_csv;
use splat_worker::http::{BoundServer, RotatingJsonlLogger, ServerConfig};
use splat_worker::runners::{
    JobRunner, KernelSubprocessRunner, MockRunner, NativeCliConfig, NativeCliRunner,
};
use splat_worker::supervisor::SupervisedChild;

struct TestServer {
    addr: SocketAddr,
    token: String,
    data_dir: std::path::PathBuf,
    _store: Arc<JobStore>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl TestServer {
    async fn start_mock(
        tmp: &TempDir,
        step_delay: Duration,
        heartbeat_interval: Duration,
        refine_models: Option<Vec<String>>,
    ) -> Self {
        let data_dir = tmp.path().join("worker-data");
        let store = Arc::new(JobStore::open_default(&data_dir).unwrap());
        let runner: Arc<dyn JobRunner> = Arc::new(MockRunner::new(
            store.clone(),
            step_delay,
            refine_models,
        ));
        Self::start_with_runner(data_dir, store, runner, heartbeat_interval).await
    }

    async fn start_with_runner(
        data_dir: std::path::PathBuf,
        store: Arc<JobStore>,
        runner: Arc<dyn JobRunner>,
        heartbeat_interval: Duration,
    ) -> Self {
        let token = "test-secret-token-xyz".to_string();
        let bound = BoundServer::bind(
            ServerConfig {
                host: "127.0.0.1".to_string(),
                port: 0,
                bearer_token: Some(token.clone()),
                worker_id: Some("worker-test01".to_string()),
                heartbeat_interval,
                tls_cert: None,
                tls_key: None,
                log_path: None,
            },
            store.clone(),
            runner,
        )
        .await
        .unwrap();
        let addr = bound.local_addr();
        let (tx, rx) = oneshot::channel();
        let handle = tokio::spawn(async move {
            let _ = bound
                .serve_until(async move {
                    let _ = rx.await;
                })
                .await;
        });
        Self {
            addr,
            token,
            data_dir,
            _store: store,
            shutdown_tx: Some(tx),
            handle: Some(handle),
        }
    }

    async fn stop(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(h) = self.handle.take() {
            let _ = tokio::time::timeout(Duration::from_secs(5), h).await;
        }
    }
}

async fn http_req(
    addr: SocketAddr,
    method: Method,
    path: &str,
    token: Option<&str>,
    extra_headers: &[(&str, &str)],
    body: Vec<u8>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let stream = TcpStream::connect(addr).await.unwrap();
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .header("Host", addr.to_string());
    if let Some(tok) = token {
        builder = builder.header("Authorization", format!("Bearer {tok}"));
    }
    for (k, v) in extra_headers {
        builder = builder.header(*k, *v);
    }
    if !body.is_empty() {
        builder = builder.header("Content-Length", body.len().to_string());
    }
    let req = builder.body(Full::new(Bytes::from(body))).unwrap();
    let resp = sender.send_request(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
    (status, headers, bytes)
}

async fn json_req(
    addr: SocketAddr,
    method: Method,
    path: &str,
    token: Option<&str>,
    payload: &Value,
) -> (StatusCode, HeaderMap, Value) {
    let raw = serde_json::to_vec(payload).unwrap();
    let (status, headers, body) = http_req(
        addr,
        method,
        path,
        token,
        &[("Content-Type", "application/json")],
        raw,
    )
    .await;
    let parsed = serde_json::from_slice(&body).unwrap_or(Value::Null);
    (status, headers, parsed)
}

fn parse_sse(raw: &[u8]) -> Vec<(String, Option<u64>, Value)> {
    let text = String::from_utf8_lossy(raw);
    let mut events = Vec::new();
    for block in text.split("\n\n") {
        let block = block.trim();
        if block.is_empty() {
            continue;
        }
        let mut ev_type = "message".to_string();
        let mut ev_id = None;
        let mut data_lines = Vec::new();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
                ev_type = rest.trim().to_string();
            } else if let Some(rest) = line.strip_prefix("id:") {
                ev_id = rest.trim().parse::<u64>().ok();
            } else if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim());
            }
        }
        if !data_lines.is_empty() {
            let joined = data_lines.join("\n");
            let val: Value = serde_json::from_str(&joined).unwrap();
            events.push((ev_type, ev_id, val));
        }
    }
    events
}

fn make_valid_sh0_ply(count: usize) -> Vec<u8> {
    let header = format!(
        "ply\n\
format binary_little_endian 1.0\n\
element vertex {count}\n\
property float x\nproperty float y\nproperty float z\n\
property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n\
property float opacity\n\
property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
end_header\n"
    );
    let mut out = header.into_bytes();
    for i in 0..count {
        let row: [f32; 14] = [
            i as f32,
            0.25 * i as f32,
            -0.5 * i as f32,
            0.1,
            0.2,
            0.3,
            2.0,
            -3.0,
            -3.0,
            -3.0,
            1.0,
            0.0,
            0.0,
            0.0,
        ];
        for v in row {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. Health, Status, Auth, Framing Limits, Access Logs
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_health_status_auth_framing_and_log_hygiene() {
    let tmp = TempDir::new().unwrap();
    let srv = TestServer::start_mock(
        &tmp,
        Duration::from_millis(10),
        Duration::from_millis(200),
        Some(vec!["mock".to_string(), "difix_ref".to_string()]),
    )
    .await;

    // Unauthenticated /v1/health succeeds.
    let (status, _, body) = http_req(srv.addr, Method::GET, "/v1/health", None, &[], vec![]).await;
    assert_eq!(status, StatusCode::OK);
    let health: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(health["ok"], true);
    assert_eq!(health["protocolVersion"], 1);
    assert_eq!(health["workerId"], "worker-test01");
    assert_eq!(health["provider"], "mock");
    assert_eq!(health["capabilities"]["glomap"], true);
    assert_eq!(health["capabilities"]["sseEvents"], true);
    assert_eq!(health["capabilities"]["refine"], json!(["mock", "difix_ref"]));

    // /v1/status and /v1/jobs reject missing & wrong tokens with 401.
    for path in ["/v1/status", "/v1/jobs"] {
        let (s1, _, _) = http_req(srv.addr, Method::GET, path, None, &[], vec![]).await;
        assert_eq!(s1, StatusCode::UNAUTHORIZED);
        let (s2, _, _) =
            http_req(srv.addr, Method::GET, path, Some("wrong-token"), &[], vec![]).await;
        assert_eq!(s2, StatusCode::UNAUTHORIZED);
    }

    // Authenticated /v1/status succeeds.
    let (status, _, body) =
        http_req(srv.addr, Method::GET, "/v1/status", Some(&srv.token), &[], vec![]).await;
    assert_eq!(status, StatusCode::OK);
    let st: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(st["ok"], true);
    assert_eq!(st["authValid"], true);
    assert_eq!(st["protocolVersion"], 1);

    // Reject Transfer-Encoding: chunked on POST /v1/jobs and GET /v1/health (raw TCP).
    for (req_raw, expected_status, expected_err) in [
        (
            format!(
                "POST /v1/jobs HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
                srv.addr, srv.token
            ),
            "400",
            "unsupportedTransferEncoding",
        ),
        (
            format!(
                "GET /v1/health HTTP/1.1\r\nHost: {}\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
                srv.addr
            ),
            "400",
            "unsupportedTransferEncoding",
        ),
        (
            format!(
                "POST /v1/jobs HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n",
                srv.addr,
                srv.token,
                1024 * 1024 + 1
            ),
            "413",
            "payloadTooLarge",
        ),
        (
            format!(
                "PUT /v1/jobs/any-job/files HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n",
                srv.addr,
                srv.token,
                8 * 1024 * 1024 + 1
            ),
            "413",
            "payloadTooLarge",
        ),
    ] {
        let mut tcp = TcpStream::connect(srv.addr).await.unwrap();
        tcp.write_all(req_raw.as_bytes()).await.unwrap();
        let _ = tcp.shutdown().await;
        let mut resp = Vec::new();
        let _ = tcp.read_to_end(&mut resp).await;
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(
            resp_str.lines().next().unwrap_or("").contains(expected_status),
            "expected {expected_status}, got: {resp_str}"
        );
        assert!(
            resp_str.contains(expected_err),
            "expected {expected_err}, got: {resp_str}"
        );
    }

    // Truncated request body returns 400 incompleteBody.
    {
        let mut tcp = TcpStream::connect(srv.addr).await.unwrap();
        let req_raw = format!(
            "POST /v1/jobs HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: 100\r\n\r\nshort",
            srv.addr, srv.token
        );
        tcp.write_all(req_raw.as_bytes()).await.unwrap();
        let _ = tcp.shutdown().await;
        let mut resp = Vec::new();
        let _ = tcp.read_to_end(&mut resp).await;
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(resp_str.lines().next().unwrap_or("").contains("400"));
        assert!(resp_str.contains("incompleteBody"));
    }

    // Query with secret query string must NOT leak token or query string into bridge.jsonl.
    let (s_q, _, _) = http_req(
        srv.addr,
        Method::GET,
        "/v1/jobs?secretQuery=DO_NOT_LOG_ME",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    assert_eq!(s_q, StatusCode::OK);

    let log_text = fs::read_to_string(srv.data_dir.join("logs").join("bridge.jsonl")).unwrap();
    assert!(!log_text.contains(&srv.token));
    assert!(!log_text.contains("Authorization"));
    assert!(!log_text.contains("DO_NOT_LOG_ME"));
    assert!(log_text.contains("\"/v1/jobs\""));

    srv.stop().await;
}

// ---------------------------------------------------------------------------
// 2. Full Reconstruct -> Cache Reuse -> Train -> Refine + SSE + Range 206/416
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_full_pipeline_chunked_upload_sse_replay_range_and_refine() {
    let tmp = TempDir::new().unwrap();
    let srv = TestServer::start_mock(
        &tmp,
        Duration::from_millis(15),
        Duration::from_millis(150),
        Some(vec!["mock".to_string()]),
    )
    .await;

    let frame1 = b"JPEG-FRAME-001-".repeat(400);
    let frame2 = b"JPEG-FRAME-002-".repeat(400);
    let files = json!([
        {"role": "capture", "relativePath": "cam-01-wide/selected_00001.jpg", "byteCount": frame1.len(), "sha256": sha256_bytes(&frame1)},
        {"role": "capture", "relativePath": "cam-02-ultra/selected_00002.jpg", "byteCount": frame2.len(), "sha256": sha256_bytes(&frame2)},
    ]);

    // 1. Create reconstruct job + idempotency + 409 conflict.
    let sub = json!({
        "jobId": "job-recon-1",
        "stage": "reconstruct",
        "attemptId": "attempt-farm",
        "sourceCaptureId": "capture-farm",
        "reconstructionConfig": {
            "solver": "glomap",
            "matcher": "exhaustive",
            "cameraGrouping": "per_folder",
            "cameraModelsByGroup": {
                "cam-01-wide": "simple-radial",
                "cam-02-ultra": "opencv"
            }
        },
        "files": files
    });
    let (st, _, created) = json_req(srv.addr, Method::POST, "/v1/jobs", Some(&srv.token), &sub).await;
    assert_eq!(st, StatusCode::CREATED);
    assert_eq!(created["missingFiles"].as_array().unwrap().len(), 2);

    // Identical resubmit -> 200 OK.
    let (st_idem, _, _) = json_req(srv.addr, Method::POST, "/v1/jobs", Some(&srv.token), &sub).await;
    assert_eq!(st_idem, StatusCode::OK);

    // Conflicting resubmit -> 409 Conflict.
    let mut conflict_sub = sub.clone();
    conflict_sub["stage"] = json!("train");
    let (st_conf, _, conf_body) =
        json_req(srv.addr, Method::POST, "/v1/jobs", Some(&srv.token), &conflict_sub).await;
    assert_eq!(st_conf, StatusCode::CONFLICT);
    assert_eq!(conf_body["error"], "jobConflict");

    // Starting before uploads complete -> 409 missingFiles.
    let (st_start, _, start_body) = http_req(
        srv.addr,
        Method::POST,
        "/v1/jobs/job-recon-1/start",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    assert_eq!(st_start, StatusCode::CONFLICT);
    assert_eq!(
        serde_json::from_slice::<Value>(&start_body).unwrap()["error"],
        "missingFiles"
    );

    // Chunked upload of frame1 (with hole rejection check first).
    let sha1 = sha256_bytes(&frame1);
    let len1_s = frame1.len().to_string();
    let (st_hole, _, _) = http_req(
        srv.addr,
        Method::PUT,
        "/v1/jobs/job-recon-1/files",
        Some(&srv.token),
        &[
            ("X-Splat-Role", "capture"),
            ("X-Splat-Relative-Path", "cam-01-wide/selected_00001.jpg"),
            ("X-Splat-Offset", "100"),
            ("X-Splat-Total-Bytes", &len1_s),
            ("X-Splat-File-SHA256", &sha1),
            ("X-Splat-Is-Final", "false"),
        ],
        frame1[100..200].to_vec(),
    )
    .await;
    assert_eq!(st_hole, StatusCode::BAD_REQUEST);

    let split = frame1.len() / 2;
    let split_s = split.to_string();
    for (off, chunk, is_final) in [
        ("0", frame1[..split].to_vec(), "false"),
        (split_s.as_str(), frame1[split..].to_vec(), "true"),
    ] {
        let (st_put, _, put_body) = http_req(
            srv.addr,
            Method::PUT,
            "/v1/jobs/job-recon-1/files",
            Some(&srv.token),
            &[
                ("X-Splat-Role", "capture"),
                ("X-Splat-Relative-Path", "cam-01-wide/selected_00001.jpg"),
                ("X-Splat-Offset", off),
                ("X-Splat-Total-Bytes", &len1_s),
                ("X-Splat-File-SHA256", &sha1),
                ("X-Splat-Is-Final", is_final),
            ],
            chunk,
        )
        .await;
        assert_eq!(st_put, StatusCode::OK);
        let parsed: Value = serde_json::from_slice(&put_body).unwrap();
        assert_eq!(parsed["complete"], is_final == "true");
    }

    // Upload frame2.
    let sha2 = sha256_bytes(&frame2);
    let len2_s = frame2.len().to_string();
    let (st_put2, _, _) = http_req(
        srv.addr,
        Method::PUT,
        "/v1/jobs/job-recon-1/files",
        Some(&srv.token),
        &[
            ("X-Splat-Role", "capture"),
            ("X-Splat-Relative-Path", "cam-02-ultra/selected_00002.jpg"),
            ("X-Splat-Offset", "0"),
            ("X-Splat-Total-Bytes", &len2_s),
            ("X-Splat-File-SHA256", &sha2),
            ("X-Splat-Is-Final", "true"),
        ],
        frame2.clone(),
    )
    .await;
    assert_eq!(st_put2, StatusCode::OK);

    // Start reconstruct & stream SSE to completion.
    let (st_go, _, _) = http_req(
        srv.addr,
        Method::POST,
        "/v1/jobs/job-recon-1/start",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    assert_eq!(st_go, StatusCode::OK);

    let (st_sse, sse_hdrs, sse_raw) = http_req(
        srv.addr,
        Method::GET,
        "/v1/jobs/job-recon-1/events?after=0",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    assert_eq!(st_sse, StatusCode::OK);
    assert!(sse_hdrs
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .starts_with("text/event-stream"));
    let job_events: Vec<(Option<u64>, Value)> = parse_sse(&sse_raw)
        .into_iter()
        .filter(|(k, _, _)| k == "job_event")
        .map(|(_, id, ev)| (id, ev))
        .collect();
    let seqs: Vec<u64> = job_events
        .iter()
        .map(|(_, ev)| ev["sequence"].as_u64().unwrap())
        .collect();
    let expected_seqs: Vec<u64> = (1..=seqs.len() as u64).collect();
    assert_eq!(seqs, expected_seqs);
    assert_eq!(job_events.last().unwrap().1["kind"], "finished");
    assert_eq!(
        job_events.last().unwrap().1["result"]["cameraGroups"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    // SSE replay with `?after=3` and with `Last-Event-ID: 3`.
    let (_, _, replay_q) = http_req(
        srv.addr,
        Method::GET,
        "/v1/jobs/job-recon-1/events?after=3",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    let replayed: Vec<Value> = parse_sse(&replay_q)
        .into_iter()
        .filter(|(k, _, _)| k == "job_event")
        .map(|(_, _, ev)| ev)
        .collect();
    assert!(replayed.iter().all(|e| e["sequence"].as_u64().unwrap() > 3));
    assert_eq!(replayed.len(), job_events.len() - 3);

    let (_, _, replay_hdr) = http_req(
        srv.addr,
        Method::GET,
        "/v1/jobs/job-recon-1/events",
        Some(&srv.token),
        &[("Last-Event-ID", "3")],
        vec![],
    )
    .await;
    let replayed_hdr: Vec<Value> = parse_sse(&replay_hdr)
        .into_iter()
        .filter(|(k, _, _)| k == "job_event")
        .map(|(_, _, ev)| ev)
        .collect();
    assert_eq!(replayed_hdr.len(), job_events.len() - 3);

    // 2. Train job reuses capture cache automatically!
    let scene_prep = br#"{"orientation":[0,0,0,1],"crop":null}"#;
    let (st_tr, _, tr_created) = json_req(
        srv.addr,
        Method::POST,
        "/v1/jobs",
        Some(&srv.token),
        &json!({
            "jobId": "job-train-1",
            "stage": "train",
            "attemptId": "attempt-farm",
            "sourceCaptureId": "capture-farm",
            "trainingConfig": {"iterations": 400, "maxSplats": 50_000},
            "files": [
                files[0],
                files[1],
                {"role": "reconstruction", "relativePath": "scene-prep.json", "byteCount": scene_prep.len(), "sha256": sha256_bytes(scene_prep)}
            ]
        }),
    )
    .await;
    assert_eq!(st_tr, StatusCode::CREATED);
    assert_eq!(tr_created["acceptedFiles"].as_array().unwrap().len(), 2);
    assert_eq!(tr_created["missingFiles"].as_array().unwrap().len(), 1);

    let sp_sha = sha256_bytes(scene_prep);
    let sp_len = scene_prep.len().to_string();
    let (st_sp, _, _) = http_req(
        srv.addr,
        Method::PUT,
        "/v1/jobs/job-train-1/files",
        Some(&srv.token),
        &[
            ("X-Splat-Role", "reconstruction"),
            ("X-Splat-Relative-Path", "scene-prep.json"),
            ("X-Splat-Offset", "0"),
            ("X-Splat-Total-Bytes", &sp_len),
            ("X-Splat-File-SHA256", &sp_sha),
            ("X-Splat-Is-Final", "true"),
        ],
        scene_prep.to_vec(),
    )
    .await;
    assert_eq!(st_sp, StatusCode::OK);

    let (st_ts, _, _) = http_req(
        srv.addr,
        Method::POST,
        "/v1/jobs/job-train-1/start",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    assert_eq!(st_ts, StatusCode::OK);

    let (_, _, sse_train) = http_req(
        srv.addr,
        Method::GET,
        "/v1/jobs/job-train-1/events?after=0",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    let train_artifacts: Vec<Value> = parse_sse(&sse_train)
        .into_iter()
        .filter(|(k, _, ev)| k == "job_event" && ev["kind"] == "artifact")
        .map(|(_, _, ev)| ev["artifact"].clone())
        .collect();
    let kinds: Vec<&str> = train_artifacts
        .iter()
        .map(|a| a["kind"].as_str().unwrap())
        .collect();
    assert!(kinds.contains(&"preview-splat"));
    assert!(kinds.contains(&"preview-render"));
    assert!(kinds.contains(&"splat-ply"));

    // 3. Artifact Range 206, suffix Range, and 416 Range Not Satisfiable!
    let preview_art = train_artifacts
        .iter()
        .find(|a| a["kind"] == "preview-splat")
        .unwrap();
    let art_path = format!(
        "/v1/jobs/job-train-1/artifacts/{}",
        preview_art["id"].as_str().unwrap()
    );
    let expected_sha = preview_art["sha256"].as_str().unwrap();

    let (s_p1, h_p1, part1) = http_req(
        srv.addr,
        Method::GET,
        &art_path,
        Some(&srv.token),
        &[("Range", "bytes=0-127")],
        vec![],
    )
    .await;
    assert_eq!(s_p1, StatusCode::PARTIAL_CONTENT);
    assert_eq!(part1.len(), 128);
    assert_eq!(h_p1.get("accept-ranges").unwrap(), "bytes");
    assert_eq!(h_p1.get("x-splat-sha256").unwrap(), expected_sha);
    assert_eq!(h_p1.get("etag").unwrap(), &format!("\"{expected_sha}\""));

    let (s_p2, _, part2) = http_req(
        srv.addr,
        Method::GET,
        &art_path,
        Some(&srv.token),
        &[("Range", "bytes=128-")],
        vec![],
    )
    .await;
    assert_eq!(s_p2, StatusCode::PARTIAL_CONTENT);
    let mut full = part1;
    full.extend_from_slice(&part2);
    assert_eq!(sha256_bytes(&full), expected_sha);
    assert!(full.starts_with(b"ply\nformat binary_little_endian 1.0\n"));

    // Suffix range.
    let (s_suf, _, suf_bytes) = http_req(
        srv.addr,
        Method::GET,
        &art_path,
        Some(&srv.token),
        &[("Range", "bytes=-16")],
        vec![],
    )
    .await;
    assert_eq!(s_suf, StatusCode::PARTIAL_CONTENT);
    assert_eq!(suf_bytes.len(), 16);
    assert_eq!(suf_bytes, &full[full.len() - 16..]);

    // Invalid / unsatisfiable ranges -> 416.
    for bad_range in ["bytes=99999999-", "bytes=50-10", "bytes=-0", "bytes=abc-def"] {
        let (s_bad, h_bad, _) = http_req(
            srv.addr,
            Method::GET,
            &art_path,
            Some(&srv.token),
            &[("Range", bad_range)],
            vec![],
        )
        .await;
        assert_eq!(
            s_bad,
            StatusCode::RANGE_NOT_SATISFIABLE,
            "expected 416 for {bad_range}"
        );
        assert_eq!(
            h_bad.get("content-range").unwrap(),
            &format!("bytes */{}", full.len())
        );
    }

    // 4. Refine stage with PLY upload validation + legacy GET /v1/jobs hiding refine unless requested!
    let parent_ply = make_valid_sh0_ply(12);
    let parent_sha = sha256_bytes(&parent_ply);
    let (st_ref, _, _) = json_req(
        srv.addr,
        Method::POST,
        "/v1/jobs",
        Some(&srv.token),
        &json!({
            "jobId": "job-refine-1",
            "stage": "refine",
            "attemptId": "attempt-farm",
            "sourceCaptureId": "capture-farm",
            "refineConfig": {
                "mode": "water_reflective",
                "model": "mock",
                "strength": "balanced",
                "distillSteps": 100,
                "anchorRealViewWeight": 0.7,
                "previewIntervalSteps": 50,
                "coordinateSpace": "parent-ply-v1",
                "metersPerSourceUnit": 1.0,
                "surfaceConstraints": [{
                    "kind": "water",
                    "center": [0.0, 0.0, 0.0],
                    "rotationXYZW": [0.0, 0.0, 0.0, 1.0],
                    "halfExtentsXZ": [2.0, 3.0],
                    "thicknessMeters": 0.25
                }],
                "targetCameras": []
            },
            "files": [
                {"role": "splat", "relativePath": "parent.ply", "byteCount": parent_ply.len(), "sha256": parent_sha}
            ]
        }),
    )
    .await;
    assert_eq!(st_ref, StatusCode::CREATED);

    // Upload valid parent.ply.
    let parent_len = parent_ply.len().to_string();
    let (st_up_ply, _, _) = http_req(
        srv.addr,
        Method::PUT,
        "/v1/jobs/job-refine-1/files",
        Some(&srv.token),
        &[
            ("X-Splat-Role", "splat"),
            ("X-Splat-Relative-Path", "parent.ply"),
            ("X-Splat-Offset", "0"),
            ("X-Splat-Total-Bytes", &parent_len),
            ("X-Splat-File-SHA256", &parent_sha),
            ("X-Splat-Is-Final", "true"),
        ],
        parent_ply.clone(),
    )
    .await;
    assert_eq!(st_up_ply, StatusCode::OK);

    // Corrupt PLY upload on a second refine job must be rejected with 400!
    let corrupt_ply = b"ply\nformat ascii 1.0\nelement vertex 1\nend_header\n".to_vec();
    let corrupt_sha = sha256_bytes(&corrupt_ply);
    let _ = json_req(
        srv.addr,
        Method::POST,
        "/v1/jobs",
        Some(&srv.token),
        &json!({
            "jobId": "job-refine-corrupt",
            "stage": "refine",
            "attemptId": "attempt-farm",
            "sourceCaptureId": "capture-farm",
            "refineConfig": {"mode": "repair_artifacts", "model": "mock"},
            "files": [
                {"role": "splat", "relativePath": "bad.ply", "byteCount": corrupt_ply.len(), "sha256": corrupt_sha}
            ]
        }),
    )
    .await;
    let corrupt_len = corrupt_ply.len().to_string();
    let (st_corrupt, _, _) = http_req(
        srv.addr,
        Method::PUT,
        "/v1/jobs/job-refine-corrupt/files",
        Some(&srv.token),
        &[
            ("X-Splat-Role", "splat"),
            ("X-Splat-Relative-Path", "bad.ply"),
            ("X-Splat-Offset", "0"),
            ("X-Splat-Total-Bytes", &corrupt_len),
            ("X-Splat-File-SHA256", &corrupt_sha),
            ("X-Splat-Is-Final", "true"),
        ],
        corrupt_ply,
    )
    .await;
    assert_eq!(st_corrupt, StatusCode::BAD_REQUEST);

    // Start valid refine job & verify eval + final tagged PLY.
    let (st_rstart, _, _) = http_req(
        srv.addr,
        Method::POST,
        "/v1/jobs/job-refine-1/start",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    assert_eq!(st_rstart, StatusCode::OK);

    let (_, _, sse_ref) = http_req(
        srv.addr,
        Method::GET,
        "/v1/jobs/job-refine-1/events?after=0",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    let ref_events = parse_sse(&sse_ref);
    assert!(ref_events
        .iter()
        .any(|(k, _, ev)| k == "job_event" && ev["kind"] == "eval"));
    let final_ref_art = ref_events
        .iter()
        .find(|(k, _, ev)| {
            k == "job_event" && ev["kind"] == "artifact" && ev["artifact"]["kind"] == "splat-ply"
        })
        .unwrap()
        .2["artifact"]
        .clone();
    let (_, _, refined_bytes) = http_req(
        srv.addr,
        Method::GET,
        &format!(
            "/v1/jobs/job-refine-1/artifacts/{}",
            final_ref_art["id"].as_str().unwrap()
        ),
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    let refined_file = tmp.path().join("downloaded_refined.ply");
    fs::write(&refined_file, &refined_bytes).unwrap();
    let info = validate_splat_ply_file(&refined_file).unwrap();
    assert_eq!(info.vertex_count, 12);

    // Legacy unfiltered GET /v1/jobs excludes refine jobs unless includeRefine=true or stage=refine.
    let (_, _, legacy_q) = http_req(
        srv.addr,
        Method::GET,
        "/v1/jobs?attemptId=attempt-farm&sourceCaptureId=capture-farm",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    let legacy_ids: Vec<String> = serde_json::from_slice::<Value>(&legacy_q).unwrap()["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|j| j["jobId"].as_str().unwrap().to_string())
        .collect();
    assert!(legacy_ids.contains(&"job-recon-1".to_string()));
    assert!(legacy_ids.contains(&"job-train-1".to_string()));
    assert!(!legacy_ids.contains(&"job-refine-1".to_string()));

    let (_, _, ref_q) = http_req(
        srv.addr,
        Method::GET,
        "/v1/jobs?stage=refine",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    let ref_ids: Vec<String> = serde_json::from_slice::<Value>(&ref_q).unwrap()["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|j| j["jobId"].as_str().unwrap().to_string())
        .collect();
    assert!(ref_ids.contains(&"job-refine-1".to_string()));

    srv.stop().await;
}

// ---------------------------------------------------------------------------
// 3. SSE Heartbeat + Cancel (uploading & running)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_sse_heartbeat_and_job_cancellation() {
    let tmp = TempDir::new().unwrap();
    // Slow step delay (350ms) + fast heartbeat (80ms) guarantees heartbeats fire before completion.
    let srv = TestServer::start_mock(
        &tmp,
        Duration::from_millis(350),
        Duration::from_millis(80),
        Some(vec!["mock".to_string()]),
    )
    .await;

    // 1. Cancel while uploading.
    let _ = json_req(
        srv.addr,
        Method::POST,
        "/v1/jobs",
        Some(&srv.token),
        &json!({
            "jobId": "job-cancel-upload",
            "stage": "train",
            "attemptId": "c1",
            "sourceCaptureId": "c1",
            "files": []
        }),
    )
    .await;
    let (st_c1, _, body_c1) = http_req(
        srv.addr,
        Method::POST,
        "/v1/jobs/job-cancel-upload/cancel",
        Some(&srv.token),
        &[],
        b"{}".to_vec(),
    )
    .await;
    assert_eq!(st_c1, StatusCode::OK);
    assert_eq!(
        serde_json::from_slice::<Value>(&body_c1).unwrap()["state"],
        "cancelled"
    );

    // 2. Heartbeat & cancel while running.
    let _ = json_req(
        srv.addr,
        Method::POST,
        "/v1/jobs",
        Some(&srv.token),
        &json!({
            "jobId": "job-cancel-running",
            "stage": "train",
            "attemptId": "c2",
            "sourceCaptureId": "c2",
            "files": []
        }),
    )
    .await;
    let _ = http_req(
        srv.addr,
        Method::POST,
        "/v1/jobs/job-cancel-running/start",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;

    let addr = srv.addr;
    let tok = srv.token.clone();
    let cancel_task = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(220)).await;
        let _ = http_req(
            addr,
            Method::POST,
            "/v1/jobs/job-cancel-running/cancel",
            Some(&tok),
            &[],
            vec![],
        )
        .await;
    });

    let (_, _, sse_raw) = http_req(
        srv.addr,
        Method::GET,
        "/v1/jobs/job-cancel-running/events?after=0",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    cancel_task.await.unwrap();

    let parsed = parse_sse(&sse_raw);
    assert!(
        parsed.iter().any(|(k, _, _)| k == "heartbeat"),
        "expected at least one SSE heartbeat event"
    );
    assert!(
        parsed
            .iter()
            .any(|(k, _, ev)| k == "job_event" && ev["kind"] == "cancelled"),
        "expected cancelled terminal event"
    );
    let (_, _, status_body) = http_req(
        srv.addr,
        Method::GET,
        "/v1/jobs/job-cancel-running",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    assert_eq!(
        serde_json::from_slice::<Value>(&status_body).unwrap()["state"],
        "cancelled"
    );

    srv.stop().await;
}

// ---------------------------------------------------------------------------
// 4. KernelSubprocessRunner & OS Process-Tree Supervision Tests (Unix)
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[tokio::test]
async fn test_kernel_subprocess_runner_ndjson_artifacts_and_cancel_kills_tree() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("kernel-data");
    let script_path = tmp.path().join("fake_kernel.sh");

    // Fake kernel script that verifies submission.json exists, writes an artifact + NDJSON events.
    let script = r#"#!/bin/sh
set -eu
shift # 'run'
JOB_DIR=""
OUT_DIR=""
EVENTS_FILE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --job-dir) JOB_DIR="$2"; shift 2;;
    --output-dir) OUT_DIR="$2"; shift 2;;
    --events-file) EVENTS_FILE="$2"; shift 2;;
    *) shift;;
  esac
done
test -f "$JOB_DIR/submission.json"
test -f "$JOB_DIR/kernel-job-input.json"
echo '{"kind":"progress","phase":"training","detail":"kernel step 1/2","current":1,"total":2}'
printf 'preview-ply-bytes' > "$OUT_DIR/preview_step_001000.ply"
echo '{"kind":"artifact","phase":"training","detail":"preview ready","kernelArtifact":{"kind":"preview-splat","label":"preview_step_001000.ply","path":"preview_step_001000.ply","step":1000}}'
printf 'fake-ply-bytes' > "$OUT_DIR/splat_final.ply"
echo "{\"kind\":\"artifact\",\"phase\":\"exporting\",\"detail\":\"exported\",\"remoteArtifact\":{\"kind\":\"splat-ply\",\"label\":\"splat_final.ply\",\"remotePath\":\"$OUT_DIR/splat_final.ply\"}}" >> "$EVENTS_FILE"
echo '{"kind":"finished","phase":"completed","detail":"kernel done"}'
"#;
    fs::write(&script_path, script).unwrap();
    fs::set_permissions(&script_path, fs::Permissions::from_mode(0o755)).unwrap();

    let store = Arc::new(JobStore::open_default(&data_dir).unwrap());
    let runner: Arc<dyn JobRunner> = Arc::new(KernelSubprocessRunner::new(
        store.clone(),
        vec![script_path.to_string_lossy().into_owned()],
        None,
        1,
    ));
    let srv = TestServer::start_with_runner(
        data_dir,
        store.clone(),
        runner,
        Duration::from_millis(100),
    )
    .await;

    let (st, _, _) = json_req(
        srv.addr,
        Method::POST,
        "/v1/jobs",
        Some(&srv.token),
        &json!({
            "jobId": "job-kernel-1",
            "stage": "train",
            "attemptId": "k1",
            "sourceCaptureId": "kc1",
            "files": []
        }),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let _ = http_req(
        srv.addr,
        Method::POST,
        "/v1/jobs/job-kernel-1/start",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;

    let (_, _, sse_raw) = http_req(
        srv.addr,
        Method::GET,
        "/v1/jobs/job-kernel-1/events?after=0",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    let events: Vec<Value> = parse_sse(&sse_raw)
        .into_iter()
        .filter(|(k, _, _)| k == "job_event")
        .map(|(_, _, ev)| ev)
        .collect();
    assert!(events.iter().any(|e| e["detail"] == "kernel step 1/2"));
    assert!(events.iter().any(|e| {
        e["kind"] == "artifact"
            && e["artifact"]["kind"] == "preview-splat"
            && e["artifact"]["sha256"].is_string()
    }));
    assert!(events.iter().any(|e| {
        e["kind"] == "artifact"
            && e["artifact"]["kind"] == "splat-ply"
            && e["artifact"]["sha256"].is_string()
    }));
    assert_eq!(events.last().unwrap()["kind"], "finished");

    srv.stop().await;
}

#[cfg(unix)]
#[tokio::test]
async fn test_supervised_child_kills_entire_process_group() {
    let tmp = TempDir::new().unwrap();
    let pid_file = tmp.path().join("grandchild.pid");

    let mut cmd = tokio::process::Command::new("sh");
    cmd.arg("-c").arg(format!(
        "sleep 60 & echo $! > {}; wait",
        pid_file.display()
    ));

    let mut child = SupervisedChild::spawn(&mut cmd).unwrap();

    // Wait until grandchild PID file appears.
    let mut gc_pid: Option<i32> = None;
    for _ in 0..40 {
        if let Ok(text) = fs::read_to_string(&pid_file) {
            if let Ok(p) = text.trim().parse::<i32>() {
                gc_pid = Some(p);
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let gc_pid = gc_pid.expect("grandchild pid should be written");
    assert_eq!(unsafe { libc::kill(gc_pid, 0) }, 0, "grandchild should be alive");

    child.terminate_gracefully(Duration::from_millis(150)).await;
    tokio::time::sleep(Duration::from_millis(100)).await;

    // Grandchild MUST be terminated along with the process group!
    assert_ne!(
        unsafe { libc::kill(gc_pid, 0) },
        0,
        "grandchild process {gc_pid} should be dead after process-group termination"
    );
}

// ---------------------------------------------------------------------------
// 5. GPU CSV Parser, Rotating Logger, and CLI Subcommand Tests
// ---------------------------------------------------------------------------

#[test]
fn test_nvidia_smi_csv_parser_and_logger_rotation() {
    let sample = "NVIDIA L4, 580.82.07, 42, 4096, 23034\n";
    let info = parse_nvidia_smi_csv(sample).unwrap();
    assert_eq!(info.device_name, "NVIDIA L4");
    assert_eq!(info.driver_version.as_deref(), Some("580.82.07"));
    assert_eq!(info.utilization_percent, Some(42.0));
    assert_eq!(info.vram_used_bytes, Some(4096 * 1024 * 1024));
    assert_eq!(info.vram_total_bytes, Some(23034 * 1024 * 1024));
    assert!(parse_nvidia_smi_csv("").is_none());

    let tmp = TempDir::new().unwrap();
    let log_file = tmp.path().join("logs").join("bridge.jsonl");
    let logger = RotatingJsonlLogger::new(log_file.clone(), 1024, 2);
    for idx in 0..40 {
        logger.write(json!({
            "event": "http_request",
            "method": "GET",
            "path": format!("/v1/item/{idx}"),
            "status": 200
        }));
    }
    assert!(log_file.is_file());
    assert!(tmp.path().join("logs").join("bridge.jsonl.1").is_file());
}

#[test]
fn test_cli_security_guards_doctor_and_gc() {
    let bin = env!("CARGO_BIN_EXE_splat-worker");
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("cli-data");

    // 1. --no-auth with --runner cuda must be rejected.
    let out = StdCommand::new(bin)
        .args([
            "serve",
            "--runner",
            "cuda",
            "--no-auth",
            "--data-dir",
            data_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--no-auth is allowed ONLY"));

    // 2. --no-auth on non-loopback 0.0.0.0 with --runner mock must be rejected.
    let out = StdCommand::new(bin)
        .args([
            "serve",
            "--host",
            "0.0.0.0",
            "--runner",
            "mock",
            "--no-auth",
            "--data-dir",
            data_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());

    // 3. Non-loopback without explicit token must be rejected.
    let out = StdCommand::new(bin)
        .env_remove("SPLAT_WORKER_TOKEN")
        .args([
            "serve",
            "--host",
            "0.0.0.0",
            "--runner",
            "mock",
            "--data-dir",
            data_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("require an explicit --token"));

    // 4. `splat-worker doctor --json --no-endpoint-check` succeeds and returns structured JSON.
    let out = StdCommand::new(bin)
        .args([
            "doctor",
            "--json",
            "--no-endpoint-check",
            "--data-dir",
            data_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["ready"], true);
    assert!(doc["checks"]["storage"]["dataDir"].is_string());

    // 5. `splat-worker gc --dry-run --json` succeeds and returns structured report.
    let out = StdCommand::new(bin)
        .args([
            "gc",
            "--dry-run",
            "--json",
            "--data-dir",
            data_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let gc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(gc["dryRun"], true);
    let _: HashMap<String, Value> = serde_json::from_value(gc).unwrap();
}

// ---------------------------------------------------------------------------
// 6. NativeCliRunner + Kernel Cancel Tree + Pure-Rust TLS HTTPS Tests
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[tokio::test]
async fn test_native_cli_runner_reconstruct_pipeline() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("native-cli-data");
    let fake_colmap = tmp.path().join("fake_colmap.sh");
    let fake_glomap = tmp.path().join("fake_glomap.sh");

    fs::write(
        &fake_colmap,
        r#"#!/bin/sh
set -eu
echo "colmap invoked: $*"
"#,
    )
    .unwrap();
    fs::set_permissions(&fake_colmap, fs::Permissions::from_mode(0o755)).unwrap();

    fs::write(
        &fake_glomap,
        r##"#!/bin/sh
set -eu
OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --output_path) OUT="$2"; shift 2;;
    *) shift;;
  esac
done
mkdir -p "$OUT/0"
printf "# Camera list\n1 SIMPLE_RADIAL 1920 1080 1800 960 540 0\n" > "$OUT/0/cameras.txt"
printf "# Image list\n1 1 0 0 0 0 0 0 1 a.jpg\n\n" > "$OUT/0/images.txt"
printf "# 3D points\n1 0.0 0.0 0.0 255 128 64 0.5 1 0\n2 1.0 2.0 3.0 10 20 30 0.4 1 0\n" > "$OUT/0/points3D.txt"
echo "glomap finished"
"##,
    )
    .unwrap();
    fs::set_permissions(&fake_glomap, fs::Permissions::from_mode(0o755)).unwrap();

    let store = Arc::new(JobStore::open_default(&data_dir).unwrap());
    let runner: Arc<dyn JobRunner> = Arc::new(NativeCliRunner::new(
        store.clone(),
        NativeCliConfig {
            colmap_bin: fake_colmap.to_string_lossy().into_owned(),
            glomap_bin: fake_glomap.to_string_lossy().into_owned(),
            brush_bin: "brush".to_string(),
        },
        1,
    ));
    let srv = TestServer::start_with_runner(
        data_dir,
        store.clone(),
        runner,
        Duration::from_millis(100),
    )
    .await;

    let img = b"fake-jpeg";
    let pairs = b"a.jpg a.jpg\n";
    let (st, _, _) = json_req(
        srv.addr,
        Method::POST,
        "/v1/jobs",
        Some(&srv.token),
        &json!({
            "jobId": "job-native-1",
            "stage": "reconstruct",
            "attemptId": "n1",
            "sourceCaptureId": "nc1",
            "reconstructionConfig": {
                "solver": "glomap",
                "matcher": "pairs",
                "matchPairsPath": "pairs.txt"
            },
            "files": [
                {"role": "capture", "relativePath": "a.jpg", "byteCount": img.len(), "sha256": sha256_bytes(img)},
                {"role": "reconstruction", "relativePath": "pairs.txt", "byteCount": pairs.len(), "sha256": sha256_bytes(pairs)}
            ]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);

    for (role, rel, data) in [
        ("capture", "a.jpg", img.as_slice()),
        ("reconstruction", "pairs.txt", pairs.as_slice()),
    ] {
        let len_s = data.len().to_string();
        let sha = sha256_bytes(data);
        let (s_up, _, _) = http_req(
            srv.addr,
            Method::PUT,
            "/v1/jobs/job-native-1/files",
            Some(&srv.token),
            &[
                ("X-Splat-Role", role),
                ("X-Splat-Relative-Path", rel),
                ("X-Splat-Offset", "0"),
                ("X-Splat-Total-Bytes", &len_s),
                ("X-Splat-File-SHA256", &sha),
                ("X-Splat-Is-Final", "true"),
            ],
            data.to_vec(),
        )
        .await;
        assert_eq!(s_up, StatusCode::OK);
    }

    let (s_go, _, _) = http_req(
        srv.addr,
        Method::POST,
        "/v1/jobs/job-native-1/start",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    assert_eq!(s_go, StatusCode::OK);

    let (_, _, sse) = http_req(
        srv.addr,
        Method::GET,
        "/v1/jobs/job-native-1/events?after=0",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    let events: Vec<Value> = parse_sse(&sse)
        .into_iter()
        .filter(|(k, _, _)| k == "job_event")
        .map(|(_, _, ev)| ev)
        .collect();
    assert_eq!(events.last().unwrap()["kind"], "finished");
    let arts = events.last().unwrap()["result"]["artifacts"]
        .as_array()
        .unwrap();
    let art_kinds: Vec<&str> = arts.iter().map(|a| a["kind"].as_str().unwrap()).collect();
    assert!(art_kinds.contains(&"reconstruction-bundle"));
    assert!(art_kinds.contains(&"sparse-snapshot"));

    srv.stop().await;
}

#[cfg(unix)]
#[tokio::test]
async fn test_kernel_cancel_terminates_grandchild_process() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("kernel-cancel-data");
    let pid_file = tmp.path().join("kernel_gc.pid");
    let script_path = tmp.path().join("slow_kernel.sh");

    let script = format!(
        "#!/bin/sh\nsleep 60 & echo $! > {}\necho '{{\"kind\":\"progress\",\"phase\":\"training\",\"detail\":\"running\"}}'\nwait\n",
        pid_file.display()
    );
    fs::write(&script_path, script).unwrap();
    fs::set_permissions(&script_path, fs::Permissions::from_mode(0o755)).unwrap();

    let store = Arc::new(JobStore::open_default(&data_dir).unwrap());
    let runner: Arc<dyn JobRunner> = Arc::new(KernelSubprocessRunner::new(
        store.clone(),
        vec![script_path.to_string_lossy().into_owned()],
        None,
        1,
    ));
    let srv = TestServer::start_with_runner(
        data_dir,
        store,
        runner,
        Duration::from_millis(100),
    )
    .await;

    let _ = json_req(
        srv.addr,
        Method::POST,
        "/v1/jobs",
        Some(&srv.token),
        &json!({
            "jobId": "job-kernel-cancel",
            "stage": "train",
            "attemptId": "kc",
            "sourceCaptureId": "kc",
            "files": []
        }),
    )
    .await;
    let _ = http_req(
        srv.addr,
        Method::POST,
        "/v1/jobs/job-kernel-cancel/start",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;

    let mut gc_pid = None;
    for _ in 0..60 {
        if let Ok(txt) = fs::read_to_string(&pid_file) {
            if let Ok(p) = txt.trim().parse::<i32>() {
                gc_pid = Some(p);
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let gc_pid = gc_pid.expect("kernel grandchild pid should appear");
    assert_eq!(unsafe { libc::kill(gc_pid, 0) }, 0);

    let (st_cancel, _, _) = http_req(
        srv.addr,
        Method::POST,
        "/v1/jobs/job-kernel-cancel/cancel",
        Some(&srv.token),
        &[],
        vec![],
    )
    .await;
    assert_eq!(st_cancel, StatusCode::OK);

    // Wait briefly for signal propagation and verify grandchild is gone.
    for _ in 0..40 {
        if unsafe { libc::kill(gc_pid, 0) } != 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_ne!(
        unsafe { libc::kill(gc_pid, 0) },
        0,
        "kernel grandchild process {gc_pid} should be dead after HTTP cancel"
    );

    srv.stop().await;
}

#[tokio::test]
async fn test_tls_https_health_endpoint() {
    let tmp = TempDir::new().unwrap();
    let ca_cert = tmp.path().join("ca.pem");
    let ca_key = tmp.path().join("ca.key");
    let csr_path = tmp.path().join("leaf.csr");
    let ext_path = tmp.path().join("leaf.ext");
    let cert_path = tmp.path().join("cert.pem");
    let key_path = tmp.path().join("key.pem");

    // Generate an ephemeral local test CA + end-entity leaf cert for `localhost` via openssl.
    let ca_gen = StdCommand::new("openssl")
        .args([
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-keyout",
            ca_key.to_str().unwrap(),
            "-out",
            ca_cert.to_str().unwrap(),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=Test Local CA",
            "-addext",
            "basicConstraints=critical,CA:TRUE",
            "-addext",
            "keyUsage=critical,keyCertSign,cRLSign",
        ])
        .output();
    let Ok(out) = ca_gen else {
        return;
    };
    if !out.status.success() {
        return;
    }

    let csr_gen = StdCommand::new("openssl")
        .args([
            "req",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-keyout",
            key_path.to_str().unwrap(),
            "-out",
            csr_path.to_str().unwrap(),
            "-nodes",
            "-subj",
            "/CN=localhost",
        ])
        .output()
        .unwrap();
    assert!(csr_gen.status.success());

    fs::write(
        &ext_path,
        "basicConstraints=critical,CA:FALSE\n\
         keyUsage=critical,digitalSignature\n\
         extendedKeyUsage=serverAuth\n\
         subjectAltName=DNS:localhost,IP:127.0.0.1\n",
    )
    .unwrap();

    let sign_out = StdCommand::new("openssl")
        .args([
            "x509",
            "-req",
            "-in",
            csr_path.to_str().unwrap(),
            "-CA",
            ca_cert.to_str().unwrap(),
            "-CAkey",
            ca_key.to_str().unwrap(),
            "-CAcreateserial",
            "-out",
            cert_path.to_str().unwrap(),
            "-days",
            "1",
            "-extfile",
            ext_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(sign_out.status.success());

    let data_dir = tmp.path().join("tls-data");
    let store = Arc::new(JobStore::open_default(&data_dir).unwrap());
    let runner: Arc<dyn JobRunner> =
        Arc::new(MockRunner::new(store.clone(), Duration::from_millis(10), None));

    let bound = BoundServer::bind(
        ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            bearer_token: Some("tls-token".to_string()),
            worker_id: Some("worker-tls".to_string()),
            heartbeat_interval: Duration::from_secs(5),
            tls_cert: Some(cert_path),
            tls_key: Some(key_path),
            log_path: None,
        },
        store,
        runner,
    )
    .await
    .unwrap();
    assert!(bound.is_tls());
    let addr = bound.local_addr();
    let (tx, rx) = oneshot::channel();
    let handle = tokio::spawn(async move {
        let _ = bound
            .serve_until(async move {
                let _ = rx.await;
            })
            .await;
    });

    // Connect with tokio-rustls trusting our ephemeral local test CA.
    let mut root_store = rustls::RootCertStore::empty();
    let mut cert_reader = std::io::BufReader::new(fs::File::open(&ca_cert).unwrap());
    for cert in rustls_pemfile::certs(&mut cert_reader) {
        root_store.add(cert.unwrap()).unwrap();
    }
    let client_cfg = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls_rustcrypto::provider(),
    ))
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_root_certificates(root_store)
    .with_no_client_auth();
    let connector = tokio_rustls::TlsConnector::from(Arc::new(client_cfg));

    let tcp = TcpStream::connect(addr).await.unwrap();
    let server_name = rustls::pki_types::ServerName::try_from("localhost".to_string()).unwrap();
    let mut tls_stream = connector.connect(server_name, tcp).await.unwrap();
    tls_stream
        .write_all(b"GET /v1/health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut resp_bytes = Vec::new();
    tls_stream.read_to_end(&mut resp_bytes).await.unwrap();
    let resp_text = String::from_utf8_lossy(&resp_bytes);
    assert!(resp_text.starts_with("HTTP/1.1 200"));
    assert!(resp_text.contains("\"workerId\":\"worker-tls\""));

    let _ = tx.send(());
    let _ = handle.await;
}
