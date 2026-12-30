//! Job execution runners:
//! - `MockRunner`: deterministic mock executor emitting realistic reconstruct/train/refine events & artifacts.
//! - `KernelSubprocessRunner`: spawns `splat-gpu-kernels run` (or configurable `--kernel-cmd`) under OS
//!   process-tree supervision, streaming NDJSON events & registering emitted artifacts.
//! - `NativeCliRunner`: direct Python-free execution hook for `colmap` / `glomap` / `brush`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::future::Future;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use flate2::write::ZlibEncoder;
use flate2::Compression;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, BufReader as AsyncBufReader};
use tokio::process::Command;
use tokio::sync::{Notify, Semaphore};
use tokio::task::JoinHandle;

use splat_compute_core::ply::{parse_ply_header, tag_ply_copy};
use splat_compute_core::preview::{write_sh0_preview_ply, write_sparse_points_as_splat_ply};
use splat_compute_core::protocol::{
    descriptors_for_models, get_refine_model_descriptor, image_group_name,
    lexical_canonicalize, parse_env_refine_models, redact_secrets, redact_secrets_in_json,
    resolve_camera_grouping, resolve_camera_models_by_group, safe_resolve_under,
    validate_relative_path, FileRole, JobStage, JobState, PROTOCOL_VERSION,
};
use splat_compute_core::store::{
    JobRecord, JobStore, RegisterArtifactParams, DEFAULT_GC_MAX_AGE_DAYS, DEFAULT_GC_MAX_BYTES,
};

use crate::gpu::{cuda_provider_name, find_binary_in_path, query_nvidia_gpu};
use crate::supervisor::SupervisedChild;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
pub type StructuredLogCallback = Arc<dyn Fn(Value) + Send + Sync>;

/// Per-job cooperative + interruptible cancellation handle.
pub struct CancelHandle {
    cancelled: AtomicBool,
    notify: Notify,
}

impl CancelHandle {
    pub fn new() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            notify: Notify::new(),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub async fn wait_cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let mut fut = Box::pin(self.notify.notified());
        fut.as_mut().enable();
        if self.is_cancelled() {
            return;
        }
        fut.await;
    }
}

impl Default for CancelHandle {
    fn default() -> Self {
        Self::new()
    }
}

/// Abstract job executor invoked by the HTTP v1 server.
pub trait JobRunner: Send + Sync + 'static {
    fn provider_name(&self) -> &str;
    fn enabled_refine_models(&self) -> Vec<String>;
    fn health_metadata(&self) -> Value;
    fn status_metadata(&self) -> Value;
    fn start(&self, job_id: String);
    fn cancel(&self, job_id: &str);
    fn set_log_callback(&self, cb: StructuredLogCallback);
    fn shutdown(&self) -> BoxFuture<'_, ()>;
}

struct ActiveJobs {
    cancels: HashMap<String, Arc<CancelHandle>>,
    handles: HashMap<String, JoinHandle<()>>,
}

/// Shared execution coordinator enforcing concurrency limit, lifecycle events, and cleanup.
pub struct RunnerCoordinator {
    store: Arc<JobStore>,
    semaphore: Arc<Semaphore>,
    active: Arc<Mutex<ActiveJobs>>,
    log_cb: Arc<Mutex<Option<StructuredLogCallback>>>,
}

impl RunnerCoordinator {
    pub fn new(store: Arc<JobStore>, max_concurrent_jobs: usize) -> Self {
        Self {
            store,
            semaphore: Arc::new(Semaphore::new(max_concurrent_jobs.max(1))),
            active: Arc::new(Mutex::new(ActiveJobs {
                cancels: HashMap::new(),
                handles: HashMap::new(),
            })),
            log_cb: Arc::new(Mutex::new(None)),
        }
    }

    pub fn store(&self) -> &Arc<JobStore> {
        &self.store
    }

    pub fn set_log_callback(&self, cb: StructuredLogCallback) {
        *self.log_cb.lock().unwrap() = Some(cb);
    }

    fn emit_log(&self, payload: Value) {
        if let Some(cb) = self.log_cb.lock().unwrap().as_ref() {
            cb(payload);
        }
    }

    pub fn cancel(&self, job_id: &str) {
        if let Some(handle) = self.active.lock().unwrap().cancels.get(job_id).cloned() {
            handle.cancel();
        }
    }

    pub fn shutdown(&self) -> BoxFuture<'_, ()> {
        let handles: Vec<JoinHandle<()>> = {
            let mut active = self.active.lock().unwrap();
            for cancel in active.cancels.values() {
                cancel.cancel();
            }
            active.handles.drain().map(|(_, h)| h).collect()
        };
        Box::pin(async move {
            for handle in handles {
                let _ = tokio::time::timeout(Duration::from_secs(5), handle).await;
            }
        })
    }

    pub fn spawn_job<F, Fut>(
        &self,
        job_id: String,
        provider_name: String,
        exec_fn: F,
    ) where
        F: FnOnce(Arc<JobStore>, JobRecord, Arc<CancelHandle>) -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        let mut active = self.active.lock().unwrap();
        let Some(rec) = self.store.get_job(&job_id) else {
            return;
        };
        if rec.state.is_terminal() {
            return;
        }
        if let Some(existing) = active.handles.get(&job_id) {
            if !existing.is_finished() {
                return;
            }
        }

        let cancel = Arc::new(CancelHandle::new());
        active.cancels.insert(job_id.clone(), cancel.clone());
        let _ = self.store.mark_state(
            &job_id,
            JobState::Queued,
            Some("Queued for execution".to_string()),
            None,
        );
        self.emit_log(json!({
            "event": "job_queued",
            "jobId": job_id,
            "stage": rec.submission.stage.as_str(),
        }));

        let store = self.store.clone();
        let sem = self.semaphore.clone();
        let active_ref = self.active.clone();
        let log_cb = self.log_cb.clone();
        let jid_task = job_id.clone();

        let handle = tokio::spawn(async move {
            let permit = tokio::select! {
                res = sem.acquire_owned() => res.ok(),
                _ = cancel.wait_cancelled() => None,
            };

            if cancel.is_cancelled() || permit.is_none() {
                emit_cancelled(&store, &jid_task, "Job cancelled while queued");
            } else if let Some(rec_now) = store.get_job(&jid_task) {
                let stage = rec_now.submission.stage;
                let _ = store.mark_state(
                    &jid_task,
                    JobState::Running,
                    Some("Starting remote job".to_string()),
                    None,
                );
                if let Some(cb) = log_cb.lock().unwrap().as_ref() {
                    cb(json!({
                        "event": "job_started",
                        "jobId": jid_task,
                        "stage": stage.as_str(),
                    }));
                }
                let _ = store.append_event(
                    &jid_task,
                    json!({
                        "kind": "started",
                        "phase": stage.initial_phase(),
                        "detail": format!("Started {} on {}", stage.as_str(), provider_name),
                    }),
                );

                match exec_fn(store.clone(), rec_now, cancel.clone()).await {
                    Ok(()) => {
                        if cancel.is_cancelled() {
                            emit_cancelled(&store, &jid_task, "Job cancelled");
                        }
                    }
                    Err(err_msg) => {
                        if cancel.is_cancelled() {
                            emit_cancelled(&store, &jid_task, "Job cancelled");
                        } else {
                            let safe_msg = redact_secrets(&err_msg);
                            let res = json!({
                                "status": "failed",
                                "message": safe_msg,
                                "artifacts": [],
                            });
                            let _ = store.finish_job(
                                &jid_task,
                                JobState::Failed,
                                json!({
                                    "kind": "failed",
                                    "phase": "failed",
                                    "detail": safe_msg,
                                    "result": res,
                                }),
                                Some(safe_msg),
                                Some(res),
                            );
                        }
                    }
                }
            }

            drop(permit);
            {
                let mut guard = active_ref.lock().unwrap();
                guard.handles.remove(&jid_task);
                guard.cancels.remove(&jid_task);
            }
            if let Some(final_rec) = store.get_job(&jid_task) {
                if let Some(cb) = log_cb.lock().unwrap().as_ref() {
                    cb(json!({
                        "event": "job_finished",
                        "jobId": jid_task,
                        "stage": final_rec.submission.stage.as_str(),
                        "state": final_rec.state.as_str(),
                    }));
                }
            }
            let _ = store.garbage_collect(
                DEFAULT_GC_MAX_BYTES,
                DEFAULT_GC_MAX_AGE_DAYS,
                false,
                None,
                3600.0,
            );
        });

        active.handles.insert(job_id, handle);
    }
}

pub fn emit_cancelled(store: &JobStore, job_id: &str, message: &str) {
    let res = json!({
        "status": "cancelled",
        "message": message,
        "artifacts": [],
    });
    let _ = store.finish_job(
        job_id,
        JobState::Cancelled,
        json!({
            "kind": "cancelled",
            "phase": "cancelled",
            "detail": message,
            "result": res,
        }),
        Some(message.to_string()),
        Some(res),
    );
}

// ---------------------------------------------------------------------------
// Shared Helpers (Minimal PNG generator, matchPairs validator, safe tar)
// ---------------------------------------------------------------------------

fn write_minimal_png(path: &Path, r: u8, g: u8, b: u8) -> io::Result<&'static str> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    fn png_chunk(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + payload.len());
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(payload);
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(tag);
        hasher.update(payload);
        out.extend_from_slice(&hasher.finalize().to_be_bytes());
        out
    }

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&1u32.to_be_bytes()); // width = 1
    ihdr.extend_from_slice(&1u32.to_be_bytes()); // height = 1
    ihdr.push(8); // bit depth
    ihdr.push(2); // RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace

    let raw_scanline = [0u8, r, g, b];
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&raw_scanline)?;
    let compressed = encoder.finish()?;

    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    png.extend_from_slice(&png_chunk(b"IDAT", &compressed));
    png.extend_from_slice(&png_chunk(b"IEND", &[]));
    fs::write(path, png)?;
    Ok("image/png")
}

/// Validate a declared custom `matchPairsPath` file and verify every referenced capture image exists.
pub fn resolve_match_pairs_file(
    rec: &JobRecord,
    store: &JobStore,
) -> Result<(PathBuf, usize), String> {
    let Some(ref raw_rel) = rec.submission.reconstruction_config.match_pairs_path else {
        return Err(
            "reconstructionConfig.matchPairsPath is required for custom pairs matching".to_string(),
        );
    };
    let rel_path = validate_relative_path(raw_rel).map_err(|e| e.to_string())?;
    let role_match = [FileRole::Reconstruction, FileRole::Capture]
        .into_iter()
        .find(|role| {
            rec.submission
                .files
                .iter()
                .any(|f| f.role == *role && f.relative_path == rel_path)
        })
        .ok_or_else(|| {
            format!("Declared matchPairsPath {rel_path:?} not found under role 'reconstruction' or 'capture'")
        })?;

    let inputs_root = store
        .job_dir(&rec.job_id)
        .map_err(|e| e.to_string())?
        .join("inputs");
    let role_dir = safe_resolve_under(&inputs_root, role_match.folder_name(), Some(&inputs_root))
        .map_err(|e| e.to_string())?;
    let pairs_path = safe_resolve_under(&role_dir, &rel_path, Some(&inputs_root))
        .map_err(|e| e.to_string())?;
    if !pairs_path.is_file() {
        return Err(format!(
            "Match-pairs file missing on disk: {}/{rel_path}",
            role_match.folder_name()
        ));
    }

    let images_dir = store
        .input_dir(&rec.job_id, FileRole::Capture)
        .map_err(|e| e.to_string())?;
    let content = fs::read_to_string(&pairs_path).map_err(|e| e.to_string())?;
    let mut pair_count = 0usize;
    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() != 2 {
            return Err(format!(
                "Invalid match-pairs entry at line {line_no} of {rel_path:?}: expected 2 image paths"
            ));
        }
        for img_name in parts {
            let norm_img = validate_relative_path(img_name).map_err(|e| e.to_string())?;
            let resolved_img =
                safe_resolve_under(&images_dir, &norm_img, Some(&images_dir)).map_err(|e| e.to_string())?;
            if !resolved_img.is_file() {
                return Err(format!(
                    "Match-pairs entry at line {line_no} references missing image: {img_name:?}"
                ));
            }
        }
        pair_count += 1;
    }

    if pair_count == 0 {
        return Err(format!("Match-pairs file {rel_path:?} contains 0 image pairs"));
    }
    Ok((pairs_path, pair_count))
}

/// Safely extract a `.tar` archive into `dest`, rejecting path traversal, symlinks, and excessive entries.
pub fn safe_extract_tar(tar_path: &Path, dest: &Path) -> Result<(), String> {
    fs::create_dir_all(dest).map_err(|e| e.to_string())?;
    let dest_root = lexical_canonicalize(dest).map_err(|e| e.to_string())?;
    let file = File::open(tar_path).map_err(|e| e.to_string())?;
    let mut archive = tar::Archive::new(file);

    let entries = archive.entries().map_err(|e| e.to_string())?;
    let mut count = 0usize;
    for entry_res in entries {
        count += 1;
        if count > 50_000 {
            return Err("Reconstruction archive exceeds maximum member count".to_string());
        }
        let mut entry = entry_res.map_err(|e| e.to_string())?;
        let entry_type = entry.header().entry_type();
        let entry_path = entry.path().map_err(|e| e.to_string())?.into_owned();
        let entry_str = entry_path.to_string_lossy().replace('\\', "/");

        if !(entry_type.is_file() || entry_type.is_dir()) {
            return Err(format!("Unsupported tar entry type: {entry_str:?}"));
        }
        let trimmed = entry_str.trim_end_matches('/');
        if trimmed.is_empty() || trimmed == "." {
            continue;
        }
        let target = safe_resolve_under(&dest_root, trimmed, Some(&dest_root))
            .map_err(|_| format!("Unsafe tar path escapes destination: {entry_str:?}"))?;
        if entry_type.is_dir() {
            fs::create_dir_all(&target).map_err(|e| e.to_string())?;
        } else {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut out = File::create(&target).map_err(|e| e.to_string())?;
            io::copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. MockRunner
// ---------------------------------------------------------------------------

/// Deterministic runner for tests, CI, and client/UI integration.
pub struct MockRunner {
    coordinator: RunnerCoordinator,
    step_delay: Duration,
    enabled_refine: Vec<String>,
}

impl MockRunner {
    pub fn new(
        store: Arc<JobStore>,
        step_delay: Duration,
        enabled_refine_models: Option<Vec<String>>,
    ) -> Self {
        let models = match enabled_refine_models {
            Some(list) => list
                .into_iter()
                .filter(|m| get_refine_model_descriptor(m).is_some())
                .collect(),
            None => vec!["mock".to_string()],
        };
        Self {
            coordinator: RunnerCoordinator::new(store, 1),
            step_delay,
            enabled_refine: models,
        }
    }

    pub fn with_max_concurrency(mut self, max_concurrent_jobs: usize) -> Self {
        self.coordinator =
            RunnerCoordinator::new(self.coordinator.store().clone(), max_concurrent_jobs);
        self
    }

    async fn run_reconstruct(
        store: Arc<JobStore>,
        rec: JobRecord,
        cancel: Arc<CancelHandle>,
        step_delay: Duration,
    ) -> Result<(), String> {
        let job_id = rec.job_id.clone();
        let recon_cfg = &rec.submission.reconstruction_config;
        let solver = recon_cfg.solver.clone();
        let matcher = recon_cfg.matcher.to_ascii_lowercase();

        let image_names: Vec<String> = rec
            .submission
            .files
            .iter()
            .filter(|f| f.role == FileRole::Capture)
            .map(|f| f.relative_path.clone())
            .collect();
        let total_images = image_names.len().max(4);
        let art_dir = store.artifacts_dir(&job_id).map_err(|e| e.to_string())?;

        if matcher == "pairs" {
            let (_, pair_count) = resolve_match_pairs_file(&rec, &store)?;
            let _ = store.append_event(
                &job_id,
                json!({
                    "kind": "log",
                    "phase": "reconstructing",
                    "subphase": "match:pairs",
                    "detail": format!("Validated custom match-pairs file ({pair_count} pairs)"),
                }),
            );
        }

        let (group_models, _) = resolve_camera_models_by_group(recon_cfg, &image_names);
        let mut group_totals: BTreeMap<String, usize> = BTreeMap::new();
        for rel in &image_names {
            *group_totals.entry(image_group_name(rel)).or_insert(0) += 1;
        }
        let camera_groups: Vec<Value> = group_totals
            .iter()
            .map(|(grp, &total)| {
                let model = group_models
                    .get(grp)
                    .cloned()
                    .unwrap_or_else(|| recon_cfg.camera_model.clone());
                json!({
                    "group": grp,
                    "totalImages": total,
                    "registeredImages": total,
                    "cameraModel": model,
                })
            })
            .collect();

        for block in 1..=4usize {
            if cancel.is_cancelled() {
                emit_cancelled(&store, &job_id, "Reconstruction cancelled by client");
                return Ok(());
            }
            tokio::select! {
                _ = tokio::time::sleep(step_delay) => {}
                _ = cancel.wait_cancelled() => {
                    emit_cancelled(&store, &job_id, "Reconstruction cancelled by client");
                    return Ok(());
                }
            }
            let mut recon_obj = json!({
                "solver": solver,
                "stageName": "matching",
                "currentBlock": block,
                "totalBlocks": 4,
                "secondsPerBlock": 0.45,
                "registeredImages": (total_images * block) / 4,
                "totalImages": total_images,
                "sparsePointCount": block * 250,
                "meanReprojectionError": 0.58,
            });
            if block == 4 && !camera_groups.is_empty() {
                recon_obj["cameraGroups"] = json!(camera_groups);
            }
            let _ = store.append_event(
                &job_id,
                json!({
                    "kind": "progress",
                    "phase": "reconstructing",
                    "subphase": format!("{solver}:matching"),
                    "detail": format!("CUDA SIFT matching block {block} / 4"),
                    "current": block,
                    "total": 4,
                    "reconstruction": recon_obj,
                    "gpu": {
                        "providerName": "Mock GPU",
                        "deviceName": "Mock NVIDIA L4",
                        "utilizationPercent": 92.0,
                        "vramUsedBytes": 3_400_000_000u64,
                        "vramTotalBytes": 24u64 * 1024 * 1024 * 1024,
                        "computeUnitsUsed": ((0.01 * block as f64) * 1000.0).round() / 1000.0,
                        "computeUnitRatePerHour": 2.73,
                        "estimatedRemainingSeconds": ((4 - block) as f64 * 0.5).max(0.0),
                    }
                }),
            );
        }

        let pts: Vec<(f32, f32, f32, u8, u8, u8)> = (0..240)
            .map(|i| {
                let fi = i as f32;
                (
                    (fi * 0.25).cos() * 1.5,
                    (fi * 0.17).sin() * 0.8,
                    (fi * 0.25).sin() * 1.5,
                    (128.0 + 100.0 * (fi * 0.1).cos()) as u8,
                    (128.0 + 100.0 * (fi * 0.1).sin()) as u8,
                    200u8,
                )
            })
            .collect();

        let sparse_ply = art_dir.join("sparse_preview.ply");
        write_sparse_points_as_splat_ply(&sparse_ply, &pts, None, 120_000)
            .map_err(|e| e.to_string())?;
        let sparse_art = store
            .register_artifact(
                &job_id,
                RegisterArtifactParams {
                    kind: "sparse-snapshot",
                    label: "sparse_preview.ply",
                    file_path: &sparse_ply,
                    content_type: "application/octet-stream",
                    step: None,
                    camera_name: None,
                    psnr: None,
                    artifact_id: None,
                },
            )
            .map_err(|e| e.to_string())?;
        let _ = store.append_event(
            &job_id,
            json!({
                "kind": "artifact",
                "phase": "reconstructing",
                "detail": "Sparse point preview ready",
                "artifact": sparse_art,
            }),
        );

        let sparse_dir = art_dir.join("sparse_0");
        fs::create_dir_all(&sparse_dir).map_err(|e| e.to_string())?;
        fs::write(
            sparse_dir.join("cameras.txt"),
            "# Camera list\n1 SIMPLE_RADIAL 1920 1080 1800.0 960.0 540.0 0.0\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            sparse_dir.join("images.txt"),
            "# Image list\n1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 selected_00001.jpg\n\n",
        )
        .map_err(|e| e.to_string())?;
        let mut pts_txt = String::from("# 3D point list\n");
        for (idx, (x, y, z, r, g, b)) in pts.iter().enumerate() {
            pts_txt.push_str(&format!(
                "{} {x:.4} {y:.4} {z:.4} {r} {g} {b} 0.52 1 0\n",
                idx + 1
            ));
        }
        fs::write(sparse_dir.join("points3D.txt"), pts_txt).map_err(|e| e.to_string())?;

        let bundle_tar = art_dir.join("reconstruction-bundle.tar");
        {
            let tar_file = File::create(&bundle_tar).map_err(|e| e.to_string())?;
            let mut builder = tar::Builder::new(tar_file);
            builder
                .append_dir_all("sparse/0", &sparse_dir)
                .map_err(|e| e.to_string())?;
            builder.finish().map_err(|e| e.to_string())?;
        }
        let bundle_art = store
            .register_artifact(
                &job_id,
                RegisterArtifactParams {
                    kind: "reconstruction-bundle",
                    label: "reconstruction-bundle.tar",
                    file_path: &bundle_tar,
                    content_type: "application/x-tar",
                    step: None,
                    camera_name: None,
                    psnr: None,
                    artifact_id: None,
                },
            )
            .map_err(|e| e.to_string())?;
        let _ = store.append_event(
            &job_id,
            json!({
                "kind": "artifact",
                "phase": "exporting",
                "detail": "Reconstruction bundle exported",
                "artifact": bundle_art,
            }),
        );

        let message = format!(
            "{} registered {total_images}/{total_images} images",
            solver.to_ascii_uppercase()
        );
        let mut result = json!({
            "status": "succeeded",
            "message": message,
            "artifacts": [sparse_art, bundle_art],
        });
        if !camera_groups.is_empty() {
            result["cameraGroups"] = json!(camera_groups);
        }
        let mut finish_event = json!({
            "kind": "finished",
            "phase": "completed",
            "detail": message,
            "result": result,
        });
        if !camera_groups.is_empty() {
            finish_event["reconstruction"] = json!({
                "solver": solver,
                "stageName": "completed",
                "registeredImages": total_images,
                "totalImages": total_images,
                "sparsePointCount": pts.len(),
                "cameraGroups": camera_groups,
            });
        }
        let _ = store.finish_job(
            &job_id,
            JobState::Succeeded,
            finish_event,
            Some(message),
            Some(result),
        );
        Ok(())
    }

    async fn run_train(
        store: Arc<JobStore>,
        rec: JobRecord,
        cancel: Arc<CancelHandle>,
        step_delay: Duration,
    ) -> Result<(), String> {
        let job_id = rec.job_id.clone();
        let cfg = &rec.submission.training_config;
        let total_steps = cfg.iterations.max(100) as u64;
        let max_splats = cfg.max_splats.max(1) as u64;
        let art_dir = store.artifacts_dir(&job_id).map_err(|e| e.to_string())?;

        let milestones = [
            total_steps / 4,
            total_steps / 2,
            (total_steps * 3) / 4,
            total_steps,
        ];
        let mut exported = Vec::new();
        let t0 = Instant::now();

        for (idx_zero, &step) in milestones.iter().enumerate() {
            let idx = idx_zero + 1;
            if cancel.is_cancelled() {
                emit_cancelled(&store, &job_id, "Training cancelled by client");
                return Ok(());
            }
            tokio::select! {
                _ = tokio::time::sleep(step_delay) => {}
                _ = cancel.wait_cancelled() => {
                    emit_cancelled(&store, &job_id, "Training cancelled by client");
                    return Ok(());
                }
            }
            let elapsed = t0.elapsed().as_secs_f64().max(0.05);
            let frac = step as f64 / total_steps as f64;
            let active_splats =
                (50_000.0 + frac * (max_splats.saturating_sub(50_000) as f64)).min(max_splats as f64)
                    as u64;
            let loss = ((0.32 * (1.0 - 0.72 * frac)) * 10_000.0).round() / 10_000.0;
            let psnr = ((16.5 + 8.5 * frac) * 100.0).round() / 100.0;
            let steps_per_sec = ((step as f64 / elapsed) * 100.0).round() / 100.0;

            let _ = store.append_event(
                &job_id,
                json!({
                    "kind": "progress",
                    "phase": "training",
                    "subphase": "gsplat",
                    "detail": format!("Step {step} / {total_steps} · loss {loss:.4}"),
                    "current": step,
                    "total": total_steps,
                    "training": {
                        "backendName": "gsplat-cuda-mock",
                        "deviceName": "Mock NVIDIA L4",
                        "currentStep": step,
                        "totalSteps": total_steps,
                        "activeSplatCount": active_splats,
                        "maxSplatCount": max_splats,
                        "stepsPerSecond": steps_per_sec,
                        "elapsedSeconds": (elapsed * 100.0).round() / 100.0,
                        "loss": loss,
                        "psnr": psnr,
                    },
                    "gpu": {
                        "providerName": "Mock GPU",
                        "deviceName": "Mock NVIDIA L4",
                        "utilizationPercent": 97.0,
                        "vramUsedBytes": (4.5 * 1024f64.powi(3) + frac * 1.5 * 1024f64.powi(3)) as u64,
                        "vramTotalBytes": 24u64 * 1024 * 1024 * 1024,
                        "computeUnitsUsed": ((0.05 * idx as f64) * 1000.0).round() / 1000.0,
                        "computeUnitRatePerHour": 2.73,
                        "estimatedRemainingSeconds": ((((total_steps - step) as f64) / (step as f64 / elapsed).max(1.0)).max(0.0) * 10.0).round() / 10.0,
                    }
                }),
            );

            if idx == 2 || idx == 3 {
                let pts: Vec<(f32, f32, f32, u8, u8, u8)> = (0..(180 * idx))
                    .map(|k| {
                        let fk = k as f32;
                        let r = 1.0 + 0.1 * idx as f32;
                        (
                            (fk * 0.2).cos() * r,
                            (fk * 0.13).sin() * 0.7,
                            (fk * 0.2).sin() * r,
                            (80 + idx * 55).min(255) as u8,
                            160,
                            210,
                        )
                    })
                    .collect();
                let preview_name = format!("preview_step_{step:06}.ply");
                let preview_path = art_dir.join(&preview_name);
                write_sparse_points_as_splat_ply(&preview_path, &pts, None, 120_000)
                    .map_err(|e| e.to_string())?;
                let prev_art = store
                    .register_artifact(
                        &job_id,
                        RegisterArtifactParams {
                            kind: "preview-splat",
                            label: &preview_name,
                            file_path: &preview_path,
                            content_type: "application/octet-stream",
                            step: Some(step),
                            camera_name: None,
                            psnr: Some(psnr),
                            artifact_id: None,
                        },
                    )
                    .map_err(|e| e.to_string())?;
                exported.push(prev_art.clone());
                let _ = store.append_event(
                    &job_id,
                    json!({
                        "kind": "artifact",
                        "phase": "training",
                        "detail": format!("3D preview ready at step {step}"),
                        "artifact": prev_art,
                    }),
                );

                let render_name = format!("render_step_{step:06}_cam0.jpg");
                let render_path = art_dir.join(&render_name);
                let ctype = write_minimal_png(&render_path, (40 * idx) as u8, 140, 210)
                    .map_err(|e| e.to_string())?;
                let render_art = store
                    .register_artifact(
                        &job_id,
                        RegisterArtifactParams {
                            kind: "preview-render",
                            label: &render_name,
                            file_path: &render_path,
                            content_type: ctype,
                            step: Some(step),
                            camera_name: Some("selected_00001.jpg"),
                            psnr: Some(psnr),
                            artifact_id: None,
                        },
                    )
                    .map_err(|e| e.to_string())?;
                exported.push(render_art.clone());
                let _ = store.append_event(
                    &job_id,
                    json!({
                        "kind": "artifact",
                        "phase": "training",
                        "detail": format!("Camera render ready at step {step}"),
                        "artifact": render_art,
                    }),
                );
            }
        }

        let final_rows: Vec<[f32; 14]> = (0..512)
            .map(|k| {
                let fk = k as f32;
                [
                    (fk * 0.15).cos() * 1.4,
                    (fk * 0.11).sin() * 0.8,
                    (fk * 0.15).sin() * 1.4,
                    0.2,
                    0.4,
                    0.6,
                    2.5,
                    -4.2,
                    -4.2,
                    -4.2,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ]
            })
            .collect();
        let final_name = format!("splat_final_{total_steps}.ply");
        let final_ply = art_dir.join(&final_name);
        write_sh0_preview_ply(&final_ply, &final_rows).map_err(|e| e.to_string())?;
        let final_art = store
            .register_artifact(
                &job_id,
                RegisterArtifactParams {
                    kind: "splat-ply",
                    label: &final_name,
                    file_path: &final_ply,
                    content_type: "application/octet-stream",
                    step: Some(total_steps),
                    camera_name: None,
                    psnr: Some(25.0),
                    artifact_id: None,
                },
            )
            .map_err(|e| e.to_string())?;
        exported.push(final_art.clone());
        let _ = store.append_event(
            &job_id,
            json!({
                "kind": "artifact",
                "phase": "exporting",
                "detail": "Final trained splat exported",
                "artifact": final_art,
            }),
        );

        let message = format!(
            "Trained {total_steps} steps ({} bytes)",
            final_art.byte_count
        );
        let result = json!({
            "status": "succeeded",
            "message": message,
            "artifacts": exported,
        });
        let _ = store.finish_job(
            &job_id,
            JobState::Succeeded,
            json!({
                "kind": "finished",
                "phase": "completed",
                "detail": message,
                "result": result,
            }),
            Some(message),
            Some(result),
        );
        Ok(())
    }

    async fn run_refine(
        store: Arc<JobStore>,
        rec: JobRecord,
        cancel: Arc<CancelHandle>,
        step_delay: Duration,
    ) -> Result<(), String> {
        let job_id = rec.job_id.clone();
        let cfg = rec
            .submission
            .refine_config
            .as_ref()
            .ok_or_else(|| "Missing refineConfig for refine job".to_string())?;
        let mode = cfg.mode.clone();
        let model = cfg.model.clone();
        let strength = cfg.strength.clone();
        let distill_steps = u64::from(cfg.distill_steps);
        let art_dir = store.artifacts_dir(&job_id).map_err(|e| e.to_string())?;

        let splat_entry = rec
            .submission
            .files
            .iter()
            .find(|f| f.role == FileRole::Splat)
            .ok_or_else(|| "Missing declared splat .ply input for refine job".to_string())?;
        let input_ply = store
            .safe_input_path(&job_id, FileRole::Splat, &splat_entry.relative_path)
            .map_err(|e| e.to_string())?;
        if !input_ply.is_file() {
            return Err(format!(
                "Uploaded splat input not found: {:?}",
                splat_entry.relative_path
            ));
        }
        let ply_info = parse_ply_header(&input_ply).map_err(|e| e.to_string())?;

        let mut exported = Vec::new();
        let t0 = Instant::now();
        let num_candidates = cfg.target_cameras.len().max(4);

        // Phase A: Render candidate views.
        if cancel.is_cancelled() {
            emit_cancelled(&store, &job_id, "Refine cancelled before render phase");
            return Ok(());
        }
        tokio::time::sleep(step_delay).await;
        let _ = store.append_event(
            &job_id,
            json!({
                "kind": "progress",
                "phase": "refining",
                "subphase": "refine:render",
                "detail": format!("Phase A: rendered {num_candidates} candidate views + alpha maps"),
                "current": 1,
                "total": 3,
                "gpu": {
                    "providerName": "Mock GPU",
                    "deviceName": "Mock NVIDIA L4",
                    "utilizationPercent": 88.0,
                    "vramUsedBytes": 6u64 * 1024 * 1024 * 1024,
                    "vramTotalBytes": 24u64 * 1024 * 1024 * 1024,
                    "computeUnitsUsed": 0.02,
                    "computeUnitRatePerHour": 2.73,
                }
            }),
        );

        // Phase B: Enhance candidates.
        if cancel.is_cancelled() {
            emit_cancelled(&store, &job_id, "Refine cancelled during enhance phase");
            return Ok(());
        }
        tokio::time::sleep(step_delay).await;
        let _ = store.append_event(
            &job_id,
            json!({
                "kind": "progress",
                "phase": "refining",
                "subphase": "refine:enhance",
                "detail": format!("Phase B: enhanced {num_candidates} views with {model} ({strength})"),
                "current": 2,
                "total": 3,
                "gpu": {
                    "providerName": "Mock GPU",
                    "deviceName": "Mock NVIDIA L4",
                    "utilizationPercent": 94.0,
                    "vramUsedBytes": (11.5 * 1024f64.powi(3)) as u64,
                    "vramTotalBytes": 24u64 * 1024 * 1024 * 1024,
                    "computeUnitsUsed": 0.05,
                    "computeUnitRatePerHour": 2.73,
                }
            }),
        );

        // Phase C: Distill.
        let mut milestones = vec![(distill_steps / 2).max(1), distill_steps];
        milestones.sort_unstable();
        milestones.dedup();
        for (idx_zero, &step) in milestones.iter().enumerate() {
            let idx = idx_zero + 1;
            if cancel.is_cancelled() {
                emit_cancelled(&store, &job_id, &format!("Refine cancelled at distill step {step}"));
                return Ok(());
            }
            tokio::time::sleep(step_delay).await;
            let elapsed = t0.elapsed().as_secs_f64().max(0.05);
            let frac = step as f64 / distill_steps.max(1) as f64;
            let loss = ((0.14 * (1.0 - 0.55 * frac)) * 10_000.0).round() / 10_000.0;
            let psnr = ((24.8 + 1.4 * frac) * 100.0).round() / 100.0;
            let _ = store.append_event(
                &job_id,
                json!({
                    "kind": "progress",
                    "phase": "refining",
                    "subphase": "refine:distill",
                    "detail": format!("Phase C: distill step {step} / {distill_steps} · loss {loss:.4}"),
                    "current": step,
                    "total": distill_steps,
                    "training": {
                        "backendName": format!("gsplat-refine-mock:{model}"),
                        "deviceName": "Mock NVIDIA L4",
                        "currentStep": step,
                        "totalSteps": distill_steps,
                        "activeSplatCount": ply_info.vertex_count,
                        "maxSplatCount": ply_info.vertex_count,
                        "stepsPerSecond": ((step as f64 / elapsed) * 100.0).round() / 100.0,
                        "elapsedSeconds": (elapsed * 100.0).round() / 100.0,
                        "loss": loss,
                        "psnr": psnr,
                    },
                    "gpu": {
                        "providerName": "Mock GPU",
                        "deviceName": "Mock NVIDIA L4",
                        "utilizationPercent": 96.0,
                        "vramUsedBytes": (8.2 * 1024f64.powi(3)) as u64,
                        "vramTotalBytes": 24u64 * 1024 * 1024 * 1024,
                        "computeUnitsUsed": ((0.06 + 0.03 * idx as f64) * 1000.0).round() / 1000.0,
                        "computeUnitRatePerHour": 2.73,
                    }
                }),
            );

            if idx == 1 {
                let pts: Vec<(f32, f32, f32, u8, u8, u8)> = (0..180)
                    .map(|k| {
                        let fk = k as f32;
                        (
                            (fk * 0.2).cos() * 1.1,
                            (fk * 0.13).sin() * 0.6,
                            (fk * 0.2).sin() * 1.1,
                            130,
                            180,
                            220,
                        )
                    })
                    .collect();
                let preview_name = format!("refine_preview_step_{step:06}.ply");
                let preview_path = art_dir.join(&preview_name);
                write_sparse_points_as_splat_ply(&preview_path, &pts, None, 120_000)
                    .map_err(|e| e.to_string())?;
                let prev_art = store
                    .register_artifact(
                        &job_id,
                        RegisterArtifactParams {
                            kind: "preview-splat",
                            label: &preview_name,
                            file_path: &preview_path,
                            content_type: "application/octet-stream",
                            step: Some(step),
                            camera_name: None,
                            psnr: Some(psnr),
                            artifact_id: None,
                        },
                    )
                    .map_err(|e| e.to_string())?;
                exported.push(prev_art.clone());
                let _ = store.append_event(
                    &job_id,
                    json!({
                        "kind": "artifact",
                        "phase": "refining",
                        "detail": format!("Refine 3D preview ready at step {step}"),
                        "artifact": prev_art,
                    }),
                );

                let render_name = format!("refine_render_step_{step:06}.jpg");
                let render_path = art_dir.join(&render_name);
                let ctype =
                    write_minimal_png(&render_path, 90, 155, 215).map_err(|e| e.to_string())?;
                let render_art = store
                    .register_artifact(
                        &job_id,
                        RegisterArtifactParams {
                            kind: "preview-render",
                            label: &render_name,
                            file_path: &render_path,
                            content_type: ctype,
                            step: Some(step),
                            camera_name: Some("candidate_0000"),
                            psnr: Some(psnr),
                            artifact_id: None,
                        },
                    )
                    .map_err(|e| e.to_string())?;
                exported.push(render_art.clone());
                let _ = store.append_event(
                    &job_id,
                    json!({
                        "kind": "artifact",
                        "phase": "refining",
                        "detail": format!("Refine render preview ready at step {step}"),
                        "artifact": render_art,
                    }),
                );
            }
        }

        let _ = store.append_event(
            &job_id,
            json!({
                "kind": "eval",
                "phase": "refining",
                "subphase": "refine:eval",
                "detail": format!("Holdout eval: 26.20 dB (+0.12 dB vs baseline, mode={mode})"),
                "eval": {
                    "mode": mode,
                    "model": model,
                    "baselineHoldoutPsnr": 26.08,
                    "refinedHoldoutPsnr": 26.20,
                    "psnrDeltaDb": 0.12,
                    "meanVoidFraction": 0.04,
                }
            }),
        );

        let final_name = format!("refined_{mode}_{distill_steps}.ply");
        let final_ply = art_dir.join(&final_name);
        let comment = format!(
            "splat_refine mode={mode} model={model} strength={strength} steps={distill_steps} space={}",
            cfg.coordinate_space
        );
        tag_ply_copy(&input_ply, &final_ply, &[comment]).map_err(|e| e.to_string())?;
        let final_art = store
            .register_artifact(
                &job_id,
                RegisterArtifactParams {
                    kind: "splat-ply",
                    label: &final_name,
                    file_path: &final_ply,
                    content_type: "application/octet-stream",
                    step: Some(distill_steps),
                    camera_name: None,
                    psnr: Some(26.2),
                    artifact_id: None,
                },
            )
            .map_err(|e| e.to_string())?;
        exported.push(final_art.clone());
        let _ = store.append_event(
            &job_id,
            json!({
                "kind": "artifact",
                "phase": "exporting",
                "detail": "Final refined splat exported",
                "artifact": final_art,
            }),
        );

        let message = format!(
            "Refined {} splats ({mode} via {model}, {distill_steps} steps)",
            ply_info.vertex_count
        );
        let result = json!({
            "status": "succeeded",
            "message": message,
            "artifacts": exported,
        });
        let _ = store.finish_job(
            &job_id,
            JobState::Succeeded,
            json!({
                "kind": "finished",
                "phase": "completed",
                "detail": message,
                "result": result,
            }),
            Some(message),
            Some(result),
        );
        Ok(())
    }
}

impl JobRunner for MockRunner {
    fn provider_name(&self) -> &str {
        "mock"
    }

    fn enabled_refine_models(&self) -> Vec<String> {
        self.enabled_refine.clone()
    }

    fn health_metadata(&self) -> Value {
        let refine = self.enabled_refine_models();
        json!({
            "ok": true,
            "provider": self.provider_name(),
            "gpu": {
                "deviceName": "Mock NVIDIA L4",
                "vramTotalBytes": 24u64 * 1024 * 1024 * 1024,
                "driverVersion": "580.82.07-mock",
            },
            "capabilities": {
                "reconstruct": true,
                "glomap": true,
                "train": true,
                "refine": refine,
                "previewSplat": true,
                "previewRenders": true,
                "resumableUpload": true,
                "rangeDownload": true,
                "sseEvents": true,
            },
            "refineModels": descriptors_for_models(&refine),
        })
    }

    fn status_metadata(&self) -> Value {
        json!({
            "ok": true,
            "authValid": true,
            "protocolVersion": PROTOCOL_VERSION,
            "provider": self.provider_name(),
        })
    }

    fn start(&self, job_id: String) {
        let delay = self.step_delay;
        self.coordinator
            .spawn_job(job_id, self.provider_name().to_string(), move |store, rec, cancel| async move {
                match rec.submission.stage {
                    JobStage::Reconstruct => Self::run_reconstruct(store, rec, cancel, delay).await,
                    JobStage::Train => Self::run_train(store, rec, cancel, delay).await,
                    JobStage::Refine => Self::run_refine(store, rec, cancel, delay).await,
                }
            });
    }

    fn cancel(&self, job_id: &str) {
        self.coordinator.cancel(job_id);
    }

    fn set_log_callback(&self, cb: StructuredLogCallback) {
        self.coordinator.set_log_callback(cb);
    }

    fn shutdown(&self) -> BoxFuture<'_, ()> {
        self.coordinator.shutdown()
    }
}

// ---------------------------------------------------------------------------
// 2. KernelSubprocessRunner (`--runner cuda`)
// ---------------------------------------------------------------------------

/// Runs GPU jobs by writing `submission.json` and supervising `splat-gpu-kernels run`
/// (or a custom `--kernel-cmd`), streaming NDJSON events into `JobStore` and registering artifacts.
pub struct KernelSubprocessRunner {
    coordinator: RunnerCoordinator,
    kernel_cmd: Vec<String>,
    enabled_refine: Vec<String>,
}

impl KernelSubprocessRunner {
    pub fn new(
        store: Arc<JobStore>,
        kernel_cmd: Vec<String>,
        enabled_refine_models: Option<Vec<String>>,
        max_concurrent_jobs: usize,
    ) -> Self {
        let cmd = if kernel_cmd.is_empty() {
            vec!["splat-gpu-kernels".to_string()]
        } else {
            kernel_cmd
        };
        let candidates = enabled_refine_models.unwrap_or_else(parse_env_refine_models);
        let refine = candidates
            .into_iter()
            .filter(|m| m != "mock" && get_refine_model_descriptor(m).is_some())
            .collect();
        Self {
            coordinator: RunnerCoordinator::new(store, max_concurrent_jobs),
            kernel_cmd: cmd,
            enabled_refine: refine,
        }
    }

    fn handle_kernel_json_line(
        store: &JobStore,
        job_id: &str,
        artifacts_dir: &Path,
        stage: JobStage,
        raw_line: &str,
        registered_paths: &mut HashSet<String>,
    ) -> bool {
        let Ok(parsed) = serde_json::from_str::<Value>(raw_line) else {
            let trimmed = raw_line.trim();
            if !trimmed.is_empty() {
                let _ = store.append_event(
                    job_id,
                    json!({
                        "kind": "log",
                        "phase": stage.initial_phase(),
                        "detail": redact_secrets(trimmed),
                    }),
                );
            }
            return false;
        };

        let mut safe_event = redact_secrets_in_json(&parsed);
        let Some(obj) = safe_event.as_object_mut() else {
            return false;
        };

        // Support all three kernel artifact envelopes:
        // 1. `kernelArtifact` (local IPC contract: `path` relative to outputDir)
        // 2. `remoteArtifact` (`splat-gpu-kernels` CLI / Colab: `remotePath`)
        // 3. `artifact` (direct path via `filePath` or `relativePath`)
        let raw_art = obj
            .remove("kernelArtifact")
            .or_else(|| obj.remove("remoteArtifact"))
            .or_else(|| obj.get("artifact").cloned());

        if let Some(art_val) = raw_art.as_ref().and_then(Value::as_object) {
            let candidate_path = art_val
                .get("path")
                .or_else(|| art_val.get("relativePath"))
                .and_then(Value::as_str)
                .and_then(|rel| {
                    let p = PathBuf::from(rel);
                    if p.is_absolute() {
                        Some(p)
                    } else {
                        safe_resolve_under(artifacts_dir, rel, None).ok()
                    }
                })
                .or_else(|| {
                    art_val
                        .get("remotePath")
                        .or_else(|| art_val.get("filePath"))
                        .and_then(Value::as_str)
                        .map(PathBuf::from)
                });

            if let Some(path) = candidate_path {
                if path.is_file() {
                    let kind = art_val
                        .get("kind")
                        .and_then(Value::as_str)
                        .unwrap_or("splat-ply");
                    let label = art_val
                        .get("label")
                        .and_then(Value::as_str)
                        .or_else(|| path.file_name().and_then(|n| n.to_str()))
                        .unwrap_or("artifact");
                    let content_type = art_val
                        .get("contentType")
                        .and_then(Value::as_str)
                        .unwrap_or_else(|| guess_content_type(&path));
                    let step = art_val.get("step").and_then(Value::as_u64);
                    let camera_name = art_val.get("cameraName").and_then(Value::as_str);
                    let psnr = art_val.get("psnr").and_then(Value::as_f64);
                    let artifact_id = art_val.get("id").and_then(Value::as_str);

                    if let Ok(art_rec) = store.register_artifact(
                        job_id,
                        RegisterArtifactParams {
                            kind,
                            label,
                            file_path: &path,
                            content_type,
                            step,
                            camera_name,
                            psnr,
                            artifact_id,
                        },
                    ) {
                        registered_paths.insert(art_rec.relative_path.clone());
                        obj.insert("artifact".to_string(), json!(art_rec));
                    }
                }
            }
        }

        let kind = obj
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("log")
            .to_string();
        obj.entry("kind".to_string())
            .or_insert_with(|| Value::String("log".to_string()));
        obj.entry("phase".to_string())
            .or_insert_with(|| Value::String(stage.initial_phase().to_string()));

        match kind.as_str() {
            "finished" => {
                let detail = obj
                    .get("detail")
                    .and_then(Value::as_str)
                    .unwrap_or("Job succeeded")
                    .to_string();
                let artifacts = store
                    .get_job(job_id)
                    .map(|r| r.artifacts)
                    .unwrap_or_default();
                let result = obj.get("result").cloned().unwrap_or_else(|| {
                    json!({
                        "status": "succeeded",
                        "message": detail,
                        "artifacts": artifacts,
                    })
                });
                obj.insert("result".to_string(), result.clone());
                let _ = store.finish_job(
                    job_id,
                    JobState::Succeeded,
                    safe_event,
                    Some(detail),
                    Some(result),
                );
                true
            }
            "failed" => {
                let detail = obj
                    .get("detail")
                    .and_then(Value::as_str)
                    .unwrap_or("Kernel execution failed")
                    .to_string();
                let result = obj.get("result").cloned().unwrap_or_else(|| {
                    json!({
                        "status": "failed",
                        "message": detail,
                        "artifacts": [],
                    })
                });
                obj.insert("result".to_string(), result.clone());
                let _ = store.finish_job(
                    job_id,
                    JobState::Failed,
                    safe_event,
                    Some(detail),
                    Some(result),
                );
                true
            }
            "cancelled" => {
                let detail = obj
                    .get("detail")
                    .and_then(Value::as_str)
                    .unwrap_or("Job cancelled")
                    .to_string();
                emit_cancelled(store, job_id, &detail);
                true
            }
            _ => {
                let _ = store.append_event(job_id, safe_event);
                false
            }
        }
    }

    async fn execute_kernel(
        store: Arc<JobStore>,
        rec: JobRecord,
        cancel: Arc<CancelHandle>,
        kernel_cmd: Vec<String>,
    ) -> Result<(), String> {
        let job_id = rec.job_id.clone();
        let stage = rec.submission.stage;
        let job_dir = store.job_dir(&job_id).map_err(|e| e.to_string())?;
        let work_dir = job_dir.join("work");
        let artifacts_dir = store.artifacts_dir(&job_id).map_err(|e| e.to_string())?;
        fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;
        fs::create_dir_all(&artifacts_dir).map_err(|e| e.to_string())?;

        // Write normalized submission.json (consumed by `splat-gpu-kernels run --job-dir`)
        // plus kernel-job-input.json matching the local KernelJobInput contract.
        let submission_path = job_dir.join("submission.json");
        let sub_json = serde_json::to_string_pretty(&rec.submission).map_err(|e| e.to_string())?;
        fs::write(&submission_path, sub_json).map_err(|e| e.to_string())?;

        let cancel_flag_path = job_dir.join("CANCEL");
        let _ = fs::remove_file(&cancel_flag_path);
        let kernel_input = json!({
            "protocolVersion": PROTOCOL_VERSION,
            "jobId": job_id,
            "stage": stage.as_str(),
            "inputDir": job_dir.join("inputs"),
            "outputDir": artifacts_dir,
            "workDir": work_dir,
            "cancelFlagPath": cancel_flag_path,
            "submission": rec.submission,
        });
        let kernel_input_str =
            serde_json::to_string_pretty(&kernel_input).map_err(|e| e.to_string())?;
        fs::write(job_dir.join("kernel-job-input.json"), kernel_input_str)
            .map_err(|e| e.to_string())?;

        let events_file = work_dir.join("kernel-events.jsonl");

        let mut cmd = Command::new(&kernel_cmd[0]);
        if kernel_cmd.len() > 1 {
            cmd.args(&kernel_cmd[1..]);
        }
        cmd.arg("run")
            .arg("--job-dir")
            .arg(&job_dir)
            .arg("--output-dir")
            .arg(&artifacts_dir)
            .arg("--events-file")
            .arg(&events_file)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut supervised = SupervisedChild::spawn(&mut cmd).map_err(|e| {
            format!(
                "Failed to spawn GPU kernel command {:?}: {e}",
                kernel_cmd.join(" ")
            )
        })?;

        let stdout = supervised.take_stdout();
        let stderr = supervised.take_stderr();

        let stderr_tail = Arc::new(Mutex::new(VecDeque::<String>::new()));
        let stderr_tail_clone = stderr_tail.clone();
        let store_stderr = store.clone();
        let jid_stderr = job_id.clone();

        let stderr_task = tokio::spawn(async move {
            if let Some(err_stream) = stderr {
                let mut reader = AsyncBufReader::new(err_stream).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    let clean = redact_secrets(line.trim());
                    if clean.is_empty() {
                        continue;
                    }
                    {
                        let mut tail = stderr_tail_clone.lock().unwrap();
                        if tail.len() >= 20 {
                            tail.pop_front();
                        }
                        tail.push_back(clean.clone());
                    }
                    let _ = store_stderr.append_event(
                        &jid_stderr,
                        json!({
                            "kind": "log",
                            "phase": stage.initial_phase(),
                            "detail": clean,
                        }),
                    );
                }
            }
        });

        let mut registered_paths: HashSet<String> = HashSet::new();
        let mut terminal_emitted = false;
        let mut events_file_offset = 0u64;

        let mut stdout_lines = stdout.map(|s| AsyncBufReader::new(s).lines());
        let mut poll_interval = tokio::time::interval(Duration::from_millis(100));

        let exit_status = loop {
            // Drain any new lines written to `--events-file`.
            if let Some(new_lines) = read_appended_lines(&events_file, &mut events_file_offset) {
                for line in new_lines {
                    if Self::handle_kernel_json_line(
                        &store,
                        &job_id,
                        &artifacts_dir,
                        stage,
                        &line,
                        &mut registered_paths,
                    ) {
                        terminal_emitted = true;
                    }
                }
            }

            if cancel.is_cancelled() {
                let _ = fs::write(&cancel_flag_path, b"1");
                supervised
                    .terminate_gracefully(Duration::from_secs(2))
                    .await;
                let _ = stderr_task.await;
                emit_cancelled(&store, &job_id, "Job cancelled; GPU kernel terminated");
                return Ok(());
            }

            tokio::select! {
                _ = cancel.wait_cancelled() => {
                    let _ = fs::write(&cancel_flag_path, b"1");
                    supervised.terminate_gracefully(Duration::from_secs(2)).await;
                    let _ = stderr_task.await;
                    emit_cancelled(&store, &job_id, "Job cancelled; GPU kernel terminated");
                    return Ok(());
                }
                line_res = async {
                    match stdout_lines.as_mut() {
                        Some(lines) => lines.next_line().await,
                        None => std::future::pending().await,
                    }
                } => {
                    match line_res {
                        Ok(Some(line)) => {
                            if Self::handle_kernel_json_line(
                                &store,
                                &job_id,
                                &artifacts_dir,
                                stage,
                                &line,
                                &mut registered_paths,
                            ) {
                                terminal_emitted = true;
                            }
                        }
                        Ok(None) => {
                            stdout_lines = None;
                            if let Ok(Some(status)) = supervised.try_wait() {
                                break status;
                            }
                        }
                        Err(_) => {
                            stdout_lines = None;
                        }
                    }
                }
                _ = poll_interval.tick() => {
                    if let Ok(Some(status)) = supervised.try_wait() {
                        break status;
                    }
                }
            }
        };

        // Drain any trailing stdout and events file lines after process exit.
        if let Some(mut lines) = stdout_lines {
            while let Ok(Some(line)) = lines.next_line().await {
                if Self::handle_kernel_json_line(
                    &store,
                    &job_id,
                    &artifacts_dir,
                    stage,
                    &line,
                    &mut registered_paths,
                ) {
                    terminal_emitted = true;
                }
            }
        }
        if let Some(new_lines) = read_appended_lines(&events_file, &mut events_file_offset) {
            for line in new_lines {
                if Self::handle_kernel_json_line(
                    &store,
                    &job_id,
                    &artifacts_dir,
                    stage,
                    &line,
                    &mut registered_paths,
                ) {
                    terminal_emitted = true;
                }
            }
        }
        let _ = stderr_task.await;

        if cancel.is_cancelled() {
            emit_cancelled(&store, &job_id, "Job cancelled");
            return Ok(());
        }

        if !terminal_emitted {
            if exit_status.success() {
                register_untracked_output_artifacts(
                    &store,
                    &job_id,
                    &artifacts_dir,
                    stage,
                    &mut registered_paths,
                );
                let artifacts = store
                    .get_job(&job_id)
                    .map(|r| r.artifacts)
                    .unwrap_or_default();
                let message = format!(
                    "Kernel {} completed ({} artifact(s))",
                    stage.as_str(),
                    artifacts.len()
                );
                let result = json!({
                    "status": "succeeded",
                    "message": message,
                    "artifacts": artifacts,
                });
                let _ = store.finish_job(
                    &job_id,
                    JobState::Succeeded,
                    json!({
                        "kind": "finished",
                        "phase": "completed",
                        "detail": message,
                        "result": result,
                    }),
                    Some(message),
                    Some(result),
                );
            } else {
                let tail_str = stderr_tail
                    .lock()
                    .unwrap()
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" | ");
                let msg = if tail_str.is_empty() {
                    format!("GPU kernel exited with status {exit_status}")
                } else {
                    format!("GPU kernel exited with status {exit_status}: {tail_str}")
                };
                return Err(msg);
            }
        }

        Ok(())
    }
}

impl JobRunner for KernelSubprocessRunner {
    fn provider_name(&self) -> &str {
        cuda_provider_name()
    }

    fn enabled_refine_models(&self) -> Vec<String> {
        self.enabled_refine.clone()
    }

    fn health_metadata(&self) -> Value {
        let refine = self.enabled_refine_models();
        let gpu = query_nvidia_gpu().map(|g| g.to_health_json());
        json!({
            "ok": true,
            "provider": self.provider_name(),
            "gpu": gpu,
            "capabilities": {
                "reconstruct": true,
                "glomap": true,
                "train": true,
                "refine": refine,
                "previewSplat": true,
                "previewRenders": true,
                "resumableUpload": true,
                "rangeDownload": true,
                "sseEvents": true,
            },
            "refineModels": descriptors_for_models(&refine),
        })
    }

    fn status_metadata(&self) -> Value {
        json!({
            "ok": true,
            "authValid": true,
            "protocolVersion": PROTOCOL_VERSION,
            "provider": self.provider_name(),
        })
    }

    fn start(&self, job_id: String) {
        let kernel_cmd = self.kernel_cmd.clone();
        self.coordinator
            .spawn_job(job_id, self.provider_name().to_string(), move |store, rec, cancel| async move {
                Self::execute_kernel(store, rec, cancel, kernel_cmd).await
            });
    }

    fn cancel(&self, job_id: &str) {
        self.coordinator.cancel(job_id);
    }

    fn set_log_callback(&self, cb: StructuredLogCallback) {
        self.coordinator.set_log_callback(cb);
    }

    fn shutdown(&self) -> BoxFuture<'_, ()> {
        self.coordinator.shutdown()
    }
}

fn read_appended_lines(path: &Path, offset: &mut u64) -> Option<Vec<String>> {
    use std::io::{Seek, SeekFrom};

    if !path.is_file() {
        return None;
    }
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    if len <= *offset {
        return None;
    }
    file.seek(SeekFrom::Start(*offset)).ok()?;
    let mut chunk = String::new();
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).ok()?;
    // Only advance offset through the last complete newline so partial lines aren't truncated.
    let last_nl = buf.iter().rposition(|&b| b == b'\n')?;
    let complete = &buf[..=last_nl];
    *offset += complete.len() as u64;
    chunk.push_str(&String::from_utf8_lossy(complete));
    let lines: Vec<String> = chunk
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    if lines.is_empty() {
        None
    } else {
        Some(lines)
    }
}

fn guess_content_type(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("tar") => "application/x-tar",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("png") => "image/png",
        Some("json") => "application/json",
        _ => "application/octet-stream",
    }
}

fn register_untracked_output_artifacts(
    store: &JobStore,
    job_id: &str,
    artifacts_dir: &Path,
    stage: JobStage,
    registered_paths: &mut HashSet<String>,
) {
    let Ok(entries) = fs::read_dir(artifacts_dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    paths.sort();

    for path in paths {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if registered_paths.contains(fname) {
            continue;
        }
        let kind = match path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("ply") => {
                if fname.contains("sparse") {
                    "sparse-snapshot"
                } else if fname.contains("preview") {
                    "preview-splat"
                } else {
                    "splat-ply"
                }
            }
            Some("tar") => "reconstruction-bundle",
            Some("jpg") | Some("jpeg") | Some("png") => "preview-render",
            _ => continue,
        };
        if let Ok(art) = store.register_artifact(
            job_id,
            RegisterArtifactParams {
                kind,
                label: fname,
                file_path: &path,
                content_type: guess_content_type(&path),
                step: None,
                camera_name: None,
                psnr: None,
                artifact_id: None,
            },
        ) {
            registered_paths.insert(art.relative_path.clone());
            let _ = store.append_event(
                job_id,
                json!({
                    "kind": "artifact",
                    "phase": match stage {
                        JobStage::Reconstruct => "exporting",
                        JobStage::Train | JobStage::Refine => "exporting",
                    },
                    "detail": format!("Registered artifact {}", art.label),
                    "artifact": art,
                }),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. NativeCliRunner (`--runner native-cli`, zero-Python colmap/glomap/brush)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct NativeCliConfig {
    pub colmap_bin: String,
    pub glomap_bin: String,
    pub brush_bin: String,
}

impl Default for NativeCliConfig {
    fn default() -> Self {
        Self {
            colmap_bin: "colmap".to_string(),
            glomap_bin: "glomap".to_string(),
            brush_bin: "brush".to_string(),
        }
    }
}

/// Direct native execution runner invoking `colmap`, `glomap`, and `brush` with zero Python.
pub struct NativeCliRunner {
    coordinator: RunnerCoordinator,
    config: NativeCliConfig,
}

impl NativeCliRunner {
    pub fn new(
        store: Arc<JobStore>,
        config: NativeCliConfig,
        max_concurrent_jobs: usize,
    ) -> Self {
        Self {
            coordinator: RunnerCoordinator::new(store, max_concurrent_jobs),
            config,
        }
    }

    async fn run_supervised_step(
        store: &JobStore,
        job_id: &str,
        phase: &str,
        subphase: &str,
        mut cmd: Command,
        cancel: &CancelHandle,
    ) -> Result<(), String> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = SupervisedChild::spawn(&mut cmd)
            .map_err(|e| format!("Failed to spawn {subphase}: {e}"))?;
        let stdout = child.take_stdout();
        let stderr = child.take_stderr();

        let mut out_lines = stdout.map(|s| AsyncBufReader::new(s).lines());
        let mut err_lines = stderr.map(|s| AsyncBufReader::new(s).lines());
        let mut stderr_tail = VecDeque::<String>::new();

        let status = loop {
            if cancel.is_cancelled() {
                child.terminate_gracefully(Duration::from_secs(2)).await;
                return Err("Cancelled".to_string());
            }
            tokio::select! {
                _ = cancel.wait_cancelled() => {
                    child.terminate_gracefully(Duration::from_secs(2)).await;
                    return Err("Cancelled".to_string());
                }
                res = async {
                    match out_lines.as_mut() {
                        Some(lines) => lines.next_line().await,
                        None => std::future::pending().await,
                    }
                } => {
                    match res {
                        Ok(Some(line)) => {
                            let clean = redact_secrets(line.trim());
                            if !clean.is_empty() {
                                let _ = store.append_event(job_id, json!({
                                    "kind": "log",
                                    "phase": phase,
                                    "subphase": subphase,
                                    "detail": clean,
                                }));
                            }
                        }
                        Ok(None) | Err(_) => out_lines = None,
                    }
                }
                res = async {
                    match err_lines.as_mut() {
                        Some(lines) => lines.next_line().await,
                        None => std::future::pending().await,
                    }
                } => {
                    match res {
                        Ok(Some(line)) => {
                            let clean = redact_secrets(line.trim());
                            if !clean.is_empty() {
                                if stderr_tail.len() >= 15 {
                                    stderr_tail.pop_front();
                                }
                                stderr_tail.push_back(clean);
                            }
                        }
                        Ok(None) | Err(_) => err_lines = None,
                    }
                }
                wait_res = child.wait() => {
                    break wait_res.map_err(|e| format!("{subphase} wait failed: {e}"))?;
                }
            }
        };

        if !status.success() {
            let tail = stderr_tail.into_iter().collect::<Vec<_>>().join(" | ");
            return Err(format!("{subphase} failed ({status}): {tail}"));
        }
        Ok(())
    }

    async fn execute_reconstruct(
        store: Arc<JobStore>,
        rec: JobRecord,
        cancel: Arc<CancelHandle>,
        config: NativeCliConfig,
    ) -> Result<(), String> {
        let job_id = rec.job_id.clone();
        let cfg = &rec.submission.reconstruction_config;
        let images_dir = store
            .input_dir(&job_id, FileRole::Capture)
            .map_err(|e| e.to_string())?;
        let work_dir = store.job_dir(&job_id).map_err(|e| e.to_string())?.join("work");
        let sparse_root = work_dir.join("sparse");
        let art_dir = store.artifacts_dir(&job_id).map_err(|e| e.to_string())?;
        fs::create_dir_all(&sparse_root).map_err(|e| e.to_string())?;
        let db_path = work_dir.join("database.db");

        // 1. Feature extraction via native `colmap feature_extractor`.
        let grouping = resolve_camera_grouping(cfg);
        let mut extract_cmd = Command::new(&config.colmap_bin);
        extract_cmd
            .arg("feature_extractor")
            .arg("--database_path")
            .arg(&db_path)
            .arg("--image_path")
            .arg(&images_dir)
            .arg("--ImageReader.camera_model")
            .arg(&cfg.camera_model)
            .arg("--ImageReader.single_camera")
            .arg(if grouping == "single" { "1" } else { "0" })
            .arg("--ImageReader.single_camera_per_folder")
            .arg(if grouping == "per_folder" { "1" } else { "0" });

        let _ = store.append_event(
            &job_id,
            json!({
                "kind": "progress",
                "phase": "reconstructing",
                "subphase": "colmap:extract",
                "detail": "Running native colmap feature_extractor",
                "current": 0,
                "total": 3,
            }),
        );
        Self::run_supervised_step(
            &store,
            &job_id,
            "reconstructing",
            "colmap:extract",
            extract_cmd,
            &cancel,
        )
        .await?;

        // 2. Feature matching.
        let mut match_cmd = Command::new(&config.colmap_bin);
        match cfg.matcher.as_str() {
            "sequential" => {
                match_cmd
                    .arg("sequential_matcher")
                    .arg("--database_path")
                    .arg(&db_path);
            }
            "pairs" => {
                let (pairs_path, _) = resolve_match_pairs_file(&rec, &store)?;
                match_cmd
                    .arg("matches_importer")
                    .arg("--database_path")
                    .arg(&db_path)
                    .arg("--match_list_path")
                    .arg(&pairs_path)
                    .arg("--match_type")
                    .arg("pairs");
            }
            _ => {
                match_cmd
                    .arg("exhaustive_matcher")
                    .arg("--database_path")
                    .arg(&db_path);
            }
        }
        let _ = store.append_event(
            &job_id,
            json!({
                "kind": "progress",
                "phase": "reconstructing",
                "subphase": format!("colmap:match:{}", cfg.matcher),
                "detail": format!("Running native colmap {} matching", cfg.matcher),
                "current": 1,
                "total": 3,
            }),
        );
        Self::run_supervised_step(
            &store,
            &job_id,
            "reconstructing",
            "colmap:match",
            match_cmd,
            &cancel,
        )
        .await?;

        // 3. Mapping with the requested solver. COLMAP 4 includes GLOMAP as `global_mapper`, which
        // needs focal lengths, so its view graph is calibrated first. A COLMAP without it fails the
        // job: a different solver is never used in its place.
        let map_step = |label: &'static str, binary: &str, subcommand: &str, maps: bool| {
            let mut command = Command::new(binary);
            command.arg(subcommand).arg("--database_path").arg(&db_path);
            if maps {
                command.arg("--image_path").arg(&images_dir);
                command.arg("--output_path").arg(&sparse_root);
            }
            (label, command)
        };
        let map_steps = if !cfg.solver.eq_ignore_ascii_case("glomap") {
            vec![map_step("colmap:mapper", &config.colmap_bin, "mapper", true)]
        } else if find_binary_in_path(&config.glomap_bin).is_some() {
            vec![map_step("glomap:mapper", &config.glomap_bin, "mapper", true)]
        } else {
            vec![
                map_step("colmap:view_graph_calibrator", &config.colmap_bin, "view_graph_calibrator", false),
                map_step("colmap:global_mapper", &config.colmap_bin, "global_mapper", true),
            ]
        };
        let mut mapper_label = "";
        for (label, command) in map_steps {
            mapper_label = label;
            let _ = store.append_event(
                &job_id,
                json!({
                    "kind": "progress",
                    "phase": "reconstructing",
                    "subphase": label,
                    "detail": format!("Running native {label}"),
                    "current": 2,
                    "total": 3,
                }),
            );
            Self::run_supervised_step(&store, &job_id, "reconstructing", label, command, &cancel).await?;
        }

        // Package every cluster worth keeping, renumbered largest first.
        let clusters = clusters_to_keep(&sparse_root).map_err(|e| e.to_string())?;
        let Some((model_dir, _)) = clusters.first().cloned() else {
            return Err("No sparse model reconstructed".to_string());
        };
        let bundle_tar = art_dir.join("reconstruction-bundle.tar");
        {
            let tar_file = File::create(&bundle_tar).map_err(|e| e.to_string())?;
            let mut builder = tar::Builder::new(tar_file);
            for (index, (dir, _)) in clusters.iter().enumerate() {
                builder
                    .append_dir_all(format!("sparse/{index}"), dir)
                    .map_err(|e| e.to_string())?;
            }
            builder.finish().map_err(|e| e.to_string())?;
        }
        let bundle_art = store
            .register_artifact(
                &job_id,
                RegisterArtifactParams {
                    kind: "reconstruction-bundle",
                    label: "reconstruction-bundle.tar",
                    file_path: &bundle_tar,
                    content_type: "application/x-tar",
                    step: None,
                    camera_name: None,
                    psnr: None,
                    artifact_id: None,
                },
            )
            .map_err(|e| e.to_string())?;
        let mut exported = vec![bundle_art.clone()];

        // If COLMAP wrote points3D.txt, also emit a sparse-snapshot preview PLY.
        let points_txt = model_dir.join("points3D.txt");
        if points_txt.is_file() {
            if let Ok(pts) = parse_colmap_points3d_txt(&points_txt) {
                if !pts.is_empty() {
                    let sparse_ply = art_dir.join("sparse_preview.ply");
                    if write_sparse_points_as_splat_ply(&sparse_ply, &pts, None, 120_000).is_ok() {
                        if let Ok(sparse_art) = store.register_artifact(
                            &job_id,
                            RegisterArtifactParams {
                                kind: "sparse-snapshot",
                                label: "sparse_preview.ply",
                                file_path: &sparse_ply,
                                content_type: "application/octet-stream",
                                step: None,
                                camera_name: None,
                                psnr: None,
                                artifact_id: None,
                            },
                        ) {
                            exported.push(sparse_art);
                        }
                    }
                }
            }
        }

        let sizes: Vec<String> = clusters.iter().map(|(_, count)| count.to_string()).collect();
        let message = format!("Native {mapper_label} registered {} images", sizes.join(" + "));
        let result = json!({
            "status": "succeeded",
            "message": message,
            "artifacts": exported,
        });
        let _ = store.finish_job(
            &job_id,
            JobState::Succeeded,
            json!({
                "kind": "finished",
                "phase": "completed",
                "detail": message,
                "result": result,
            }),
            Some(message),
            Some(result),
        );
        Ok(())
    }

    async fn execute_train(
        store: Arc<JobStore>,
        rec: JobRecord,
        cancel: Arc<CancelHandle>,
        config: NativeCliConfig,
    ) -> Result<(), String> {
        let job_id = rec.job_id.clone();
        let cfg = &rec.submission.training_config;
        let work_dir = store.job_dir(&job_id).map_err(|e| e.to_string())?.join("work");
        let dataset_dir = work_dir.join("dataset");
        let recon_in = store
            .input_dir(&job_id, FileRole::Reconstruction)
            .map_err(|e| e.to_string())?;
        let images_in = store
            .input_dir(&job_id, FileRole::Capture)
            .map_err(|e| e.to_string())?;
        let art_dir = store.artifacts_dir(&job_id).map_err(|e| e.to_string())?;
        fs::create_dir_all(&dataset_dir).map_err(|e| e.to_string())?;

        // Extract reconstruction tar bundles safely into dataset_dir.
        if let Ok(entries) = fs::read_dir(&recon_in) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("tar") {
                    safe_extract_tar(&p, &dataset_dir)?;
                }
            }
        }
        // Populate dataset_dir/images with hardlinks (fallback copy) to capture images.
        let ds_images = dataset_dir.join("images");
        fs::create_dir_all(&ds_images).map_err(|e| e.to_string())?;
        copy_tree_hardlink(&images_in, &ds_images).map_err(|e| e.to_string())?;

        let final_name = format!("splat_final_{}.ply", cfg.iterations.max(1));
        let mut brush_cmd = Command::new(&config.brush_bin);
        brush_cmd
            .arg(&dataset_dir)
            .arg("--total-steps")
            .arg(cfg.iterations.max(1).to_string())
            .arg("--max-resolution")
            .arg(cfg.max_resolution.max(64).to_string())
            .arg("--export-path")
            .arg(&art_dir)
            .arg("--export-name")
            .arg(&final_name);

        let _ = store.append_event(
            &job_id,
            json!({
                "kind": "progress",
                "phase": "training",
                "subphase": "brush",
                "detail": format!("Running native brush trainer for {} steps", cfg.iterations),
                "current": 0,
                "total": cfg.iterations,
            }),
        );
        Self::run_supervised_step(
            &store,
            &job_id,
            "training",
            "brush",
            brush_cmd,
            &cancel,
        )
        .await?;

        let mut registered = HashSet::new();
        register_untracked_output_artifacts(
            &store,
            &job_id,
            &art_dir,
            JobStage::Train,
            &mut registered,
        );
        let artifacts = store
            .get_job(&job_id)
            .map(|r| r.artifacts)
            .unwrap_or_default();
        let message = format!(
            "Native brush training completed ({} artifact(s))",
            artifacts.len()
        );
        let result = json!({
            "status": "succeeded",
            "message": message,
            "artifacts": artifacts,
        });
        let _ = store.finish_job(
            &job_id,
            JobState::Succeeded,
            json!({
                "kind": "finished",
                "phase": "completed",
                "detail": message,
                "result": result,
            }),
            Some(message),
            Some(result),
        );
        Ok(())
    }
}

/// Factory hides smaller clusters whenever one of at least this size exists.
const MIN_CLUSTER_IMAGES: u64 = 10;

/// Sparse models under `sparse_root` with their photo counts, largest first. Leaves out clusters
/// under `MIN_CLUSTER_IMAGES` when a bigger one exists.
fn clusters_to_keep(sparse_root: &Path) -> io::Result<Vec<(PathBuf, u64)>> {
    let mut clusters = Vec::new();
    for entry in fs::read_dir(sparse_root)? {
        let dir = entry?.path();
        // `images.bin` starts with its photo count.
        if let Ok(mut file) = File::open(dir.join("images.bin")) {
            let mut count = [0u8; 8];
            file.read_exact(&mut count)?;
            clusters.push((dir, u64::from_le_bytes(count)));
        }
    }
    clusters.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if clusters.first().is_some_and(|(_, count)| *count >= MIN_CLUSTER_IMAGES) {
        clusters.retain(|(_, count)| *count >= MIN_CLUSTER_IMAGES);
    }
    Ok(clusters)
}

type ColoredPoint = (f32, f32, f32, u8, u8, u8);

fn parse_colmap_points3d_txt(path: &Path) -> io::Result<Vec<ColoredPoint>> {
    let reader = BufReader::new(File::open(path)?);
    let mut pts = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 7 {
            continue;
        }
        if let (Ok(x), Ok(y), Ok(z), Ok(r), Ok(g), Ok(b)) = (
            cols[1].parse::<f32>(),
            cols[2].parse::<f32>(),
            cols[3].parse::<f32>(),
            cols[4].parse::<u8>(),
            cols[5].parse::<u8>(),
            cols[6].parse::<u8>(),
        ) {
            if x.is_finite() && y.is_finite() && z.is_finite() {
                pts.push((x, y, z, r, g, b));
            }
        }
    }
    Ok(pts)
}

fn copy_tree_hardlink(src: &Path, dst: &Path) -> io::Result<()> {
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let p = entry.path();
        let meta = fs::symlink_metadata(&p)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        let target = dst.join(entry.file_name());
        if meta.is_dir() {
            fs::create_dir_all(&target)?;
            copy_tree_hardlink(&p, &target)?;
        } else if meta.is_file() && !target.exists() && fs::hard_link(&p, &target).is_err() {
            fs::copy(&p, &target)?;
        }
    }
    Ok(())
}

impl JobRunner for NativeCliRunner {
    fn provider_name(&self) -> &str {
        "native-cli"
    }

    fn enabled_refine_models(&self) -> Vec<String> {
        Vec::new()
    }

    fn health_metadata(&self) -> Value {
        let has_colmap = find_binary_in_path(&self.config.colmap_bin).is_some();
        let has_glomap = find_binary_in_path(&self.config.glomap_bin).is_some();
        let has_brush = find_binary_in_path(&self.config.brush_bin).is_some();
        let gpu = query_nvidia_gpu().map(|g| g.to_health_json());
        json!({
            "ok": true,
            "provider": self.provider_name(),
            "gpu": gpu,
            "capabilities": {
                "reconstruct": has_colmap,
                "glomap": has_glomap,
                "train": has_brush,
                "refine": [],
                "previewSplat": true,
                "previewRenders": false,
                "resumableUpload": true,
                "rangeDownload": true,
                "sseEvents": true,
            },
            "refineModels": [],
        })
    }

    fn status_metadata(&self) -> Value {
        json!({
            "ok": true,
            "authValid": true,
            "protocolVersion": PROTOCOL_VERSION,
            "provider": self.provider_name(),
        })
    }

    fn start(&self, job_id: String) {
        let cfg = self.config.clone();
        self.coordinator
            .spawn_job(job_id, self.provider_name().to_string(), move |store, rec, cancel| async move {
                match rec.submission.stage {
                    JobStage::Reconstruct => Self::execute_reconstruct(store, rec, cancel, cfg).await,
                    JobStage::Train => Self::execute_train(store, rec, cancel, cfg).await,
                    JobStage::Refine => Err(
                        "stage='refine' is not supported by --runner native-cli; use --runner cuda or --runner mock"
                            .to_string(),
                    ),
                }
            });
    }

    fn cancel(&self, job_id: &str) {
        self.coordinator.cancel(job_id);
    }

    fn set_log_callback(&self, cb: StructuredLogCallback) {
        self.coordinator.set_log_callback(cb);
    }

    fn shutdown(&self) -> BoxFuture<'_, ()> {
        self.coordinator.shutdown()
    }
}
