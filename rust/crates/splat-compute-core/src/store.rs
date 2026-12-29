//! Durable async-safe `JobStore`, capture SHA-256 deduplication cache, sequenced JSONL event log,
//! startup recovery, storage quota enforcement, LRU garbage collection, and cross-platform data-dir lockfile.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use chrono::DateTime;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;
use tokio::sync::{broadcast, Notify};
use uuid::Uuid;

use crate::ply::validate_splat_ply_file;
use crate::protocol::{
    ensure_no_symlink_dirs, lexical_canonicalize, safe_resolve_under, sha256_file, sha256_reader,
    utc_now_iso, validate_job_id, validate_job_submission, validate_relative_path,
    validate_sha256_hex, ArtifactRecord, FileManifest, FileRole, JobStage, JobState,
    NormalizedJobSubmission, ProtocolError, DEFAULT_CHUNK_SIZE_BYTES,
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS, DEFAULT_MAX_SPLAT_FILE_BYTES,
};

pub const DEFAULT_GC_MAX_BYTES: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB
pub const DEFAULT_GC_MAX_AGE_DAYS: f64 = 7.0;
pub const DEFAULT_MAX_JOB_UPLOAD_BYTES: u64 = 16 * 1024 * 1024 * 1024; // 16 GiB
pub const DEFAULT_MIN_FREE_DISK_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB

const STAGING_FILENAMES: &[&str] = &[
    "_colab_mkdir_upload.py",
    "_colab_start_trigger.py",
    "_colab_poll.py",
    "remote_worker_payload.py",
];

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("{0}")]
    Validation(String),
    #[error("{0}")]
    Conflict(String),
    #[error("{0}")]
    InvalidState(String),
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    StorageQuota(String),
    #[error("{0}")]
    DataDirLocked(String),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}

impl From<ProtocolError> for StoreError {
    fn from(err: ProtocolError) -> Self {
        match err {
            ProtocolError::Validation(m) => Self::Validation(m),
            ProtocolError::Io(e) => Self::Io(e),
        }
    }
}

/// Cross-platform exclusive non-blocking lockfile on `<data_dir>/.bridge.lock`.
///
/// Uses `std::fs::File::try_lock()` (stabilized in Rust 1.89) which maps to `flock` on Unix
/// and `LockFileEx` on Windows. Automatically unlocks when dropped.
pub struct DataDirLock {
    _file: File,
    lock_path: PathBuf,
}

impl DataDirLock {
    pub fn acquire(data_dir: &Path) -> Result<Self, StoreError> {
        fs::create_dir_all(data_dir)?;
        let resolved = lexical_canonicalize(data_dir)?;
        let lock_path = resolved.join(".bridge.lock");
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)?;

        match file.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => {
                return Err(StoreError::DataDirLocked(format!(
                    "Another bridge/worker instance already owns data dir {}.",
                    resolved.display()
                )));
            }
            Err(fs::TryLockError::Error(err)) => return Err(StoreError::Io(err)),
        }

        let _ = file.set_len(0);
        let _ = file.seek(SeekFrom::Start(0));
        let _ = writeln!(file, "{}", std::process::id());
        let _ = file.flush();

        Ok(Self {
            _file: file,
            lock_path,
        })
    }

    pub fn path(&self) -> &Path {
        &self.lock_path
    }
}

/// Query free disk space available to the current user at `path`.
pub fn available_disk_bytes(path: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
        if rc == 0 {
            #[allow(clippy::unnecessary_cast)]
            let avail = (stat.f_bavail as u64).saturating_mul(stat.f_frsize as u64);
            Some(avail)
        } else {
            None
        }
    }

    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut free_avail: u64 = 0;
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free_avail,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if ok != 0 {
            Some(free_avail)
        } else {
            None
        }
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        None
    }
}

fn is_symlink_path(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

fn open_regular_nofollow(path: &Path, write: bool, create: bool, truncate: bool) -> Result<File, StoreError> {
    if is_symlink_path(path) {
        return Err(StoreError::Validation(format!(
            "Symlink target not allowed: {:?}",
            path.file_name().unwrap_or_default()
        )));
    }

    let mut opts = OpenOptions::new();
    opts.read(true).write(write).create(create).truncate(truncate);

    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
        if create {
            opts.mode(0o644);
        }
    }

    let file = opts.open(path).map_err(|err| {
        #[cfg(unix)]
        if err.raw_os_error() == Some(libc::ELOOP) {
            return StoreError::Validation(format!(
                "Symlink target not allowed: {:?}",
                path.file_name().unwrap_or_default()
            ));
        }
        StoreError::Io(err)
    })?;

    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(StoreError::Validation(format!(
            "Target path is not a regular file: {:?}",
            path.file_name().unwrap_or_default()
        )));
    }
    Ok(file)
}

fn sha256_regular_nofollow(path: &Path) -> Result<String, StoreError> {
    let mut file = open_regular_nofollow(path, false, false, false)?;
    Ok(sha256_reader(&mut file)?)
}

fn replace_file(src: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(windows)]
    if dst.exists() {
        let _ = fs::remove_file(dst);
    }
    fs::rename(src, dst)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiskUsage {
    pub jobs_bytes: u64,
    pub cache_bytes: u64,
    pub logs_bytes: u64,
    pub total_bytes: u64,
}

pub fn dir_size_bytes(path: &Path) -> u64 {
    if !path.exists() {
        return 0;
    }
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(p);
            } else if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

pub fn disk_usage_at(data_dir: &Path) -> DiskUsage {
    let root = lexical_canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_path_buf());
    let jobs_bytes = dir_size_bytes(&root.join("jobs"));
    let cache_bytes = dir_size_bytes(&root.join("capture-cache"));
    let logs_bytes = dir_size_bytes(&root.join("logs"));
    DiskUsage {
        jobs_bytes,
        cache_bytes,
        logs_bytes,
        total_bytes: jobs_bytes
            .saturating_add(cache_bytes)
            .saturating_add(logs_bytes),
    }
}

fn parse_iso_timestamp(value: &str) -> Option<f64> {
    let dt = DateTime::parse_from_rfc3339(value).ok()?;
    Some(dt.timestamp() as f64 + (dt.timestamp_subsec_nanos() as f64) * 1e-9)
}

fn system_time_to_secs(ts: SystemTime) -> f64 {
    ts.duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// JobRecord & Query / Report Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct JobMetadataFile {
    job_id: String,
    submission: NormalizedJobSubmission,
    state: JobState,
    #[serde(default)]
    last_event_sequence: u64,
    #[serde(default)]
    message: Option<String>,
    #[serde(default = "utc_now_iso")]
    created_at: String,
    #[serde(default = "utc_now_iso")]
    updated_at: String,
    #[serde(default)]
    heartbeat_at: Option<String>,
    #[serde(default)]
    accepted_files: Vec<FileManifest>,
    #[serde(default)]
    artifacts: Vec<ArtifactRecord>,
    #[serde(default)]
    telemetry: BTreeMap<String, Value>,
    #[serde(default)]
    result: Option<Value>,
}

#[derive(Debug, Clone)]
pub struct JobRecord {
    pub job_id: String,
    pub submission: NormalizedJobSubmission,
    pub state: JobState,
    pub last_event_sequence: u64,
    pub message: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub heartbeat_at: Option<String>,
    pub accepted_files: BTreeMap<String, FileManifest>,
    pub artifacts: Vec<ArtifactRecord>,
    pub telemetry: BTreeMap<String, Value>,
    pub result: Option<Value>,
}

impl JobRecord {
    fn new(job_id: String, submission: NormalizedJobSubmission) -> Self {
        let now = utc_now_iso();
        Self {
            job_id,
            submission,
            state: JobState::Uploading,
            last_event_sequence: 0,
            message: None,
            created_at: now.clone(),
            updated_at: now,
            heartbeat_at: None,
            accepted_files: BTreeMap::new(),
            artifacts: Vec::new(),
            telemetry: BTreeMap::new(),
            result: None,
        }
    }

    fn to_metadata_file(&self) -> JobMetadataFile {
        JobMetadataFile {
            job_id: self.job_id.clone(),
            submission: self.submission.clone(),
            state: self.state,
            last_event_sequence: self.last_event_sequence,
            message: self.message.clone(),
            created_at: self.created_at.clone(),
            updated_at: self.updated_at.clone(),
            heartbeat_at: self.heartbeat_at.clone(),
            accepted_files: self.accepted_files.values().cloned().collect(),
            artifacts: self.artifacts.clone(),
            telemetry: self.telemetry.clone(),
            result: self.result.clone(),
        }
    }

    fn from_metadata_file(meta: JobMetadataFile) -> Self {
        let mut accepted_files = BTreeMap::new();
        for item in meta.accepted_files {
            let key = manifest_key(item.role, &item.relative_path);
            accepted_files.insert(key, item);
        }
        Self {
            job_id: meta.job_id,
            submission: meta.submission,
            state: meta.state,
            last_event_sequence: meta.last_event_sequence,
            message: meta.message,
            created_at: meta.created_at,
            updated_at: meta.updated_at,
            heartbeat_at: meta.heartbeat_at,
            accepted_files,
            artifacts: meta.artifacts,
            telemetry: meta.telemetry,
            result: meta.result,
        }
    }

    pub fn missing_files(&self) -> Vec<FileManifest> {
        self.submission
            .files
            .iter()
            .filter(|entry| {
                let key = manifest_key(entry.role, &entry.relative_path);
                !self.accepted_files.contains_key(&key)
            })
            .cloned()
            .collect()
    }
}

fn manifest_key(role: FileRole, relative_path: &str) -> String {
    format!("{}:{relative_path}", role.as_str())
}

fn has_duplicate_manifests(files: &[FileManifest]) -> bool {
    let mut seen = HashSet::new();
    for item in files {
        if !seen.insert((item.role, item.relative_path.as_str())) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Default)]
pub struct JobQuery {
    pub attempt_id: Option<String>,
    pub source_capture_id: Option<String>,
    pub capture_session_id: Option<String>,
    pub runs_product_loop: Option<bool>,
    pub stage: Option<String>,
    pub include_refine: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChunkUploadResult {
    pub role: String,
    pub relative_path: String,
    pub received_bytes: u64,
    pub complete: bool,
    pub sha256_verified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GcReport {
    pub dry_run: bool,
    pub max_bytes: u64,
    pub max_age_days: f64,
    pub total_bytes_before: u64,
    pub total_bytes_after: u64,
    pub freed_bytes: u64,
    pub removed_jobs: Vec<String>,
    pub cleaned_staging_jobs: Vec<String>,
    pub removed_cache_files: Vec<String>,
    pub protected_jobs: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct JobStoreOptions {
    pub recover_interrupted: bool,
    pub max_splat_file_bytes: u64,
    pub max_job_upload_bytes: Option<u64>,
    pub min_free_disk_bytes: u64,
}

impl Default for JobStoreOptions {
    fn default() -> Self {
        Self {
            recover_interrupted: true,
            max_splat_file_bytes: DEFAULT_MAX_SPLAT_FILE_BYTES,
            max_job_upload_bytes: Some(DEFAULT_MAX_JOB_UPLOAD_BYTES),
            min_free_disk_bytes: DEFAULT_MIN_FREE_DISK_BYTES,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChunkUploadParams<'a> {
    pub job_id: &'a str,
    pub role: &'a str,
    pub relative_path: &'a str,
    pub offset: u64,
    pub total_bytes: u64,
    pub expected_sha256: &'a str,
    pub is_final: bool,
    pub data: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct RegisterArtifactParams<'a> {
    pub kind: &'a str,
    pub label: &'a str,
    pub file_path: &'a Path,
    pub content_type: &'a str,
    pub step: Option<u64>,
    pub camera_name: Option<&'a str>,
    pub psnr: Option<f64>,
    pub artifact_id: Option<&'a str>,
}

struct JobSignals {
    notify: Arc<Notify>,
    broadcast: broadcast::Sender<Value>,
}

impl JobSignals {
    fn new() -> Self {
        let (tx, _) = broadcast::channel(256);
        Self {
            notify: Arc::new(Notify::new()),
            broadcast: tx,
        }
    }
}

struct StoreInner {
    jobs: HashMap<String, JobRecord>,
    signals: HashMap<String, JobSignals>,
    file_locks: HashMap<String, Arc<Mutex<()>>>,
}

/// Thread-safe, async-friendly, disk-backed job store with capture cache and live SSE broadcast.
pub struct JobStore {
    data_dir: PathBuf,
    jobs_dir: PathBuf,
    cache_dir: PathBuf,
    max_splat_file_bytes: u64,
    max_job_upload_bytes: Option<u64>,
    min_free_disk_bytes: u64,
    inner: Mutex<StoreInner>,
}

impl JobStore {
    pub fn open(data_dir: impl AsRef<Path>, options: JobStoreOptions) -> Result<Self, StoreError> {
        fs::create_dir_all(data_dir.as_ref())?;
        let data_dir = lexical_canonicalize(data_dir.as_ref())?;
        let jobs_dir = data_dir.join("jobs");
        let cache_dir = data_dir.join("capture-cache");
        fs::create_dir_all(&jobs_dir)?;
        fs::create_dir_all(&cache_dir)?;

        let store = Self {
            data_dir,
            jobs_dir,
            cache_dir,
            max_splat_file_bytes: options.max_splat_file_bytes.max(1),
            max_job_upload_bytes: options.max_job_upload_bytes.map(|b| b.max(1)),
            min_free_disk_bytes: options.min_free_disk_bytes,
            inner: Mutex::new(StoreInner {
                jobs: HashMap::new(),
                signals: HashMap::new(),
                file_locks: HashMap::new(),
            }),
        };
        store.load_existing(options.recover_interrupted)?;
        Ok(store)
    }

    pub fn open_default(data_dir: impl AsRef<Path>) -> Result<Self, StoreError> {
        Self::open(data_dir, JobStoreOptions::default())
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn jobs_dir(&self) -> &Path {
        &self.jobs_dir
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    fn load_existing(&self, recover_interrupted: bool) -> Result<(), StoreError> {
        let mut meta_paths = Vec::new();
        if let Ok(entries) = fs::read_dir(&self.jobs_dir) {
            for entry in entries.flatten() {
                let meta_path = entry.path().join("job.json");
                if meta_path.is_file() {
                    meta_paths.push(meta_path);
                }
            }
        }
        meta_paths.sort();

        let mut to_interrupt = Vec::new();
        {
            let mut inner = self.inner.lock().unwrap();
            for meta_path in meta_paths {
                let Ok(raw) = fs::read_to_string(&meta_path) else {
                    continue;
                };
                let Ok(meta) = serde_json::from_str::<JobMetadataFile>(&raw) else {
                    continue;
                };
                let rec = JobRecord::from_metadata_file(meta);
                let jid = rec.job_id.clone();
                if recover_interrupted
                    && matches!(rec.state, JobState::Running | JobState::Queued)
                {
                    to_interrupt.push((jid.clone(), rec.artifacts.clone()));
                }
                inner.jobs.insert(jid.clone(), rec);
                inner.signals.insert(jid, JobSignals::new());
            }
        }

        for (jid, artifacts) in to_interrupt {
            let msg = "Job interrupted by worker restart";
            let res = json!({
                "status": "interrupted",
                "message": msg,
                "artifacts": artifacts,
            });
            let _ = self.finish_job(
                &jid,
                JobState::Interrupted,
                json!({
                    "kind": "failed",
                    "phase": "failed",
                    "detail": msg,
                    "result": res,
                }),
                Some(msg.to_string()),
                Some(res),
            );
        }

        Ok(())
    }

    pub fn job_dir(&self, job_id: &str) -> Result<PathBuf, StoreError> {
        Ok(safe_resolve_under(&self.jobs_dir, job_id, None)?)
    }

    pub fn input_dir(&self, job_id: &str, role: FileRole) -> Result<PathBuf, StoreError> {
        let jdir = self.job_dir(job_id)?;
        Ok(safe_resolve_under(
            &jdir,
            &format!("inputs/{}", role.folder_name()),
            None,
        )?)
    }

    pub fn safe_input_path(
        &self,
        job_id: &str,
        role: FileRole,
        relative_path: &str,
    ) -> Result<PathBuf, StoreError> {
        let rel = validate_relative_path(relative_path)?;
        let jdir = self.job_dir(job_id)?;
        Ok(safe_resolve_under(
            &jdir,
            &format!("inputs/{}/{rel}", role.folder_name()),
            None,
        )?)
    }

    pub fn artifacts_dir(&self, job_id: &str) -> Result<PathBuf, StoreError> {
        let jdir = self.job_dir(job_id)?;
        Ok(safe_resolve_under(&jdir, "artifacts", None)?)
    }

    pub fn events_log_path(&self, job_id: &str) -> Result<PathBuf, StoreError> {
        let jdir = self.job_dir(job_id)?;
        Ok(safe_resolve_under(&jdir, "events.jsonl", None)?)
    }

    fn cache_file_path(
        &self,
        source_capture_id: &str,
        relative_path: &str,
    ) -> Result<PathBuf, StoreError> {
        let safe_capture = validate_relative_path(&source_capture_id.replace('/', "_"))?;
        let rel = validate_relative_path(relative_path)?;
        Ok(safe_resolve_under(
            &self.cache_dir,
            &format!("{safe_capture}/{rel}"),
            None,
        )?)
    }

    fn file_lock_for(&self, key: &str) -> Arc<Mutex<()>> {
        let mut inner = self.inner.lock().unwrap();
        inner
            .file_locks
            .entry(key.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    fn check_storage_capacity(
        &self,
        required_bytes: u64,
        check_job_quota: bool,
    ) -> Result<(), StoreError> {
        if check_job_quota {
            if let Some(max_job) = self.max_job_upload_bytes {
                if required_bytes > max_job {
                    return Err(StoreError::StorageQuota(format!(
                        "Job declared upload size ({required_bytes} bytes) exceeds aggregate quota ({max_job} bytes)"
                    )));
                }
            }
        }
        if required_bytes == 0 {
            return Ok(());
        }
        if let Some(free_bytes) = available_disk_bytes(&self.data_dir) {
            let needed = required_bytes.saturating_add(self.min_free_disk_bytes);
            if free_bytes < needed {
                return Err(StoreError::StorageQuota(format!(
                    "Insufficient free disk space: need {required_bytes} bytes plus {} bytes headroom, only {free_bytes} bytes available",
                    self.min_free_disk_bytes
                )));
            }
        }
        Ok(())
    }

    fn persist_record(&self, rec: &JobRecord) -> Result<(), StoreError> {
        let jdir = self.job_dir(&rec.job_id)?;
        fs::create_dir_all(&jdir)?;
        let meta_path = jdir.join("job.json");
        let tmp_path = jdir.join("job.json.tmp");
        let serialized = serde_json::to_string_pretty(&rec.to_metadata_file())
            .map_err(|e| StoreError::Io(io::Error::other(e)))?;
        fs::write(&tmp_path, serialized)?;
        replace_file(&tmp_path, &meta_path)?;
        Ok(())
    }

    /// Create a job or idempotently attach to an existing one. Returns `(record, created)`.
    pub fn create_or_get_job(
        &self,
        raw_payload: &Value,
        allowed_refine_models: Option<&[String]>,
    ) -> Result<(JobRecord, bool), StoreError> {
        let raw_stage = raw_payload
            .get("stage")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        let raw_job_id = validate_job_id(raw_payload.get("jobId").and_then(Value::as_str))?;

        let mut inner = self.inner.lock().unwrap();

        let allow_legacy_dups = raw_job_id
            .as_deref()
            .and_then(|jid| inner.jobs.get(jid))
            .map(|existing| {
                matches!(raw_stage, "reconstruct" | "train")
                    && existing.submission.stage.as_str() == raw_stage
                    && has_duplicate_manifests(&existing.submission.files)
            })
            .unwrap_or(false);

        let mut submission = validate_job_submission(
            raw_payload,
            allowed_refine_models,
            self.max_splat_file_bytes,
            allow_legacy_dups,
        )?;
        let job_id = submission
            .job_id
            .clone()
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        submission.job_id = Some(job_id.clone());

        if let Some(existing) = inner.jobs.get(&job_id) {
            if existing.submission != submission {
                return Err(StoreError::Conflict(format!(
                    "Job {job_id:?} already exists with a different submission payload"
                )));
            }
            return Ok((existing.clone(), false));
        }

        // Check capture deduplication cache before computing required disk quota.
        let mut cached_matches: Vec<(FileManifest, PathBuf)> = Vec::new();
        let mut cached_keys: HashSet<String> = HashSet::new();
        if submission.reuse_cached_capture {
            for entry in &submission.files {
                if entry.role != FileRole::Capture {
                    continue;
                }
                let Ok(cached_path) =
                    self.cache_file_path(&submission.source_capture_id, &entry.relative_path)
                else {
                    continue;
                };
                if is_symlink_path(&cached_path) || !cached_path.is_file() {
                    continue;
                }
                let Ok(meta) = fs::metadata(&cached_path) else {
                    continue;
                };
                if meta.len() != entry.byte_count {
                    continue;
                }
                let Ok(digest) = sha256_file(&cached_path) else {
                    continue;
                };
                if digest != entry.sha256 {
                    continue;
                }
                cached_keys.insert(manifest_key(entry.role, &entry.relative_path));
                cached_matches.push((entry.clone(), cached_path));
            }
        }

        let required_bytes: u64 = submission
            .files
            .iter()
            .filter(|e| !cached_keys.contains(&manifest_key(e.role, &e.relative_path)))
            .map(|e| e.byte_count)
            .fold(0u64, u64::saturating_add);
        self.check_storage_capacity(required_bytes, true)?;

        let mut rec = JobRecord::new(job_id.clone(), submission.clone());
        let jdir = self.job_dir(&job_id)?;
        fs::create_dir_all(jdir.join("inputs").join("capture"))?;
        fs::create_dir_all(jdir.join("inputs").join("reconstruction"))?;
        if submission.stage == JobStage::Refine {
            fs::create_dir_all(jdir.join("inputs").join("splat"))?;
        }
        fs::create_dir_all(self.artifacts_dir(&job_id)?)?;
        let events_path = self.events_log_path(&job_id)?;
        if !events_path.exists() {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&events_path)?;
        }

        for (entry, cached_path) in cached_matches {
            let dest = self.safe_input_path(&job_id, FileRole::Capture, &entry.relative_path)?;
            if let Some(parent) = dest.parent() {
                ensure_no_symlink_dirs(&jdir, parent)?;
            }
            if fs::hard_link(&cached_path, &dest).is_err() {
                fs::copy(&cached_path, &dest)?;
            }
            let key = manifest_key(entry.role, &entry.relative_path);
            rec.accepted_files.insert(key, entry);
        }

        self.persist_record(&rec)?;
        inner.jobs.insert(job_id.clone(), rec.clone());
        inner.signals.entry(job_id).or_insert_with(JobSignals::new);
        Ok((rec, true))
    }

    pub fn get_job(&self, job_id: &str) -> Option<JobRecord> {
        self.inner.lock().unwrap().jobs.get(job_id).cloned()
    }

    pub fn creation_response(&self, rec: &JobRecord) -> Value {
        let accepted: Vec<&FileManifest> = rec.accepted_files.values().collect();
        let missing = rec.missing_files();
        json!({
            "jobId": rec.job_id,
            "stage": rec.submission.stage.as_str(),
            "state": rec.state.as_str(),
            "lastEventSequence": rec.last_event_sequence,
            "acceptedFiles": accepted,
            "missingFiles": missing,
            "chunkSizeBytes": DEFAULT_CHUNK_SIZE_BYTES,
            "heartbeatIntervalSeconds": DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
        })
    }

    pub fn summary_json(rec: &JobRecord) -> Value {
        json!({
            "jobId": rec.job_id,
            "stage": rec.submission.stage.as_str(),
            "attemptId": rec.submission.attempt_id,
            "sourceCaptureId": rec.submission.source_capture_id,
            "captureSessionId": rec.submission.capture_session_id,
            "state": rec.state.as_str(),
            "lastEventSequence": rec.last_event_sequence,
            "message": rec.message,
            "updatedAt": rec.updated_at,
            "heartbeatAt": rec.heartbeat_at,
            "telemetry": rec.telemetry,
        })
    }

    pub fn status_json(&self, rec: &JobRecord) -> Value {
        let accepted: Vec<&FileManifest> = rec.accepted_files.values().collect();
        let missing = rec.missing_files();
        let mut val = Self::summary_json(rec);
        if let Some(obj) = val.as_object_mut() {
            obj.insert("artifacts".to_string(), json!(rec.artifacts));
            obj.insert("result".to_string(), json!(rec.result));
            obj.insert("acceptedFiles".to_string(), json!(accepted));
            obj.insert("missingFiles".to_string(), json!(missing));
        }
        val
    }

    pub fn receive_file_chunk(
        &self,
        params: ChunkUploadParams<'_>,
    ) -> Result<ChunkUploadResult, StoreError> {
        let role = FileRole::parse(params.role)?;
        let rel = validate_relative_path(params.relative_path)?;
        let expected_digest = validate_sha256_hex(params.expected_sha256)?;

        let end_offset = params
            .offset
            .checked_add(params.data.len() as u64)
            .ok_or_else(|| StoreError::Validation("Chunk offset overflow".to_string()))?;
        if end_offset > params.total_bytes {
            return Err(StoreError::Validation(
                "Chunk exceeds declared totalBytes".to_string(),
            ));
        }
        if role == FileRole::Splat && params.total_bytes > self.max_splat_file_bytes {
            return Err(StoreError::Validation(format!(
                "Splat upload {rel:?} ({} bytes) exceeds maximum allowed size of {} bytes",
                params.total_bytes, self.max_splat_file_bytes
            )));
        }

        let key = manifest_key(role, &rel);
        let (declared, already_accepted, src_capture_id, jdir, part_rel) = {
            let inner = self.inner.lock().unwrap();
            let rec = inner
                .jobs
                .get(params.job_id)
                .ok_or_else(|| StoreError::NotFound(format!("Unknown job {}", params.job_id)))?;
            if !matches!(rec.state, JobState::Uploading | JobState::Queued) {
                return Err(StoreError::InvalidState(format!(
                    "Job {} is not accepting uploads (state={})",
                    params.job_id,
                    rec.state.as_str()
                )));
            }
            let declared = rec
                .submission
                .files
                .iter()
                .find(|item| item.role == role && item.relative_path == rel)
                .cloned()
                .ok_or_else(|| {
                    StoreError::Validation(format!(
                        "Undeclared file {key:?} for job {}",
                        params.job_id
                    ))
                })?;
            if declared.byte_count != params.total_bytes || declared.sha256 != expected_digest {
                return Err(StoreError::Validation(format!(
                    "File metadata mismatch for {key:?}"
                )));
            }

            let jdir = self.job_dir(params.job_id)?;
            let dest = self.safe_input_path(params.job_id, role, &rel)?;
            let part_rel = format!("{rel}.part");
            let part_path = self.safe_input_path(params.job_id, role, &part_rel)?;
            if is_symlink_path(&dest) || is_symlink_path(&part_path) {
                return Err(StoreError::Validation(format!(
                    "Symlink target not allowed for {rel:?}"
                )));
            }
            if let Some(parent) = dest.parent() {
                ensure_no_symlink_dirs(&jdir, parent)?;
            }
            (
                declared,
                rec.accepted_files.contains_key(&key),
                rec.submission.source_capture_id.clone(),
                jdir,
                part_rel,
            )
        };

        let file_lock = self.file_lock_for(&format!("{}:{key}", params.job_id));
        let _guard = file_lock.lock().unwrap();

        let dest = self.safe_input_path(params.job_id, role, &rel)?;
        let part_path = self.safe_input_path(params.job_id, role, &part_rel)?;
        if is_symlink_path(&dest) || is_symlink_path(&part_path) {
            return Err(StoreError::Validation(format!(
                "Symlink target not allowed for {rel:?}"
            )));
        }

        // Idempotent retry of already completed file: verify overlapping bytes match verbatim.
        if already_accepted && dest.is_file() {
            let mut f = open_regular_nofollow(&dest, false, false, false)?;
            f.seek(SeekFrom::Start(params.offset))?;
            let mut existing_slice = vec![0u8; params.data.len()];
            let mut read_len = 0usize;
            while read_len < existing_slice.len() {
                let n = f.read(&mut existing_slice[read_len..])?;
                if n == 0 {
                    break;
                }
                read_len += n;
            }
            if read_len != params.data.len() || existing_slice.as_slice() != params.data {
                return Err(StoreError::Validation(format!(
                    "Inconsistent retry at offset {} for completed file {rel:?}",
                    params.offset
                )));
            }
            return Ok(ChunkUploadResult {
                role: role.as_str().to_string(),
                relative_path: rel,
                received_bytes: params.total_bytes,
                complete: true,
                sha256_verified: true,
            });
        }

        let current_size = match fs::symlink_metadata(&part_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(StoreError::Validation(format!(
                        "Symlink target not allowed for {rel:?}"
                    )));
                }
                meta.len()
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => 0,
            Err(err) => return Err(StoreError::Io(err)),
        };

        if params.offset > current_size {
            return Err(StoreError::Validation(format!(
                "Chunk offset {} leaves a hole after {current_size} received bytes for {rel:?}",
                params.offset
            )));
        }

        let (tail, write_offset) = if params.offset < current_size {
            let overlap_len = (params.data.len() as u64).min(current_size - params.offset) as usize;
            if overlap_len > 0 {
                let mut f = open_regular_nofollow(&part_path, false, false, false)?;
                f.seek(SeekFrom::Start(params.offset))?;
                let mut existing = vec![0u8; overlap_len];
                f.read_exact(&mut existing)?;
                if existing.as_slice() != &params.data[..overlap_len] {
                    return Err(StoreError::Validation(format!(
                        "Inconsistent retry at offset {} for {rel:?}: bytes differ from previously uploaded data",
                        params.offset
                    )));
                }
            }
            (&params.data[overlap_len..], current_size)
        } else {
            (params.data, params.offset)
        };

        if !tail.is_empty() {
            self.check_storage_capacity(tail.len() as u64, false)?;
            let mut f = open_regular_nofollow(&part_path, true, true, false)?;
            f.seek(SeekFrom::Start(write_offset))?;
            f.write_all(tail)?;
            f.flush()?;
        } else if params.total_bytes == 0 && params.offset == 0 && !part_path.exists() {
            let _f = open_regular_nofollow(&part_path, true, true, true)?;
        }

        let received_bytes = match fs::symlink_metadata(&part_path) {
            Ok(meta) => meta.len(),
            Err(_) => 0,
        };

        let mut sha_verified = false;
        let mut complete = false;

        if params.is_final || (params.total_bytes == 0 && params.offset == 0) {
            if received_bytes != params.total_bytes {
                return Err(StoreError::Validation(format!(
                    "Incomplete file {rel:?}: expected {} bytes, received {received_bytes}",
                    params.total_bytes
                )));
            }
            let actual_digest = sha256_regular_nofollow(&part_path)?;
            if actual_digest != expected_digest {
                let _ = fs::remove_file(&part_path);
                return Err(StoreError::Validation(format!(
                    "SHA-256 mismatch for {rel:?}: expected {expected_digest}, got {actual_digest}"
                )));
            }
            if role == FileRole::Splat {
                if let Err(err) = validate_splat_ply_file(&part_path) {
                    let _ = fs::remove_file(&part_path);
                    return Err(StoreError::Validation(err.to_string()));
                }
            }

            let dest = self.safe_input_path(params.job_id, role, &rel)?;
            let part_path = self.safe_input_path(params.job_id, role, &part_rel)?;
            if is_symlink_path(&dest) || is_symlink_path(&part_path) {
                return Err(StoreError::Validation(format!(
                    "Symlink target not allowed for {rel:?}"
                )));
            }
            if let Some(parent) = dest.parent() {
                ensure_no_symlink_dirs(&jdir, parent)?;
            }
            replace_file(&part_path, &dest)?;
            sha_verified = true;
            complete = true;

            if role == FileRole::Capture {
                if let Ok(cached_path) = self.cache_file_path(&src_capture_id, &rel) {
                    if let Some(parent) = cached_path.parent() {
                        let _ = ensure_no_symlink_dirs(&self.cache_dir, parent);
                    }
                    if !cached_path.exists()
                        && !is_symlink_path(&cached_path)
                        && fs::hard_link(&dest, &cached_path).is_err()
                    {
                        let _ = fs::copy(&dest, &cached_path);
                    }
                }
            }

            let mut inner = self.inner.lock().unwrap();
            if let Some(rec_now) = inner.jobs.get_mut(params.job_id) {
                rec_now.accepted_files.insert(key, declared);
                rec_now.updated_at = utc_now_iso();
                self.persist_record(rec_now)?;
            }
        }

        Ok(ChunkUploadResult {
            role: role.as_str().to_string(),
            relative_path: rel,
            received_bytes,
            complete,
            sha256_verified: sha_verified,
        })
    }

    pub fn mark_state(
        &self,
        job_id: &str,
        state: JobState,
        message: Option<String>,
        result: Option<Value>,
    ) -> Result<JobRecord, StoreError> {
        let mut inner = self.inner.lock().unwrap();
        let rec = inner
            .jobs
            .get_mut(job_id)
            .ok_or_else(|| StoreError::NotFound(format!("Unknown job {job_id}")))?;
        rec.state = state;
        if let Some(m) = message {
            rec.message = Some(m);
        }
        if let Some(r) = result {
            rec.result = Some(r);
        }
        rec.updated_at = utc_now_iso();
        let snapshot = rec.clone();
        self.persist_record(&snapshot)?;
        if let Some(sig) = inner.signals.get(job_id) {
            sig.notify.notify_waiters();
        }
        Ok(snapshot)
    }

    pub fn touch_heartbeat(
        &self,
        job_id: &str,
        telemetry_updates: Option<BTreeMap<String, Value>>,
    ) {
        let mut inner = self.inner.lock().unwrap();
        let Some(rec) = inner.jobs.get_mut(job_id) else {
            return;
        };
        let now = utc_now_iso();
        rec.heartbeat_at = Some(now.clone());
        rec.updated_at = now;
        if let Some(updates) = telemetry_updates {
            for (k, v) in updates {
                rec.telemetry.insert(k, v);
            }
        }
        let snapshot = rec.clone();
        let _ = self.persist_record(&snapshot);
    }

    pub fn register_artifact(
        &self,
        job_id: &str,
        params: RegisterArtifactParams<'_>,
    ) -> Result<ArtifactRecord, StoreError> {
        let art_dir = lexical_canonicalize(&self.artifacts_dir(job_id)?)?;
        fs::create_dir_all(&art_dir)?;
        let mut resolved = lexical_canonicalize(params.file_path)?;

        let rel_path = match resolved.strip_prefix(&art_dir) {
            Ok(rel) => rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/"),
            Err(_) => {
                let fname = resolved
                    .file_name()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| StoreError::Validation("Invalid artifact filename".to_string()))?;
                let target = safe_resolve_under(&art_dir, fname, None)?;
                if let Some(parent) = target.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::copy(&resolved, &target)?;
                resolved = target;
                resolved
                    .strip_prefix(&art_dir)
                    .map_err(|_| StoreError::Validation("Artifact escapes artifacts dir".to_string()))?
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/")
            }
        };

        let byte_count = fs::metadata(&resolved)?.len();
        let sha256 = sha256_file(&resolved)?;
        let aid = params
            .artifact_id
            .map(str::to_string)
            .unwrap_or_else(|| format!("{}-{}", params.kind, &Uuid::new_v4().simple().to_string()[..10]));

        let entry = ArtifactRecord {
            id: aid,
            kind: params.kind.to_string(),
            label: params.label.to_string(),
            relative_path: rel_path,
            byte_count,
            sha256,
            content_type: params.content_type.to_string(),
            created_at: utc_now_iso(),
            step: params.step,
            camera_name: params.camera_name.map(str::to_string),
            psnr: params.psnr,
        };

        let mut inner = self.inner.lock().unwrap();
        let rec = inner
            .jobs
            .get_mut(job_id)
            .ok_or_else(|| StoreError::NotFound(format!("Unknown job {job_id}")))?;
        rec.artifacts.push(entry.clone());
        rec.updated_at = utc_now_iso();
        let snapshot = rec.clone();
        self.persist_record(&snapshot)?;
        Ok(entry)
    }

    pub fn resolve_artifact_path(
        &self,
        job_id: &str,
        artifact_id: &str,
    ) -> Option<(ArtifactRecord, PathBuf)> {
        let inner = self.inner.lock().unwrap();
        let rec = inner.jobs.get(job_id)?;
        let art = rec.artifacts.iter().find(|a| a.id == artifact_id)?.clone();
        let art_dir = self.artifacts_dir(job_id).ok()?;
        let path = safe_resolve_under(&art_dir, &art.relative_path, None).ok()?;
        if !path.is_file() {
            return None;
        }
        Some((art, path))
    }

    fn append_event_locked(
        &self,
        rec: &mut JobRecord,
        event_payload: Value,
    ) -> Result<Value, StoreError> {
        let seq = rec.last_event_sequence + 1;
        let now = utc_now_iso();
        let mut obj = match event_payload {
            Value::Object(map) => map,
            _ => serde_json::Map::new(),
        };
        obj.insert("sequence".to_string(), json!(seq));
        obj.entry("occurredAt".to_string())
            .or_insert_with(|| Value::String(now.clone()));
        obj.entry("stage".to_string())
            .or_insert_with(|| Value::String(rec.submission.stage.as_str().to_string()));

        let event = Value::Object(obj);
        let line = serde_json::to_string(&event)
            .map_err(|e| StoreError::Io(io::Error::other(e)))?;

        let events_path = self.events_log_path(&rec.job_id)?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&events_path)?;
        writeln!(file, "{line}")?;
        file.flush()?;

        rec.last_event_sequence = seq;
        rec.updated_at = now.clone();
        rec.heartbeat_at = Some(now);
        for key in ["gpu", "training", "reconstruction", "eval"] {
            if let Some(sub) = event.get(key) {
                if sub.is_object() {
                    rec.telemetry.insert(key.to_string(), sub.clone());
                }
            }
        }
        if let Some(detail) = event.get("detail").and_then(Value::as_str) {
            if !detail.is_empty() {
                rec.message = Some(detail.to_string());
            }
        }

        Ok(event)
    }

    /// Append one durably sequenced event to `events.jsonl` and wake all SSE / broadcast listeners.
    pub fn append_event(
        &self,
        job_id: &str,
        event_payload: Value,
    ) -> Result<Value, StoreError> {
        let mut inner = self.inner.lock().unwrap();
        let rec = inner
            .jobs
            .get_mut(job_id)
            .ok_or_else(|| StoreError::NotFound(format!("Unknown job {job_id}")))?;
        let event = self.append_event_locked(rec, event_payload)?;
        let snapshot = rec.clone();
        self.persist_record(&snapshot)?;
        if let Some(sig) = inner.signals.get(job_id) {
            let _ = sig.broadcast.send(event.clone());
            sig.notify.notify_waiters();
        }
        Ok(event)
    }

    /// Atomically commit a terminal event and terminal state under one lock.
    pub fn finish_job(
        &self,
        job_id: &str,
        state: JobState,
        event_payload: Value,
        message: Option<String>,
        result: Option<Value>,
    ) -> Result<Option<Value>, StoreError> {
        let mut inner = self.inner.lock().unwrap();
        let Some(rec) = inner.jobs.get_mut(job_id) else {
            return Ok(None);
        };
        if rec.state.is_terminal() {
            return Ok(None);
        }
        let event = self.append_event_locked(rec, event_payload)?;
        rec.state = state;
        if let Some(m) = message {
            rec.message = Some(m);
        }
        if let Some(r) = result {
            rec.result = Some(r);
        }
        rec.updated_at = utc_now_iso();
        let snapshot = rec.clone();
        self.persist_record(&snapshot)?;
        if let Some(sig) = inner.signals.get(job_id) {
            let _ = sig.broadcast.send(event.clone());
            sig.notify.notify_waiters();
        }
        Ok(Some(event))
    }

    /// Subscribe to live broadcasted events for a job (useful for native GUI clients).
    pub fn subscribe_events(&self, job_id: &str) -> Option<broadcast::Receiver<Value>> {
        let inner = self.inner.lock().unwrap();
        inner.signals.get(job_id).map(|s| s.broadcast.subscribe())
    }

    pub fn read_events_after(&self, job_id: &str, after_sequence: u64) -> Result<Vec<Value>, StoreError> {
        let path = self.events_log_path(job_id)?;
        if !path.is_file() {
            return Ok(Vec::new());
        }
        let file = File::open(&path)?;
        let reader = BufReader::new(file);
        let mut events = Vec::new();
        for line in reader.lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let item: Value = serde_json::from_str(trimmed)
                .map_err(|e| StoreError::Io(io::Error::new(io::ErrorKind::InvalidData, e)))?;
            let seq = item
                .get("sequence")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            if seq > after_sequence {
                events.push(item);
            }
        }
        Ok(events)
    }

    /// Wait asynchronously until events arrive after `after_sequence`, job becomes terminal, or `timeout` elapses.
    pub async fn wait_for_events(
        &self,
        job_id: &str,
        after_sequence: u64,
        timeout: Duration,
    ) -> (Vec<Value>, Option<JobState>) {
        let notify = {
            let inner = self.inner.lock().unwrap();
            let Some(rec) = inner.jobs.get(job_id) else {
                return (Vec::new(), None);
            };
            if rec.last_event_sequence > after_sequence {
                let events = self.read_events_after(job_id, after_sequence).unwrap_or_default();
                return (events, Some(rec.state));
            }
            if rec.state.is_terminal() {
                return (Vec::new(), Some(rec.state));
            }
            inner
                .signals
                .get(job_id)
                .map(|s| s.notify.clone())
        };

        let Some(notify) = notify else {
            return (Vec::new(), None);
        };

        // Register waiter before re-checking state so no wakeup can be missed between lock drop & await.
        let mut notified = Box::pin(notify.notified());
        notified.as_mut().enable();

        {
            let inner = self.inner.lock().unwrap();
            let Some(rec) = inner.jobs.get(job_id) else {
                return (Vec::new(), None);
            };
            if rec.last_event_sequence > after_sequence {
                let events = self.read_events_after(job_id, after_sequence).unwrap_or_default();
                return (events, Some(rec.state));
            }
            if rec.state.is_terminal() {
                return (Vec::new(), Some(rec.state));
            }
        }

        let _ = tokio::time::timeout(timeout, notified).await;

        let state = self
            .inner
            .lock()
            .unwrap()
            .jobs
            .get(job_id)
            .map(|r| r.state);
        if state.is_none() {
            return (Vec::new(), None);
        }
        let events = self.read_events_after(job_id, after_sequence).unwrap_or_default();
        (events, state)
    }

    pub fn query_jobs(&self, query: &JobQuery) -> Vec<Value> {
        let inner = self.inner.lock().unwrap();
        let mut results: Vec<(String, Value)> = Vec::new();
        for rec in inner.jobs.values() {
            let sub = &rec.submission;
            if let Some(ref stage) = query.stage {
                if sub.stage.as_str() != stage {
                    continue;
                }
            } else if !query.include_refine && sub.stage == JobStage::Refine {
                continue;
            }
            if let Some(ref attempt_id) = query.attempt_id {
                if &sub.attempt_id != attempt_id {
                    continue;
                }
            }
            if let Some(ref src) = query.source_capture_id {
                if &sub.source_capture_id != src {
                    continue;
                }
            }
            if let Some(ref sess) = query.capture_session_id {
                if sub.capture_session_id.as_deref() != Some(sess.as_str()) {
                    continue;
                }
            }
            if let Some(runs_loop) = query.runs_product_loop {
                if sub.runs_product_loop != runs_loop {
                    continue;
                }
            }
            results.push((rec.updated_at.clone(), Self::summary_json(rec)));
        }
        results.sort_by(|a, b| b.0.cmp(&a.0));
        results.into_iter().map(|(_, v)| v).collect()
    }

    pub fn disk_usage(&self) -> DiskUsage {
        disk_usage_at(&self.data_dir)
    }

    fn job_timestamp(&self, rec: &JobRecord) -> f64 {
        let mut vals = Vec::new();
        if let Some(ts) = parse_iso_timestamp(&rec.updated_at) {
            vals.push(ts);
        }
        if let Ok(jdir) = self.job_dir(&rec.job_id) {
            if let Ok(meta) = fs::metadata(jdir.join("job.json")) {
                if let Ok(mtime) = meta.modified() {
                    vals.push(system_time_to_secs(mtime));
                }
            }
        }
        vals.into_iter()
            .fold(None::<f64>, |acc, x| Some(acc.map_or(x, |a| a.min(x))))
            .unwrap_or_else(|| system_time_to_secs(SystemTime::now()))
    }

    fn staging_paths_for_job(&self, job_id: &str) -> Vec<PathBuf> {
        let Ok(jdir) = self.job_dir(job_id) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for name in ["inputs", "work"]
            .into_iter()
            .chain(STAGING_FILENAMES.iter().copied())
        {
            let p = jdir.join(name);
            if p.exists() {
                out.push(p);
            }
        }
        out
    }

    fn iter_unprotected_cache_files(
        &self,
        protected_captures: &HashSet<String>,
    ) -> Vec<(f64, PathBuf, u64)> {
        let mut files = Vec::new();
        let Ok(entries) = fs::read_dir(&self.cache_dir) else {
            return files;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if protected_captures.contains(&name) {
                continue;
            }
            let p = entry.path();
            let mut stack = vec![p];
            while let Some(item) = stack.pop() {
                let Ok(meta) = fs::symlink_metadata(&item) else {
                    continue;
                };
                if meta.file_type().is_symlink() {
                    continue;
                }
                if meta.is_dir() {
                    if let Ok(sub) = fs::read_dir(&item) {
                        for se in sub.flatten() {
                            stack.push(se.path());
                        }
                    }
                } else if meta.is_file() {
                    let mtime = meta
                        .modified()
                        .map(system_time_to_secs)
                        .unwrap_or(0.0);
                    files.push((mtime, item, meta.len()));
                }
            }
        }
        files.sort_by(|a, b| a.0.total_cmp(&b.0));
        files
    }

    /// Plan and optionally apply age + size-budget LRU eviction while protecting active work.
    pub fn garbage_collect(
        &self,
        max_bytes: u64,
        max_age_days: f64,
        dry_run: bool,
        protected_job_ids: Option<&HashSet<String>>,
        min_artifact_retention_seconds: f64,
    ) -> GcReport {
        let now = system_time_to_secs(SystemTime::now());
        let cutoff = now - max_age_days.max(0.0) * 86_400.0;
        let recent_cutoff = now - min_artifact_retention_seconds.max(0.0);

        let mut inner = self.inner.lock().unwrap();
        let mut protected: HashSet<String> = protected_job_ids.cloned().unwrap_or_default();
        for (jid, rec) in &inner.jobs {
            if !rec.state.is_terminal() {
                protected.insert(jid.clone());
            }
        }
        let protected_captures: HashSet<String> = protected
            .iter()
            .filter_map(|jid| inner.jobs.get(jid))
            .map(|rec| rec.submission.source_capture_id.replace('/', "_"))
            .collect();

        let before_bytes = dir_size_bytes(&self.jobs_dir)
            .saturating_add(dir_size_bytes(&self.cache_dir));
        let mut remaining = before_bytes;

        let mut terminal_jobs: Vec<(f64, String, PathBuf, u64)> = inner
            .jobs
            .iter()
            .filter(|(jid, _)| !protected.contains(*jid))
            .filter_map(|(jid, rec)| {
                let jdir = self.job_dir(jid).ok()?;
                if !jdir.exists() {
                    return None;
                }
                let size = dir_size_bytes(&jdir);
                Some((self.job_timestamp(rec), jid.clone(), jdir, size))
            })
            .collect();
        terminal_jobs.sort_by(|a, b| a.0.total_cmp(&b.0));

        let cache_files = self.iter_unprotected_cache_files(&protected_captures);

        let mut jobs_to_remove: Vec<(String, PathBuf)> = Vec::new();
        let mut removed_job_ids: HashSet<String> = HashSet::new();
        let mut staging_to_strip: Vec<(String, Vec<PathBuf>)> = Vec::new();
        let mut stripped_bytes: HashMap<String, u64> = HashMap::new();
        let mut cache_to_remove: Vec<PathBuf> = Vec::new();
        let mut removed_cache_set: HashSet<PathBuf> = HashSet::new();

        // 1. Expired terminal jobs and cache files.
        for (ts, jid, jdir, size) in &terminal_jobs {
            if *ts <= cutoff {
                removed_job_ids.insert(jid.clone());
                jobs_to_remove.push((jid.clone(), jdir.clone()));
                remaining = remaining.saturating_sub(*size);
            }
        }
        for (mtime, fpath, size) in &cache_files {
            if *mtime <= cutoff {
                removed_cache_set.insert(fpath.clone());
                cache_to_remove.push(fpath.clone());
                remaining = remaining.saturating_sub(*size);
            }
        }

        // 2a. Over budget: strip staging/inputs from surviving terminal jobs first.
        if remaining > max_bytes {
            for (_, jid, _, _) in &terminal_jobs {
                if remaining <= max_bytes {
                    break;
                }
                if removed_job_ids.contains(jid) {
                    continue;
                }
                let paths = self.staging_paths_for_job(jid);
                let freed: u64 = paths
                    .iter()
                    .map(|p| {
                        if p.is_dir() {
                            dir_size_bytes(p)
                        } else {
                            fs::metadata(p).map(|m| m.len()).unwrap_or(0)
                        }
                    })
                    .sum();
                if freed > 0 {
                    staging_to_strip.push((jid.clone(), paths));
                    stripped_bytes.insert(jid.clone(), freed);
                    remaining = remaining.saturating_sub(freed);
                }
            }
        }

        // 2b. Over budget: evict oldest unprotected capture-cache files.
        if remaining > max_bytes {
            for (_, fpath, size) in &cache_files {
                if remaining <= max_bytes {
                    break;
                }
                if !removed_cache_set.contains(fpath) {
                    removed_cache_set.insert(fpath.clone());
                    cache_to_remove.push(fpath.clone());
                    remaining = remaining.saturating_sub(*size);
                }
            }
        }

        // 2c. Over budget: evict oldest remaining terminal jobs outside retention grace window.
        if remaining > max_bytes {
            for (ts, jid, jdir, orig_size) in &terminal_jobs {
                if remaining <= max_bytes {
                    break;
                }
                if !removed_job_ids.contains(jid) && *ts <= recent_cutoff {
                    let residual = orig_size.saturating_sub(stripped_bytes.get(jid).copied().unwrap_or(0));
                    removed_job_ids.insert(jid.clone());
                    jobs_to_remove.push((jid.clone(), jdir.clone()));
                    remaining = remaining.saturating_sub(residual);
                }
            }
        }

        if !dry_run {
            for (jid, jdir) in &jobs_to_remove {
                let _ = fs::remove_dir_all(jdir);
                inner.jobs.remove(jid);
                inner.signals.remove(jid);
                let prefix = format!("{jid}:");
                inner.file_locks.retain(|k, _| !k.starts_with(&prefix));
            }
            for (jid, paths) in &staging_to_strip {
                if removed_job_ids.contains(jid) {
                    continue;
                }
                for sp in paths {
                    if sp.is_dir() {
                        let _ = fs::remove_dir_all(sp);
                    } else {
                        let _ = fs::remove_file(sp);
                    }
                }
            }
            for fpath in &cache_to_remove {
                let _ = fs::remove_file(fpath);
            }
            prune_empty_dirs(&self.cache_dir, &self.cache_dir);
        }

        let after_bytes = if dry_run {
            remaining
        } else {
            dir_size_bytes(&self.jobs_dir).saturating_add(dir_size_bytes(&self.cache_dir))
        };

        let mut protected_sorted: Vec<String> = protected.into_iter().collect();
        protected_sorted.sort();

        GcReport {
            dry_run,
            max_bytes,
            max_age_days,
            total_bytes_before: before_bytes,
            total_bytes_after: after_bytes,
            freed_bytes: before_bytes.saturating_sub(after_bytes),
            removed_jobs: jobs_to_remove.into_iter().map(|(id, _)| id).collect(),
            cleaned_staging_jobs: staging_to_strip.into_iter().map(|(id, _)| id).collect(),
            removed_cache_files: cache_to_remove
                .into_iter()
                .map(|p| {
                    p.strip_prefix(&self.cache_dir)
                        .map(|r| {
                            r.components()
                                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                                .collect::<Vec<_>>()
                                .join("/")
                        })
                        .unwrap_or_else(|_| {
                            p.file_name()
                                .map(|s| s.to_string_lossy().into_owned())
                                .unwrap_or_default()
                        })
                })
                .collect(),
            protected_jobs: protected_sorted,
        }
    }
}

fn prune_empty_dirs(root: &Path, current: &Path) {
    let Ok(entries) = fs::read_dir(current) else {
        return;
    };
    let mut has_children = false;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() && !is_symlink_path(&p) {
            prune_empty_dirs(root, &p);
            if p.exists() {
                has_children = true;
            }
        } else {
            has_children = true;
        }
    }
    if current != root && !has_children {
        let _ = fs::remove_dir(current);
    }
}
