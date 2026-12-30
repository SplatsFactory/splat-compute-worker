//! Protocol constants, serde models, strict validation, path safety, hashing, and secret redaction
//! for Splats Compute HTTP v1.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

use chrono::Utc;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const PROTOCOL_VERSION: u32 = 1;
pub const DEFAULT_CHUNK_SIZE_BYTES: u64 = 4 * 1024 * 1024; // 4 MiB
pub const DEFAULT_HEARTBEAT_INTERVAL_SECONDS: u64 = 15;
pub const MAX_JSON_BODY_BYTES: usize = 1024 * 1024; // 1 MiB
pub const MAX_PUT_CHUNK_BYTES: usize = 8 * 1024 * 1024; // 8 MiB
pub const DEFAULT_MAX_SPLAT_FILE_BYTES: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB

pub const VALID_COORDINATE_SPACES: &[&str] = &["parent-ply-v1"];
pub const VALID_REFINE_MODES: &[&str] = &[
    "repair_artifacts",
    "water_reflective",
    "fill_angles",
    "sky_outpaint",
];
pub const VALID_REFINE_STRENGTHS: &[&str] = &["conservative", "balanced", "aggressive"];
pub const VALID_SURFACE_KINDS: &[&str] = &["water", "glass"];
pub const VALID_CAMERA_GROUPINGS: &[&str] = &["single", "auto", "per_folder"];
pub const VALID_MATCHERS: &[&str] = &["exhaustive", "sequential", "pairs"];

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("{0}")]
    Validation(String),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}

impl ProtocolError {
    pub fn validation(msg: impl Into<String>) -> Self {
        Self::Validation(msg.into())
    }
}

/// Return true only for explicit loopback hostnames/addresses.
pub fn is_loopback_host(host: &str) -> bool {
    matches!(
        host.trim().to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1"
    )
}

/// Return an ISO-8601 UTC timestamp with `Z` suffix.
pub fn utc_now_iso() -> String {
    Utc::now().format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string()
}

/// Compute lowercase hex SHA-256 of an in-memory byte slice.
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

/// Compute lowercase hex SHA-256 of a file using streaming reads.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    sha256_reader(&mut file)
}

/// Compute lowercase hex SHA-256 from any reader.
pub fn sha256_reader<R: Read>(reader: &mut R) -> io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Validate and lowercase a 64-character hexadecimal SHA-256 digest.
pub fn validate_sha256_hex(value: &str) -> Result<String, ProtocolError> {
    let lowered = value.trim().to_ascii_lowercase();
    if lowered.len() != 64 || !lowered.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ProtocolError::validation(format!(
            "Invalid SHA-256 hex digest: {value:?}"
        )));
    }
    Ok(lowered)
}

// ---------------------------------------------------------------------------
// Enums & Serde Models
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobStage {
    Reconstruct,
    Train,
    Refine,
}

impl JobStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Reconstruct => "reconstruct",
            Self::Train => "train",
            Self::Refine => "refine",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, ProtocolError> {
        match raw.trim() {
            "reconstruct" => Ok(Self::Reconstruct),
            "train" => Ok(Self::Train),
            "refine" => Ok(Self::Refine),
            other => Err(ProtocolError::validation(format!(
                "stage must be one of [\"reconstruct\", \"refine\", \"train\"], got {other:?}"
            ))),
        }
    }

    pub fn initial_phase(&self) -> &'static str {
        match self {
            Self::Reconstruct => "reconstructing",
            Self::Train => "training",
            Self::Refine => "refining",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FileRole {
    Capture,
    Reconstruction,
    Splat,
}

impl FileRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Capture => "capture",
            Self::Reconstruction => "reconstruction",
            Self::Splat => "splat",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, ProtocolError> {
        match raw.trim() {
            "capture" => Ok(Self::Capture),
            "reconstruction" => Ok(Self::Reconstruction),
            "splat" => Ok(Self::Splat),
            other => Err(ProtocolError::validation(format!(
                "Unsupported file role: {other:?}"
            ))),
        }
    }

    pub fn folder_name(&self) -> &'static str {
        self.as_str()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobState {
    Uploading,
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
    Interrupted,
}

impl JobState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Uploading => "uploading",
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Interrupted => "interrupted",
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Failed | Self::Cancelled | Self::Interrupted
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefineModelDescriptor {
    pub id: String,
    pub modes: Vec<String>,
    pub license: String,
    pub requires_reference_frames: bool,
    pub requires_reconstruction: bool,
}

pub fn get_refine_model_descriptor(model_id: &str) -> Option<RefineModelDescriptor> {
    match model_id {
        "difix_ref" => Some(RefineModelDescriptor {
            id: "difix_ref".to_string(),
            modes: vec![
                "repair_artifacts".to_string(),
                "water_reflective".to_string(),
                "fill_angles".to_string(),
                "sky_outpaint".to_string(),
            ],
            license: "non-commercial".to_string(),
            requires_reference_frames: true,
            requires_reconstruction: true,
        }),
        "genfusion" => Some(RefineModelDescriptor {
            id: "genfusion".to_string(),
            modes: vec![
                "repair_artifacts".to_string(),
                "water_reflective".to_string(),
                "fill_angles".to_string(),
            ],
            license: "commercial".to_string(),
            requires_reference_frames: true,
            requires_reconstruction: true,
        }),
        "mock" => Some(RefineModelDescriptor {
            id: "mock".to_string(),
            modes: vec![
                "repair_artifacts".to_string(),
                "water_reflective".to_string(),
                "fill_angles".to_string(),
                "sky_outpaint".to_string(),
            ],
            license: "commercial".to_string(),
            requires_reference_frames: false,
            requires_reconstruction: false,
        }),
        _ => None,
    }
}

pub fn registered_refine_model_ids() -> &'static [&'static str] {
    &["difix_ref", "genfusion", "mock"]
}

pub fn descriptors_for_models<S: AsRef<str>>(model_ids: &[S]) -> Vec<RefineModelDescriptor> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for mid in model_ids {
        let s = mid.as_ref();
        if seen.contains(s) {
            continue;
        }
        if let Some(desc) = get_refine_model_descriptor(s) {
            seen.insert(s.to_string());
            out.push(desc);
        }
    }
    out
}

/// Read operator opt-in refine models from environment variables (`SPLAT_REFINE_MODELS`,
/// `SPLAT_ENABLE_DIFIX_REF`, `SPLAT_ENABLE_GENFUSION`).
pub fn parse_env_refine_models() -> Vec<String> {
    let mut models = Vec::new();
    if let Ok(raw) = std::env::var("SPLAT_REFINE_MODELS") {
        for item in raw.split(',') {
            let name = item.trim();
            if name != "mock"
                && get_refine_model_descriptor(name).is_some()
                && !models.iter().any(|m| m == name)
            {
                models.push(name.to_string());
            }
        }
    }
    for (env_key, model_id) in [
        ("SPLAT_ENABLE_DIFIX_REF", "difix_ref"),
        ("SPLAT_ENABLE_GENFUSION", "genfusion"),
    ] {
        if let Ok(val) = std::env::var(env_key) {
            if matches!(val.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
                && !models.iter().any(|m| m == model_id)
            {
                models.push(model_id.to_string());
            }
        }
    }
    models
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileManifest {
    pub role: FileRole,
    pub relative_path: String,
    pub byte_count: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReconstructionConfig {
    pub solver: String,
    pub matcher: String,
    pub camera_model: String,
    pub single_camera: bool,
    pub use_gpu: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_grouping: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_models_by_group: Option<BTreeMap<String, String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub match_pairs_path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingConfig {
    pub trainer: String,
    pub iterations: i64,
    pub max_splats: i64,
    pub max_resolution: i64,
    pub preview_interval_steps: i64,
    pub preview_max_splats: i64,
    pub preview_render_interval_steps: i64,
    /// Omitted when unset so existing normalized submissions stay byte-for-byte identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_split_every: Option<u32>,
    pub scene_prep: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SurfaceConstraint {
    pub kind: String,
    pub center: [f64; 3],
    #[serde(rename = "rotationXYZW")]
    pub rotation_xyzw: [f64; 4],
    #[serde(rename = "halfExtentsXZ")]
    pub half_extents_xz: [f64; 2],
    pub thickness_meters: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TargetCamera {
    pub id: String,
    pub world_to_camera: [[f64; 4]; 4],
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefineConfig {
    pub mode: String,
    pub model: String,
    pub strength: String,
    pub distill_steps: u32,
    pub anchor_real_view_weight: f64,
    pub preview_interval_steps: u32,
    pub coordinate_space: String,
    pub meters_per_source_unit: Option<f64>,
    pub surface_constraints: Vec<SurfaceConstraint>,
    pub target_cameras: Vec<TargetCamera>,
    /// What was brushed for repair. Absent means the whole splat.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub repair_region: Vec<RepairBall>,
}

/// A ball in the splat's own PLY coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RepairBall {
    pub center: [f64; 3],
    pub radius: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NormalizedJobSubmission {
    pub job_id: Option<String>,
    pub stage: JobStage,
    pub attempt_id: String,
    pub source_capture_id: String,
    pub component_id: Option<Value>,
    pub capture_session_id: Option<String>,
    pub runs_product_loop: bool,
    pub reuse_cached_capture: bool,
    pub reconstruction_config: ReconstructionConfig,
    pub training_config: TrainingConfig,
    pub files: Vec<FileManifest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refine_config: Option<RefineConfig>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactRecord {
    pub id: String,
    pub kind: String,
    pub label: String,
    pub relative_path: String,
    pub byte_count: u64,
    pub sha256: String,
    pub content_type: String,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub psnr: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CameraGroupStat {
    pub group: String,
    pub total_images: usize,
    pub registered_images: usize,
    pub camera_model: String,
}

// ---------------------------------------------------------------------------
// Path Safety & Symlink Guards
// ---------------------------------------------------------------------------

/// Validate and normalize a POSIX relative path against traversal attacks.
pub fn validate_relative_path(relative_path: &str) -> Result<String, ProtocolError> {
    if relative_path.is_empty() || relative_path.contains('\0') {
        return Err(ProtocolError::validation(
            "Relative path must be a non-empty string without null bytes.",
        ));
    }
    if relative_path.starts_with('/') || relative_path.starts_with('\\') {
        return Err(ProtocolError::validation(format!(
            "Absolute path not allowed: {relative_path:?}"
        )));
    }
    let bytes = relative_path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(ProtocolError::validation(format!(
            "Drive-prefixed path not allowed: {relative_path:?}"
        )));
    }

    let replaced = relative_path.replace('\\', "/");
    let mut stack: Vec<&str> = Vec::new();
    for seg in replaced.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if let Some(last) = stack.last() {
                if *last != ".." {
                    stack.pop();
                    continue;
                }
            }
            stack.push("..");
        } else {
            stack.push(seg);
        }
    }

    if stack.is_empty() {
        return Err(ProtocolError::validation(format!(
            "Path traversal not allowed: {relative_path:?}"
        )));
    }
    if stack[0] == ".." || stack.contains(&"..") {
        return Err(ProtocolError::validation(format!(
            "Path traversal not allowed: {relative_path:?}"
        )));
    }
    Ok(stack.join("/"))
}

fn is_symlink_path(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

/// Resolve a path like Python's `Path.resolve()` even when trailing components do not yet exist.
pub fn lexical_canonicalize(path: &Path) -> io::Result<PathBuf> {
    if path.exists() {
        return std::fs::canonicalize(path);
    }
    let mut suffix = Vec::new();
    let mut cursor = path;
    while !cursor.exists() {
        if let Some(name) = cursor.file_name() {
            suffix.push(name.to_os_string());
        } else {
            break;
        }
        match cursor.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => cursor = parent,
            _ => break,
        }
    }
    let mut base = if cursor.exists() {
        std::fs::canonicalize(cursor)?
    } else {
        let mut clean = PathBuf::new();
        for comp in cursor.components() {
            match comp {
                Component::CurDir => {}
                Component::ParentDir => {
                    clean.pop();
                }
                other => clean.push(other.as_os_str()),
            }
        }
        clean
    };
    for part in suffix.into_iter().rev() {
        base.push(part);
    }
    Ok(base)
}

fn reject_symlink_chain(base: &Path, target: &Path, label: &str) -> Result<(), ProtocolError> {
    if is_symlink_path(base) {
        return Err(ProtocolError::validation(format!(
            "Symlink path component not allowed: {label:?}"
        )));
    }
    let rel = target.strip_prefix(base).map_err(|_| {
        ProtocolError::validation(format!("Path escapes trusted root directory: {label:?}"))
    })?;
    let mut cursor = base.to_path_buf();
    for comp in rel.components() {
        cursor.push(comp.as_os_str());
        if is_symlink_path(&cursor) {
            return Err(ProtocolError::validation(format!(
                "Symlink path component not allowed: {label:?}"
            )));
        }
    }
    Ok(())
}

/// Resolve `relative_path` strictly inside `root` while rejecting any symlink component.
pub fn safe_resolve_under(
    root: &Path,
    relative_path: &str,
    trusted_root: Option<&Path>,
) -> Result<PathBuf, ProtocolError> {
    let normalized = validate_relative_path(relative_path)?;
    if let Some(trusted) = trusted_root {
        reject_symlink_chain(trusted, root, relative_path)?;
    } else if is_symlink_path(root) {
        return Err(ProtocolError::validation(format!(
            "Symlink root directory not allowed: {root:?}"
        )));
    }

    let root_resolved = lexical_canonicalize(root)?;
    if let Some(trusted) = trusted_root {
        let trusted_resolved = lexical_canonicalize(trusted)?;
        if !root_resolved.starts_with(&trusted_resolved) {
            return Err(ProtocolError::validation(format!(
                "Root directory escapes trusted root: {root:?}"
            )));
        }
    }

    let mut cursor = root_resolved.clone();
    for seg in normalized.split('/') {
        if seg.is_empty() {
            continue;
        }
        cursor.push(seg);
        if is_symlink_path(&cursor) {
            return Err(ProtocolError::validation(format!(
                "Symlink path component not allowed: {relative_path:?}"
            )));
        }
    }

    let target = lexical_canonicalize(&cursor)?;
    if !target.starts_with(&root_resolved) {
        return Err(ProtocolError::validation(format!(
            "Path escapes root directory: {relative_path:?}"
        )));
    }
    Ok(target)
}

/// Create directories component-by-component from `trusted_base` to `target_dir`, rejecting symlinks.
pub fn ensure_no_symlink_dirs(trusted_base: &Path, target_dir: &Path) -> Result<(), ProtocolError> {
    if is_symlink_path(trusted_base) {
        return Err(ProtocolError::validation(format!(
            "Symlink root directory not allowed: {trusted_base:?}"
        )));
    }
    let base_resolved = lexical_canonicalize(trusted_base)?;
    let rel = target_dir
        .strip_prefix(&base_resolved)
        .or_else(|_| target_dir.strip_prefix(trusted_base))
        .map_err(|_| {
            ProtocolError::validation(format!("Directory escapes trusted base: {target_dir:?}"))
        })?;

    let mut cursor = base_resolved;
    for comp in rel.components() {
        let seg = comp.as_os_str();
        cursor.push(seg);
        if is_symlink_path(&cursor) {
            return Err(ProtocolError::validation(format!(
                "Symlink directory component not allowed: {seg:?}"
            )));
        }
        if !cursor.exists() {
            std::fs::create_dir(&cursor)?;
        }
        let meta = std::fs::symlink_metadata(&cursor)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(ProtocolError::validation(format!(
                "Non-directory or symlink path component not allowed: {seg:?}"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Secret Redaction
// ---------------------------------------------------------------------------

fn sensitive_key_exact(norm: &str) -> bool {
    matches!(
        norm,
        "token"
            | "authorization"
            | "proxy_authorization"
            | "api_key"
            | "apikey"
            | "proxy_token"
            | "proxytoken"
            | "secret"
            | "jwt"
            | "password"
            | "passwd"
            | "access_token"
            | "refresh_token"
            | "id_token"
            | "auth_token"
            | "bearer_token"
            | "client_secret"
            | "private_key"
            | "colab_runtime_proxy_token"
            | "x_api_key"
            | "x_auth_token"
            | "x_colab_runtime_proxy_token"
    )
}

fn is_sensitive_key(key: &str) -> bool {
    let trimmed = key.trim();
    if trimmed.is_empty() {
        return false;
    }
    let mut snake = String::with_capacity(trimmed.len() + 8);
    let chars: Vec<char> = trimmed.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if i > 0
            && (chars[i - 1].is_ascii_lowercase() || chars[i - 1].is_ascii_digit())
            && ch.is_ascii_uppercase()
        {
            snake.push('_');
        }
        snake.push(ch.to_ascii_lowercase());
    }
    let mut norm = String::with_capacity(snake.len());
    let mut prev_underscore = true;
    for ch in snake.chars() {
        if ch.is_ascii_alphanumeric() {
            norm.push(ch);
            prev_underscore = false;
        } else if !prev_underscore {
            norm.push('_');
            prev_underscore = true;
        }
    }
    let norm = norm.trim_matches('_');
    if norm.is_empty() {
        return false;
    }
    if sensitive_key_exact(norm) {
        return true;
    }
    const SUFFIXES: &[&str] = &[
        "_token",
        "_secret",
        "_password",
        "_passwd",
        "_api_key",
        "_apikey",
        "_jwt",
        "_authorization",
        "_private_key",
    ];
    if SUFFIXES.iter().any(|s| norm.ends_with(s)) {
        return true;
    }
    const PREFIXES: &[&str] = &["secret_", "api_key_", "proxy_token_", "auth_token_"];
    PREFIXES.iter().any(|p| norm.starts_with(p))
}

struct SecretRegexes {
    colab_proxy: Regex,
    bearer_basic: Regex,
    quoted_kv: Regex,
    header_kv: Regex,
    assign_kv: Regex,
    raw_jwt: Regex,
}

fn secret_regexes() -> &'static SecretRegexes {
    static REGEXES: OnceLock<SecretRegexes> = OnceLock::new();
    REGEXES.get_or_init(|| SecretRegexes {
        colab_proxy: Regex::new(
            r#"(?i)(colab-runtime-proxy-token=)(\[REDACTED\]|[^\s&"'\}\]\\]+)"#,
        )
        .unwrap(),
        bearer_basic: Regex::new(
            r#"(?i)((?:Bearer|Basic)\s+)(\[REDACTED\]|[^\s"'\}\]\\,;]+)"#,
        )
        .unwrap(),
        quoted_kv: Regex::new(
            r#"(?i)(["'](?:access[_-]?token|refresh[_-]?token|id[_-]?token|auth[_-]?token|bearer[_-]?token|proxy[_-]?token|colab[-_]runtime[-_]proxy[-_]token|api[_-]?key|x[-_]api[-_]key|x[-_]auth[-_]token|authorization|proxy[-_]authorization|client[_-]?secret|private[_-]?key|secret|jwt|password|passwd|token)["']\s*:\s*["'])(\[REDACTED\]|[^"']+)(["'])"#,
        )
        .unwrap(),
        header_kv: Regex::new(
            r#"(?i)(^|[^A-Za-z0-9_-])((?:authorization|proxy[-_]authorization|x[-_]api[-_]key|x[-_]auth[-_]token|x[-_]proxy[-_]token|proxy[-_]token|x[-_]colab[-_]runtime[-_]proxy[-_]token|colab[-_]runtime[-_]proxy[-_]token)\s*:\s*["']?)(\[REDACTED\]|[^\s,;'"\}\\]+)(["']?)"#,
        )
        .unwrap(),
        assign_kv: Regex::new(
            r#"(?i)(^|[^A-Za-z0-9_-])((?:access[_-]?token|refresh[_-]?token|id[_-]?token|auth[_-]?token|bearer[_-]?token|proxy[_-]?token|colab[-_]runtime[-_]proxy[-_]token|api[_-]?key|x[-_]api[-_]key|client[_-]?secret|private[_-]?key|secret|jwt|password|passwd|token)\s*=\s*["']?)(\[REDACTED\]|[^&\s"'\}\]\\,;]+)(["']?)"#,
        )
        .unwrap(),
        raw_jwt: Regex::new(r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\b")
            .unwrap(),
    })
}

/// Strip proxy/auth/OAuth/JWT/API tokens from CLI/error/traceback text before logs, events, or status.
pub fn redact_secrets(text: &str) -> String {
    let re = secret_regexes();

    let s = re
        .colab_proxy
        .replace_all(text, |caps: &regex::Captures| {
            let val = &caps[2];
            if val == "[REDACTED]" {
                caps[0].to_string()
            } else {
                format!("{}[REDACTED]", &caps[1])
            }
        })
        .into_owned();

    let s = re
        .bearer_basic
        .replace_all(&s, |caps: &regex::Captures| {
            let val = &caps[2];
            if val == "[REDACTED]" {
                caps[0].to_string()
            } else {
                format!("{}[REDACTED]", &caps[1])
            }
        })
        .into_owned();

    let s = re
        .quoted_kv
        .replace_all(&s, |caps: &regex::Captures| {
            let val = &caps[2];
            if val == "[REDACTED]" {
                caps[0].to_string()
            } else {
                format!("{}[REDACTED]{}", &caps[1], &caps[3])
            }
        })
        .into_owned();

    let s = re
        .header_kv
        .replace_all(&s, |caps: &regex::Captures| {
            let val = &caps[3];
            let lower = val.to_ascii_lowercase();
            if val == "[REDACTED]" || lower == "bearer" || lower == "basic" {
                caps[0].to_string()
            } else {
                format!("{}{}[REDACTED]{}", &caps[1], &caps[2], &caps[4])
            }
        })
        .into_owned();

    let s = re
        .assign_kv
        .replace_all(&s, |caps: &regex::Captures| {
            let val = &caps[3];
            if val == "[REDACTED]" {
                caps[0].to_string()
            } else {
                format!("{}{}[REDACTED]{}", &caps[1], &caps[2], &caps[4])
            }
        })
        .into_owned();

    re.raw_jwt.replace_all(&s, "[REDACTED]").into_owned()
}

fn redact_sensitive_json_value(value: &Value) -> Value {
    match value {
        Value::Null => Value::Null,
        Value::String(s) => {
            if s.is_empty() {
                Value::String(String::new())
            } else {
                Value::String("[REDACTED]".to_string())
            }
        }
        Value::Number(_) | Value::Bool(_) => Value::String("[REDACTED]".to_string()),
        Value::Array(arr) => Value::Array(arr.iter().map(redact_sensitive_json_value).collect()),
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), redact_sensitive_json_value(v));
            }
            Value::Object(out)
        }
    }
}

/// Recursively redact secrets in structured JSON object keys and nested strings.
pub fn redact_secrets_in_json(value: &Value) -> Value {
    match value {
        Value::String(s) => Value::String(redact_secrets(s)),
        Value::Array(arr) => Value::Array(arr.iter().map(redact_secrets_in_json).collect()),
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                let safe_k = redact_secrets(k);
                let safe_v = if is_sensitive_key(k) {
                    redact_sensitive_json_value(v)
                } else {
                    redact_secrets_in_json(v)
                };
                out.insert(safe_k, safe_v);
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

// ---------------------------------------------------------------------------
// Strict Field & Submission Validators
// ---------------------------------------------------------------------------

fn camera_model_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Z][A-Z0-9_]*$").unwrap())
}

fn camera_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$").unwrap())
}

fn job_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$").unwrap())
}

/// Normalize a COLMAP camera model name (e.g. `"simple-radial"` -> `"SIMPLE_RADIAL"`).
pub fn normalize_camera_model_name(raw: &str, field_name: &str) -> Result<String, ProtocolError> {
    let normalized = raw.trim().to_ascii_uppercase().replace('-', "_");
    if normalized.is_empty() || !camera_model_re().is_match(&normalized) {
        return Err(ProtocolError::validation(format!(
            "Invalid camera model name for {field_name}: {raw:?}"
        )));
    }
    Ok(normalized)
}

/// Validate a single top-level folder camera group name (no separators or traversal).
pub fn validate_camera_group_name(raw: &str) -> Result<String, ProtocolError> {
    if raw != raw.trim() {
        return Err(ProtocolError::validation(format!(
            "Camera group name {raw:?} must not have leading/trailing whitespace"
        )));
    }
    if raw.is_empty()
        || raw == "."
        || raw == ".."
        || raw.contains("..")
        || raw.contains('/')
        || raw.contains('\\')
        || raw.contains('\0')
    {
        return Err(ProtocolError::validation(format!(
            "Invalid camera group name: {raw:?}"
        )));
    }
    Ok(raw.to_string())
}

pub fn validate_job_id(raw: Option<&str>) -> Result<Option<String>, ProtocolError> {
    let Some(r) = raw else {
        return Ok(None);
    };
    let cleaned = r.trim();
    if cleaned.is_empty() {
        return Ok(None);
    }
    if cleaned == "."
        || cleaned == ".."
        || cleaned.contains("..")
        || !job_id_re().is_match(cleaned)
    {
        return Err(ProtocolError::validation(format!(
            "Invalid jobId {r:?}: must be a single canonical identifier"
        )));
    }
    Ok(Some(cleaned.to_string()))
}

fn require_finite_float(raw: Option<&Value>, field_name: &str) -> Result<f64, ProtocolError> {
    let val = raw.ok_or_else(|| {
        ProtocolError::validation(format!("{field_name} must be a finite number"))
    })?;
    if val.is_boolean() {
        return Err(ProtocolError::validation(format!(
            "{field_name} must be a finite number"
        )));
    }
    let f = val.as_f64().ok_or_else(|| {
        ProtocolError::validation(format!("{field_name} must be a finite number"))
    })?;
    if !f.is_finite() {
        return Err(ProtocolError::validation(format!(
            "{field_name} must be a finite number"
        )));
    }
    Ok(f)
}

fn require_strict_int(raw: Option<&Value>, field_name: &str) -> Result<i64, ProtocolError> {
    let val =
        raw.ok_or_else(|| ProtocolError::validation(format!("{field_name} must be an integer")))?;
    if val.is_boolean() || val.is_string() {
        return Err(ProtocolError::validation(format!(
            "{field_name} must be an integer"
        )));
    }
    if let Some(i) = val.as_i64() {
        return Ok(i);
    }
    if let Some(u) = val.as_u64() {
        return i64::try_from(u).map_err(|_| {
            ProtocolError::validation(format!("{field_name} integer out of range"))
        });
    }
    Err(ProtocolError::validation(format!(
        "{field_name} must be an integer"
    )))
}

fn require_bounded_u32(
    raw: Option<&Value>,
    field_name: &str,
    min_value: u32,
    max_value: u32,
) -> Result<u32, ProtocolError> {
    let i = require_strict_int(raw, field_name)?;
    if i < i64::from(min_value) || i > i64::from(max_value) {
        return Err(ProtocolError::validation(format!(
            "{field_name} must be in [{min_value}, {max_value}], got {i}"
        )));
    }
    Ok(i as u32)
}

fn parse_legacy_i64(raw: Option<&Value>, default: i64, field_name: &str) -> Result<i64, ProtocolError> {
    let Some(val) = raw else {
        return Ok(default);
    };
    if val.is_null() {
        return Ok(default);
    }
    if let Some(i) = val.as_i64() {
        return Ok(i);
    }
    if let Some(u) = val.as_u64() {
        return i64::try_from(u).map_err(|_| ProtocolError::validation(format!("{field_name} out of range")));
    }
    if let Some(s) = val.as_str() {
        return s
            .trim()
            .parse::<i64>()
            .map_err(|_| ProtocolError::validation(format!("{field_name} must be an integer")));
    }
    Err(ProtocolError::validation(format!(
        "{field_name} must be an integer"
    )))
}

/// Validate a row-major 4x4 rigid OpenCV `worldToCamera` matrix (nested 4x4 or flat 16 floats).
pub fn validate_rigid_w2c_matrix(raw: &Value) -> Result<[[f64; 4]; 4], ProtocolError> {
    const ORTHO_TOL: f64 = 1e-3;
    const BOTTOM_TOL: f64 = 1e-5;

    let arr = raw.as_array().ok_or_else(|| {
        ProtocolError::validation(
            "worldToCamera must be a 4x4 list or 16-element flat list",
        )
    })?;

    let mut mat = [[0.0f64; 4]; 4];
    if arr.len() == 16 && !arr[0].is_array() {
        for (idx, v) in arr.iter().enumerate() {
            let f = require_finite_float(Some(v), "worldToCamera elements")?;
            mat[idx / 4][idx % 4] = f;
        }
    } else if arr.len() == 4
        && arr
            .iter()
            .all(|r| r.as_array().map(|a| a.len() == 4).unwrap_or(false))
    {
        for (i, row_val) in arr.iter().enumerate() {
            let row = row_val.as_array().unwrap();
            for (j, v) in row.iter().enumerate() {
                mat[i][j] = require_finite_float(Some(v), "worldToCamera elements")?;
            }
        }
    } else {
        return Err(ProtocolError::validation(
            "worldToCamera must have shape 4x4 (or 16 flat floats)",
        ));
    }

    let expected_bottom = [0.0, 0.0, 0.0, 1.0];
    for j in 0..4 {
        if (mat[3][j] - expected_bottom[j]).abs() > BOTTOM_TOL {
            return Err(ProtocolError::validation(format!(
                "worldToCamera bottom row must be [0, 0, 0, 1], got {:?}",
                mat[3]
            )));
        }
    }

    // Check R^T * R == I
    for i in 0..3 {
        for j in 0..3 {
            let mut dot = 0.0;
            for row in mat.iter().take(3) {
                dot += row[i] * row[j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            if (dot - target).abs() > ORTHO_TOL {
                return Err(ProtocolError::validation(
                    "worldToCamera upper-left 3x3 rotation is not orthonormal",
                ));
            }
        }
    }

    // Check det(R) == +1
    let det = mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
        - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0])
        + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0]);
    if (det - 1.0).abs() > ORTHO_TOL {
        return Err(ProtocolError::validation(format!(
            "worldToCamera upper-left 3x3 must be a proper rotation (det=+1), got det={det:.6}"
        )));
    }

    Ok(mat)
}

fn validate_surface_constraint(raw: &Value, idx: usize) -> Result<SurfaceConstraint, ProtocolError> {
    let obj = raw.as_object().ok_or_else(|| {
        ProtocolError::validation(format!("surfaceConstraints[{idx}] must be an object"))
    })?;
    let kind = obj
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if !VALID_SURFACE_KINDS.contains(&kind.as_str()) {
        return Err(ProtocolError::validation(format!(
            "surfaceConstraints[{idx}].kind must be one of {VALID_SURFACE_KINDS:?}, got {kind:?}"
        )));
    }

    let raw_center = obj
        .get("center")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 3)
        .ok_or_else(|| {
            ProtocolError::validation(format!(
                "surfaceConstraints[{idx}].center must be a list of 3 finite floats"
            ))
        })?;
    let center = [
        require_finite_float(Some(&raw_center[0]), &format!("surfaceConstraints[{idx}].center[0]"))?,
        require_finite_float(Some(&raw_center[1]), &format!("surfaceConstraints[{idx}].center[1]"))?,
        require_finite_float(Some(&raw_center[2]), &format!("surfaceConstraints[{idx}].center[2]"))?,
    ];

    let raw_quat = obj
        .get("rotationXYZW")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 4)
        .ok_or_else(|| {
            ProtocolError::validation(format!(
                "surfaceConstraints[{idx}].rotationXYZW must be a list of 4 finite floats"
            ))
        })?;
    let quat = [
        require_finite_float(
            Some(&raw_quat[0]),
            &format!("surfaceConstraints[{idx}].rotationXYZW[0]"),
        )?,
        require_finite_float(
            Some(&raw_quat[1]),
            &format!("surfaceConstraints[{idx}].rotationXYZW[1]"),
        )?,
        require_finite_float(
            Some(&raw_quat[2]),
            &format!("surfaceConstraints[{idx}].rotationXYZW[2]"),
        )?,
        require_finite_float(
            Some(&raw_quat[3]),
            &format!("surfaceConstraints[{idx}].rotationXYZW[3]"),
        )?,
    ];
    let q_norm = (quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3]).sqrt();
    if !q_norm.is_finite() || (q_norm - 1.0).abs() > 1e-3 {
        return Err(ProtocolError::validation(format!(
            "surfaceConstraints[{idx}].rotationXYZW must be a normalized unit quaternion (norm={q_norm:.6})"
        )));
    }

    let raw_extents = obj
        .get("halfExtentsXZ")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .ok_or_else(|| {
            ProtocolError::validation(format!(
                "surfaceConstraints[{idx}].halfExtentsXZ must be a list of 2 positive floats"
            ))
        })?;
    let extents = [
        require_finite_float(
            Some(&raw_extents[0]),
            &format!("surfaceConstraints[{idx}].halfExtentsXZ[0]"),
        )?,
        require_finite_float(
            Some(&raw_extents[1]),
            &format!("surfaceConstraints[{idx}].halfExtentsXZ[1]"),
        )?,
    ];
    if extents[0] <= 0.0 || extents[1] <= 0.0 {
        return Err(ProtocolError::validation(format!(
            "surfaceConstraints[{idx}].halfExtentsXZ values must be > 0"
        )));
    }

    let thickness = require_finite_float(
        obj.get("thicknessMeters"),
        &format!("surfaceConstraints[{idx}].thicknessMeters"),
    )?;
    if thickness <= 0.0 || thickness > 100.0 {
        return Err(ProtocolError::validation(format!(
            "surfaceConstraints[{idx}].thicknessMeters must be in (0, 100], got {thickness}"
        )));
    }

    Ok(SurfaceConstraint {
        kind,
        center,
        rotation_xyzw: quat,
        half_extents_xz: extents,
        thickness_meters: thickness,
    })
}

fn validate_target_camera(raw: &Value, idx: usize) -> Result<TargetCamera, ProtocolError> {
    let obj = raw.as_object().ok_or_else(|| {
        ProtocolError::validation(format!("targetCameras[{idx}] must be an object"))
    })?;
    let raw_id = obj.get("id").and_then(Value::as_str).ok_or_else(|| {
        ProtocolError::validation(format!(
            "targetCameras[{idx}].id must be a non-empty string"
        ))
    })?;
    if raw_id != raw_id.trim() {
        return Err(ProtocolError::validation(format!(
            "targetCameras[{idx}].id {raw_id:?} must not contain leading or trailing whitespace"
        )));
    }
    if raw_id.is_empty()
        || raw_id.len() > 64
        || raw_id.contains("..")
        || raw_id.contains('/')
        || raw_id.contains('\\')
        || raw_id.contains('\0')
        || !camera_id_re().is_match(raw_id)
    {
        return Err(ProtocolError::validation(format!(
            "targetCameras[{idx}].id {raw_id:?} must be a 1-64 char canonical identifier ([A-Za-z0-9][A-Za-z0-9._-]*)"
        )));
    }

    let w2c_val = obj.get("worldToCamera").ok_or_else(|| {
        ProtocolError::validation("worldToCamera must be a 4x4 list or 16-element flat list")
    })?;
    let world_to_camera = validate_rigid_w2c_matrix(w2c_val)?;
    let width = require_bounded_u32(
        obj.get("width"),
        &format!("targetCameras[{idx}].width"),
        1,
        16_384,
    )?;
    let height = require_bounded_u32(
        obj.get("height"),
        &format!("targetCameras[{idx}].height"),
        1,
        16_384,
    )?;
    let fx = require_finite_float(obj.get("fx"), &format!("targetCameras[{idx}].fx"))?;
    let fy = require_finite_float(obj.get("fy"), &format!("targetCameras[{idx}].fy"))?;
    if fx <= 0.0 || fy <= 0.0 {
        return Err(ProtocolError::validation(format!(
            "targetCameras[{idx}] fx and fy must be > 0"
        )));
    }
    let cx = require_finite_float(obj.get("cx"), &format!("targetCameras[{idx}].cx"))?;
    let cy = require_finite_float(obj.get("cy"), &format!("targetCameras[{idx}].cy"))?;

    Ok(TargetCamera {
        id: raw_id.to_string(),
        world_to_camera,
        width,
        height,
        fx,
        fy,
        cx,
        cy,
    })
}

pub fn validate_refine_config(
    raw: Option<&Value>,
    files: &[FileManifest],
    allowed_refine_models: Option<&[String]>,
) -> Result<RefineConfig, ProtocolError> {
    let obj = raw.and_then(Value::as_object).ok_or_else(|| {
        ProtocolError::validation("refineConfig must be an object for stage='refine'")
    })?;

    let mode = obj
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if !VALID_REFINE_MODES.contains(&mode.as_str()) {
        return Err(ProtocolError::validation(format!(
            "refineConfig.mode must be one of {VALID_REFINE_MODES:?}, got {mode:?}"
        )));
    }

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let descriptor = get_refine_model_descriptor(&model).ok_or_else(|| {
        ProtocolError::validation(format!(
            "refineConfig.model must be a supported model ID ({:?}), got {model:?}",
            registered_refine_model_ids()
        ))
    })?;
    if let Some(allowed) = allowed_refine_models {
        if !allowed.iter().any(|m| m == &model) {
            return Err(ProtocolError::validation(format!(
                "Refine model {model:?} is not enabled on this worker (advertised: {allowed:?})"
            )));
        }
    }
    if !descriptor.modes.iter().any(|m| m == &mode) {
        return Err(ProtocolError::validation(format!(
            "Refine model {model:?} does not support mode {mode:?} (supported: {:?})",
            descriptor.modes
        )));
    }

    let strength = match obj.get("strength") {
        None | Some(Value::Null) => "balanced".to_string(),
        Some(v) => v.as_str().unwrap_or("").trim().to_string(),
    };
    if !VALID_REFINE_STRENGTHS.contains(&strength.as_str()) {
        return Err(ProtocolError::validation(format!(
            "refineConfig.strength must be one of {VALID_REFINE_STRENGTHS:?}, got {strength:?}"
        )));
    }

    let distill_steps = match obj.get("distillSteps") {
        None => 1500,
        Some(v) => require_bounded_u32(Some(v), "refineConfig.distillSteps", 1, 20_000)?,
    };

    let anchor_real_view_weight = match obj.get("anchorRealViewWeight") {
        None => 0.7,
        Some(v) => require_finite_float(Some(v), "refineConfig.anchorRealViewWeight")?,
    };
    if !(0.0..=1.0).contains(&anchor_real_view_weight) {
        return Err(ProtocolError::validation(format!(
            "refineConfig.anchorRealViewWeight must be in [0.0, 1.0], got {anchor_real_view_weight}"
        )));
    }

    let preview_interval_steps = match obj.get("previewIntervalSteps") {
        None => 250,
        Some(v) => require_bounded_u32(Some(v), "refineConfig.previewIntervalSteps", 1, 20_000)?,
    };

    let coordinate_space = match obj.get("coordinateSpace") {
        None => "parent-ply-v1".to_string(),
        Some(v) => v.as_str().unwrap_or("").trim().to_string(),
    };
    if !VALID_COORDINATE_SPACES.contains(&coordinate_space.as_str()) {
        return Err(ProtocolError::validation(format!(
            "refineConfig.coordinateSpace must be one of {VALID_COORDINATE_SPACES:?}, got {coordinate_space:?}"
        )));
    }

    let meters_per_source_unit = match obj.get("metersPerSourceUnit") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let scale = require_finite_float(Some(v), "refineConfig.metersPerSourceUnit")?;
            if scale <= 0.0 {
                return Err(ProtocolError::validation(
                    "refineConfig.metersPerSourceUnit must be > 0",
                ));
            }
            Some(scale)
        }
    };

    let raw_constraints = match obj.get("surfaceConstraints") {
        None | Some(Value::Null) => &[] as &[Value],
        Some(Value::Array(arr)) => arr.as_slice(),
        Some(_) => {
            return Err(ProtocolError::validation(
                "refineConfig.surfaceConstraints must be a list",
            ));
        }
    };
    if raw_constraints.len() > 64 {
        return Err(ProtocolError::validation(
            "refineConfig.surfaceConstraints cannot exceed 64 entries",
        ));
    }
    let mut surface_constraints = Vec::with_capacity(raw_constraints.len());
    for (idx, item) in raw_constraints.iter().enumerate() {
        surface_constraints.push(validate_surface_constraint(item, idx)?);
    }
    if !surface_constraints.is_empty() && meters_per_source_unit.is_none() {
        return Err(ProtocolError::validation(
            "refineConfig.metersPerSourceUnit is required whenever surfaceConstraints are supplied",
        ));
    }

    let raw_targets = match obj.get("targetCameras") {
        None | Some(Value::Null) => &[] as &[Value],
        Some(Value::Array(arr)) => arr.as_slice(),
        Some(_) => {
            return Err(ProtocolError::validation(
                "refineConfig.targetCameras must be a list",
            ));
        }
    };
    if mode == "fill_angles" {
        if !(3..=12).contains(&raw_targets.len()) {
            return Err(ProtocolError::validation(format!(
                "refineConfig.targetCameras must contain 3..12 pins for mode='fill_angles', got {}",
                raw_targets.len()
            )));
        }
    } else if raw_targets.len() > 12 {
        return Err(ProtocolError::validation(format!(
            "refineConfig.targetCameras cannot exceed 12 entries, got {}",
            raw_targets.len()
        )));
    }
    let mut target_cameras = Vec::with_capacity(raw_targets.len());
    let mut seen_cam_ids = HashSet::new();
    for (idx, item) in raw_targets.iter().enumerate() {
        let cam = validate_target_camera(item, idx)?;
        if !seen_cam_ids.insert(cam.id.clone()) {
            return Err(ProtocolError::validation(format!(
                "Duplicate targetCameras id: {:?}",
                cam.id
            )));
        }
        target_cameras.push(cam);
    }

    let raw_region = match obj.get("repairRegion") {
        None | Some(Value::Null) => &[] as &[Value],
        Some(Value::Array(arr)) if (1..=2000).contains(&arr.len()) => arr.as_slice(),
        Some(_) => {
            return Err(ProtocolError::validation(
                "refineConfig.repairRegion must be a list of 1..2000 balls",
            ));
        }
    };
    if !raw_region.is_empty() && (mode != "repair_artifacts" || target_cameras.is_empty()) {
        return Err(ProtocolError::validation(
            "refineConfig.repairRegion needs mode='repair_artifacts' and the targetCameras it was brushed from",
        ));
    }
    let mut repair_region = Vec::with_capacity(raw_region.len());
    for (idx, item) in raw_region.iter().enumerate() {
        let name = format!("repairRegion[{idx}]");
        let center = match item.get("center") {
            Some(Value::Array(c)) if c.len() == 3 => c,
            _ => {
                return Err(ProtocolError::validation(format!(
                    "{name}.center must be 3 numbers"
                )));
            }
        };
        let mut ball = RepairBall {
            center: [0.0; 3],
            radius: require_finite_float(item.get("radius"), &format!("{name}.radius"))?,
        };
        for (axis, value) in center.iter().enumerate() {
            ball.center[axis] = require_finite_float(Some(value), &format!("{name}.center"))?;
        }
        if ball.radius <= 0.0 {
            return Err(ProtocolError::validation(format!(
                "{name}.radius must be > 0"
            )));
        }
        repair_region.push(ball);
    }

    let has_capture = files.iter().any(|f| f.role == FileRole::Capture);
    let has_recon = files.iter().any(|f| f.role == FileRole::Reconstruction);
    if descriptor.requires_reference_frames && !has_capture {
        return Err(ProtocolError::validation(format!(
            "Refine model {model:?} requires at least one reference frame (role='capture')"
        )));
    }
    if descriptor.requires_reconstruction && !has_recon {
        return Err(ProtocolError::validation(format!(
            "Refine model {model:?} requires a solved reconstruction (role='reconstruction')"
        )));
    }

    Ok(RefineConfig {
        mode,
        model,
        strength,
        distill_steps,
        anchor_real_view_weight,
        preview_interval_steps,
        coordinate_space,
        meters_per_source_unit,
        surface_constraints,
        target_cameras,
        repair_region,
    })
}

pub fn validate_file_manifest(
    entry: &Value,
    strict_byte_count: bool,
) -> Result<FileManifest, ProtocolError> {
    let obj = entry
        .as_object()
        .ok_or_else(|| ProtocolError::validation("Each file manifest entry must be an object"))?;
    let role_str = obj
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or("");
    let role = FileRole::parse(role_str)?;
    let raw_rel = obj
        .get("relativePath")
        .and_then(Value::as_str)
        .unwrap_or("");
    let relative_path = validate_relative_path(raw_rel)?;

    let raw_bytes = obj.get("byteCount");
    let byte_count: u64 = if strict_byte_count {
        match raw_bytes {
            Some(v) if !v.is_boolean() && !v.is_string() => {
                if let Some(u) = v.as_u64() {
                    u
                } else if let Some(i) = v.as_i64() {
                    if i < 0 {
                        return Err(ProtocolError::validation(format!(
                            "byteCount must be >= 0 for {relative_path:?}"
                        )));
                    }
                    i as u64
                } else {
                    return Err(ProtocolError::validation(format!(
                        "byteCount must be an integer for {relative_path:?}"
                    )));
                }
            }
            _ => {
                return Err(ProtocolError::validation(format!(
                    "byteCount must be an integer for {relative_path:?}"
                )));
            }
        }
    } else {
        match raw_bytes {
            Some(v) if v.is_u64() => v.as_u64().unwrap(),
            Some(v) if v.is_i64() => {
                let i = v.as_i64().unwrap();
                if i < 0 {
                    return Err(ProtocolError::validation(format!(
                        "byteCount must be >= 0 for {relative_path:?}"
                    )));
                }
                i as u64
            }
            Some(Value::String(s)) => {
                let trimmed = s.trim();
                let parsed: i64 = trimmed.parse().map_err(|_| {
                    ProtocolError::validation(format!(
                        "byteCount must be an integer for {relative_path:?}"
                    ))
                })?;
                if parsed < 0 {
                    return Err(ProtocolError::validation(format!(
                        "byteCount must be >= 0 for {relative_path:?}"
                    )));
                }
                parsed as u64
            }
            _ => {
                return Err(ProtocolError::validation(format!(
                    "byteCount must be an integer for {relative_path:?}"
                )));
            }
        }
    };

    let raw_sha = obj.get("sha256").and_then(Value::as_str).unwrap_or("");
    let sha256 = validate_sha256_hex(raw_sha)?;

    Ok(FileManifest {
        role,
        relative_path,
        byte_count,
        sha256,
    })
}

pub fn validate_job_submission(
    payload: &Value,
    allowed_refine_models: Option<&[String]>,
    max_splat_file_bytes: u64,
    allow_duplicate_manifests: bool,
) -> Result<NormalizedJobSubmission, ProtocolError> {
    let obj = payload
        .as_object()
        .ok_or_else(|| ProtocolError::validation("JSON body must be an object"))?;

    let stage_str = obj.get("stage").and_then(Value::as_str).unwrap_or("");
    let stage = JobStage::parse(stage_str)?;

    // A drop-box names an absolute path to write on this machine and can shut the VM down, so it
    // is only for the Colab payload, which reads its own submission.json. Never take it over HTTP.
    if obj.get("driveDropbox").is_some_and(|v| !v.is_null()) {
        return Err(ProtocolError::validation(
            "driveDropbox is only supported by the Colab payload, not by splat-worker",
        ));
    }

    let attempt_id = obj
        .get("attemptId")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if attempt_id.is_empty() {
        return Err(ProtocolError::validation("attemptId is required"));
    }

    let source_capture_id = obj
        .get("sourceCaptureId")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if source_capture_id.is_empty() {
        return Err(ProtocolError::validation("sourceCaptureId is required"));
    }

    let raw_files = obj
        .get("files")
        .and_then(Value::as_array)
        .ok_or_else(|| ProtocolError::validation("files must be a list of file manifests"))?;

    let mut files = Vec::with_capacity(raw_files.len());
    for item in raw_files {
        files.push(validate_file_manifest(item, stage == JobStage::Refine)?);
    }

    if stage == JobStage::Refine || !allow_duplicate_manifests {
        let mut seen = HashSet::new();
        for item in &files {
            let key = (item.role, item.relative_path.clone());
            if !seen.insert(key) {
                return Err(ProtocolError::validation(format!(
                    "Duplicate file manifest entry: {}:{:?}",
                    item.role.as_str(),
                    item.relative_path
                )));
            }
        }
    }

    let splat_files: Vec<&FileManifest> = files
        .iter()
        .filter(|f| f.role == FileRole::Splat)
        .collect();
    if stage == JobStage::Refine {
        if splat_files.len() != 1 {
            return Err(ProtocolError::validation(format!(
                "stage='refine' requires exactly 1 declared splat .ply file (role='splat'), got {}",
                splat_files.len()
            )));
        }
        let splat = splat_files[0];
        if !splat.relative_path.to_ascii_lowercase().ends_with(".ply") {
            return Err(ProtocolError::validation(format!(
                "Splat input file must have .ply extension, got {:?}",
                splat.relative_path
            )));
        }
        if splat.byte_count == 0 {
            return Err(ProtocolError::validation(
                "Splat input .ply byteCount must be > 0",
            ));
        }
        if splat.byte_count > max_splat_file_bytes {
            return Err(ProtocolError::validation(format!(
                "Splat input {:?} ({} bytes) exceeds maximum allowed size of {} bytes",
                splat.relative_path, splat.byte_count, max_splat_file_bytes
            )));
        }
    } else if !splat_files.is_empty() {
        return Err(ProtocolError::validation(format!(
            "role='splat' is only supported for stage='refine', not stage={:?}",
            stage.as_str()
        )));
    }

    let empty_map = serde_json::Map::new();
    let recon_raw = match obj.get("reconstructionConfig") {
        None | Some(Value::Null) => &empty_map,
        Some(Value::Object(m)) => m,
        Some(_) => {
            return Err(ProtocolError::validation(
                "reconstructionConfig must be an object",
            ));
        }
    };

    let match_pairs_path = match recon_raw.get("matchPairsPath") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(validate_relative_path(s)?),
        Some(_) => {
            return Err(ProtocolError::validation(
                "reconstructionConfig.matchPairsPath must be a string",
            ));
        }
    };

    let matcher = match recon_raw.get("matcher") {
        None | Some(Value::Null) => {
            if match_pairs_path.is_some() {
                "pairs".to_string()
            } else {
                "exhaustive".to_string()
            }
        }
        Some(v) => {
            let m = v.as_str().unwrap_or("").trim().to_ascii_lowercase();
            if !VALID_MATCHERS.contains(&m.as_str()) {
                return Err(ProtocolError::validation(format!(
                    "reconstructionConfig.matcher must be one of {VALID_MATCHERS:?}, got {v}"
                )));
            }
            m
        }
    };

    if matcher == "pairs" && match_pairs_path.is_none() {
        return Err(ProtocolError::validation(
            "reconstructionConfig.matchPairsPath is required when matcher='pairs'",
        ));
    }
    if match_pairs_path.is_some() && matcher != "pairs" {
        return Err(ProtocolError::validation(format!(
            "reconstructionConfig.matchPairsPath requires matcher='pairs', got matcher={matcher:?}"
        )));
    }
    if stage == JobStage::Reconstruct {
        if let Some(ref mp) = match_pairs_path {
            let declared = files.iter().any(|f| {
                matches!(f.role, FileRole::Reconstruction | FileRole::Capture)
                    && f.relative_path == *mp
            });
            if !declared {
                return Err(ProtocolError::validation(format!(
                    "reconstructionConfig.matchPairsPath {mp:?} must match a declared file with role 'reconstruction' or 'capture'"
                )));
            }
        }
    }

    let solver = recon_raw
        .get("solver")
        .and_then(Value::as_str)
        .unwrap_or("glomap")
        .to_string();
    let camera_model = match recon_raw.get("cameraModel") {
        None | Some(Value::Null) => "SIMPLE_RADIAL".to_string(),
        Some(Value::String(s)) => {
            normalize_camera_model_name(s, "reconstructionConfig.cameraModel")?
        }
        Some(_) => {
            return Err(ProtocolError::validation(
                "reconstructionConfig.cameraModel must be a non-empty string",
            ));
        }
    };
    let single_camera = recon_raw
        .get("singleCamera")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let use_gpu = recon_raw
        .get("useGpu")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let camera_grouping = match recon_raw.get("cameraGrouping") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let g = v.as_str().unwrap_or("").trim().to_ascii_lowercase();
            if !VALID_CAMERA_GROUPINGS.contains(&g.as_str()) {
                return Err(ProtocolError::validation(format!(
                    "reconstructionConfig.cameraGrouping must be one of {VALID_CAMERA_GROUPINGS:?}, got {v}"
                )));
            }
            Some(g)
        }
    };

    let camera_models_by_group = match recon_raw.get("cameraModelsByGroup") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => {
            let mut sorted = BTreeMap::new();
            for (k, v) in map {
                let gk = validate_camera_group_name(k)?;
                let v_str = v.as_str().ok_or_else(|| {
                    ProtocolError::validation(format!(
                        "reconstructionConfig.cameraModelsByGroup[{k:?}] must be a non-empty string"
                    ))
                })?;
                let norm_model = normalize_camera_model_name(
                    v_str,
                    &format!("reconstructionConfig.cameraModelsByGroup[{k:?}]"),
                )?;
                sorted.insert(gk, norm_model);
            }
            Some(sorted)
        }
        Some(_) => {
            return Err(ProtocolError::validation(
                "reconstructionConfig.cameraModelsByGroup must be an object mapping group -> cameraModel",
            ));
        }
    };

    let reconstruction_config = ReconstructionConfig {
        solver,
        matcher,
        camera_model,
        single_camera,
        use_gpu,
        camera_grouping,
        camera_models_by_group,
        match_pairs_path,
    };

    let train_raw = match obj.get("trainingConfig") {
        None | Some(Value::Null) => &empty_map,
        Some(Value::Object(m)) => m,
        Some(_) => {
            return Err(ProtocolError::validation(
                "trainingConfig must be an object",
            ));
        }
    };

    let eval_split_every = match train_raw.get("evalSplitEvery") {
        None | Some(Value::Null) => None,
        raw => {
            let every = parse_legacy_i64(raw, 0, "trainingConfig.evalSplitEvery")?;
            Some(u32::try_from(every).map_err(|_| {
                ProtocolError::validation("trainingConfig.evalSplitEvery must be an integer >= 0")
            })?)
        }
    };

    let training_config = TrainingConfig {
        trainer: train_raw
            .get("trainer")
            .and_then(Value::as_str)
            .unwrap_or("gsplat")
            .to_string(),
        iterations: parse_legacy_i64(
            train_raw.get("iterations"),
            10_000,
            "trainingConfig.iterations",
        )?,
        max_splats: parse_legacy_i64(
            train_raw.get("maxSplats"),
            3_000_000,
            "trainingConfig.maxSplats",
        )?,
        max_resolution: parse_legacy_i64(
            train_raw.get("maxResolution"),
            2160,
            "trainingConfig.maxResolution",
        )?,
        preview_interval_steps: parse_legacy_i64(
            train_raw.get("previewIntervalSteps"),
            1000,
            "trainingConfig.previewIntervalSteps",
        )?,
        preview_max_splats: parse_legacy_i64(
            train_raw.get("previewMaxSplats"),
            100_000,
            "trainingConfig.previewMaxSplats",
        )?,
        preview_render_interval_steps: parse_legacy_i64(
            train_raw.get("previewRenderIntervalSteps"),
            500,
            "trainingConfig.previewRenderIntervalSteps",
        )?,
        eval_split_every,
        scene_prep: train_raw
            .get("scenePrep")
            .and_then(|v| if v.is_null() { None } else { Some(v.clone()) }),
    };

    let raw_job_id = match obj.get("jobId") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(other) => {
            return Err(ProtocolError::validation(format!(
                "Invalid jobId {other}: must be a string"
            )));
        }
    };
    let job_id = validate_job_id(raw_job_id)?;

    let component_id = obj
        .get("componentId")
        .and_then(|v| if v.is_null() { None } else { Some(v.clone()) });
    let capture_session_id = obj
        .get("captureSessionId")
        .and_then(Value::as_str)
        .map(str::to_string);
    let runs_product_loop = obj
        .get("runsProductLoop")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let reuse_cached_capture = obj
        .get("reuseCachedCapture")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let refine_config = if stage == JobStage::Refine {
        Some(validate_refine_config(
            obj.get("refineConfig"),
            &files,
            allowed_refine_models,
        )?)
    } else {
        None
    };

    Ok(NormalizedJobSubmission {
        job_id,
        stage,
        attempt_id,
        source_capture_id,
        component_id,
        capture_session_id,
        runs_product_loop,
        reuse_cached_capture,
        reconstruction_config,
        training_config,
        files,
        refine_config,
    })
}

/// Extract top-level folder prefix for a capture image, or `"default"` if flat.
pub fn image_group_name(relative_path: &str) -> String {
    let normalized = relative_path.replace('\\', "/");
    let stripped = normalized.trim_start_matches("./");
    match stripped.split_once('/') {
        Some((prefix, _)) => prefix.to_string(),
        None => "default".to_string(),
    }
}

/// Resolve effective `cameraGrouping` (`single` | `auto` | `per_folder`) with legacy fallback.
pub fn resolve_camera_grouping(cfg: &ReconstructionConfig) -> String {
    if let Some(ref explicit) = cfg.camera_grouping {
        return explicit.trim().to_ascii_lowercase();
    }
    if cfg.single_camera {
        "single".to_string()
    } else {
        "auto".to_string()
    }
}

/// Map each image group to its normalized camera model and report whether models are heterogeneous.
pub fn resolve_camera_models_by_group(
    cfg: &ReconstructionConfig,
    image_names: &[String],
) -> (BTreeMap<String, String>, bool) {
    let default_model = cfg.camera_model.clone();
    let explicit_map = cfg.camera_models_by_group.clone().unwrap_or_default();
    let mut groups: Vec<String> = image_names.iter().map(|n| image_group_name(n)).collect();
    groups.sort();
    groups.dedup();

    let group_to_model: BTreeMap<String, String> = if groups.is_empty() {
        explicit_map.clone()
    } else {
        groups
            .into_iter()
            .map(|g| {
                let m = explicit_map
                    .get(&g)
                    .cloned()
                    .unwrap_or_else(|| default_model.clone());
                (g, m)
            })
            .collect()
    };

    let unique_models: HashSet<&String> = group_to_model.values().collect();
    let is_heterogeneous = !explicit_map.is_empty() && unique_models.len() > 1;
    (group_to_model, is_heterogeneous)
}
