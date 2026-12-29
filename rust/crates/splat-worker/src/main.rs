//! `splat-worker` CLI entry point (`serve`, `gc`, `doctor`).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use clap::{Args, Parser, Subcommand, ValueEnum};
use rand::RngCore;
use serde_json::{json, Value};

use splat_compute_core::protocol::{
    is_loopback_host, DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
};
use splat_compute_core::store::{
    available_disk_bytes, disk_usage_at, DataDirLock, JobStore, JobStoreOptions,
    DEFAULT_GC_MAX_AGE_DAYS,
};

use splat_worker::gpu::{find_binary_in_path, query_nvidia_gpu};
use splat_worker::http::{BoundServer, ServerConfig};
use splat_worker::runners::{
    JobRunner, KernelSubprocessRunner, MockRunner, NativeCliConfig, NativeCliRunner,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum RunnerKind {
    Cuda,
    Mock,
    #[value(name = "native-cli")]
    NativeCli,
}

#[derive(Debug, Parser)]
#[command(
    name = "splat-worker",
    version,
    about = "Cross-platform Rust remote GPU daemon implementing Splats Compute HTTP v1"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run the Splats Compute HTTP v1 server.
    Serve(ServeArgs),
    /// Purge old or over-budget terminal jobs and capture-cache entries.
    Gc(GcArgs),
    /// Run non-destructive host, GPU, tool, and endpoint readiness checks.
    Doctor(DoctorArgs),
}

#[derive(Debug, Args)]
struct ServeArgs {
    /// Bind host address.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Bind TCP port.
    #[arg(long, default_value_t = 8765)]
    port: u16,

    /// Persistent data directory for jobs, capture cache, logs, and lockfile.
    #[arg(long, env = "SPLAT_WORKER_DATA_DIR")]
    data_dir: Option<PathBuf>,

    /// Bearer authentication token (required on non-loopback hosts).
    #[arg(long, env = "SPLAT_WORKER_TOKEN")]
    token: Option<String>,

    /// Disable bearer auth (allowed ONLY with `--runner mock` on loopback).
    #[arg(long, default_value_t = false)]
    no_auth: bool,

    /// Execution backend (`cuda`, `mock`, or `native-cli`).
    #[arg(long, value_enum, default_value_t = RunnerKind::Cuda)]
    runner: RunnerKind,

    /// Path to PEM TLS certificate chain (enables HTTPS/HTTP2 with `--tls-key`).
    #[arg(long)]
    tls_cert: Option<PathBuf>,

    /// Path to PEM TLS private key (required when `--tls-cert` is passed).
    #[arg(long)]
    tls_key: Option<PathBuf>,

    /// Opt-in refine enhancer model ID to advertise (repeatable, e.g. `difix_ref`, `genfusion`).
    #[arg(long = "enable-refine-model")]
    enable_refine_models: Vec<String>,

    /// Kernel executable/command for `--runner cuda` (default: `splat-gpu-kernels`).
    #[arg(long, env = "SPLAT_KERNEL_CMD", default_value = "splat-gpu-kernels")]
    kernel_cmd: String,

    /// Override `colmap` binary path for `--runner native-cli`.
    #[arg(long, default_value = "colmap")]
    colmap_bin: String,

    /// Override `glomap` binary path for `--runner native-cli`.
    #[arg(long, default_value = "glomap")]
    glomap_bin: String,

    /// Override `brush` binary path for `--runner native-cli`.
    #[arg(long, default_value = "brush")]
    brush_bin: String,

    /// SSE heartbeat interval in seconds.
    #[arg(long, default_value_t = DEFAULT_HEARTBEAT_INTERVAL_SECONDS)]
    heartbeat_interval: u64,

    /// Maximum concurrent active jobs (default: 1).
    #[arg(long, default_value_t = 1)]
    max_concurrent_jobs: usize,
}

#[derive(Debug, Args)]
struct GcArgs {
    /// Persistent data directory.
    #[arg(long, env = "SPLAT_WORKER_DATA_DIR")]
    data_dir: Option<PathBuf>,

    /// Maximum total cache + jobs budget in GiB.
    #[arg(long, default_value_t = 4.0)]
    max_gb: f64,

    /// Maximum age in days for terminal jobs and cache files.
    #[arg(long, default_value_t = DEFAULT_GC_MAX_AGE_DAYS)]
    max_age_days: f64,

    /// Show planned deletions without mutating disk.
    #[arg(long, default_value_t = false)]
    dry_run: bool,

    /// Emit machine-readable JSON output.
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(Debug, Args)]
struct DoctorArgs {
    /// Persistent data directory.
    #[arg(long, env = "SPLAT_WORKER_DATA_DIR")]
    data_dir: Option<PathBuf>,

    /// Worker host to probe for `/v1/health`.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Worker port to probe for `/v1/health`.
    #[arg(long, default_value_t = 8765)]
    port: u16,

    /// Kernel executable/command to check.
    #[arg(long, env = "SPLAT_KERNEL_CMD", default_value = "splat-gpu-kernels")]
    kernel_cmd: String,

    /// Skip live HTTP probe against `--host:--port/v1/health`.
    #[arg(long, default_value_t = false)]
    no_endpoint_check: bool,

    /// Emit machine-readable JSON output.
    #[arg(long, default_value_t = false)]
    json: bool,
}

fn default_data_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local).join("splat-compute-worker");
        }
        if let Ok(profile) = std::env::var("USERPROFILE") {
            return PathBuf::from(profile)
                .join(".cache")
                .join("splat-compute-worker");
        }
        PathBuf::from(".splat-compute-worker")
    }
    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join(".cache")
                .join("splat-compute-worker");
        }
        PathBuf::from(".splat-compute-worker")
    }
}

fn generate_ephemeral_token() -> String {
    let mut buf = [0u8; 32];
    rand::rng().fill_bytes(&mut buf);
    URL_SAFE_NO_PAD.encode(buf)
}

fn format_bytes(bytes: u64) -> String {
    let mut val = bytes as f64;
    for unit in ["B", "KiB", "MiB", "GiB"] {
        if val < 1024.0 || unit == "GiB" {
            return if unit == "B" {
                format!("{bytes} B")
            } else {
                format!("{val:.1} {unit}")
            };
        }
        val /= 1024.0;
    }
    format!("{bytes} B")
}

fn split_command_line(raw: &str) -> Vec<String> {
    raw.split_whitespace().map(str::to_string).collect()
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

async fn cmd_serve(args: ServeArgs) -> ExitCode {
    if args.no_auth && (args.runner != RunnerKind::Mock || !is_loopback_host(&args.host)) {
        eprintln!(
            "error: --no-auth is allowed ONLY with `--runner mock` on loopback (127.0.0.1/localhost/::1)."
        );
        return ExitCode::from(2);
    }

    let explicit_token = args
        .token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    if !args.no_auth && explicit_token.is_none() && !is_loopback_host(&args.host) {
        eprintln!(
            "error: Non-loopback workers require an explicit --token or SPLAT_WORKER_TOKEN."
        );
        return ExitCode::from(2);
    }

    if args.tls_cert.is_some() != args.tls_key.is_some() {
        eprintln!("error: Both --tls-cert and --tls-key must be supplied together.");
        return ExitCode::from(2);
    }

    let ephemeral = !args.no_auth && explicit_token.is_none();
    let bearer_token = if args.no_auth {
        None
    } else {
        Some(explicit_token.unwrap_or_else(generate_ephemeral_token))
    };

    let data_dir = args.data_dir.unwrap_or_else(default_data_dir);
    let _lock = match DataDirLock::acquire(&data_dir) {
        Ok(lock) => lock,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(1);
        }
    };

    let store = match JobStore::open_default(&data_dir) {
        Ok(s) => Arc::new(s),
        Err(err) => {
            eprintln!("error: Failed to open job store at {}: {err}", data_dir.display());
            return ExitCode::from(1);
        }
    };

    let explicit_refine = if args.enable_refine_models.is_empty() {
        None
    } else {
        Some(args.enable_refine_models.clone())
    };

    let runner: Arc<dyn JobRunner> = match args.runner {
        RunnerKind::Mock => Arc::new(
            MockRunner::new(store.clone(), Duration::from_millis(50), explicit_refine)
                .with_max_concurrency(args.max_concurrent_jobs),
        ),
        RunnerKind::Cuda => Arc::new(KernelSubprocessRunner::new(
            store.clone(),
            split_command_line(&args.kernel_cmd),
            explicit_refine,
            args.max_concurrent_jobs,
        )),
        RunnerKind::NativeCli => Arc::new(NativeCliRunner::new(
            store.clone(),
            NativeCliConfig {
                colmap_bin: args.colmap_bin,
                glomap_bin: args.glomap_bin,
                brush_bin: args.brush_bin,
            },
            args.max_concurrent_jobs,
        )),
    };

    let cfg = ServerConfig {
        host: args.host.clone(),
        port: args.port,
        bearer_token: bearer_token.clone(),
        worker_id: None,
        heartbeat_interval: Duration::from_secs(args.heartbeat_interval.max(1)),
        tls_cert: args.tls_cert,
        tls_key: args.tls_key,
        log_path: None,
    };

    let bound = match BoundServer::bind(cfg, store.clone(), runner.clone()).await {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(1);
        }
    };

    let scheme = if bound.is_tls() { "https" } else { "http" };
    let actual_port = bound.local_addr().port();
    let display_host = if args.host == "0.0.0.0" {
        "127.0.0.1"
    } else {
        args.host.as_str()
    };
    println!("[splat-worker] Listening on {scheme}://{display_host}:{actual_port}");
    println!("[splat-worker] Provider: {}", runner.provider_name());
    println!("[splat-worker] Data dir: {}", store.data_dir().display());
    match (&bearer_token, ephemeral) {
        (None, _) => {
            println!("[splat-worker] Auth: DISABLED (--no-auth, mock loopback only)");
        }
        (Some(tok), true) => {
            println!("[splat-worker] Bearer token: {tok}");
        }
        (Some(_), false) => {
            println!("[splat-worker] Auth: bearer token configured");
        }
    }

    if let Err(err) = bound.serve_until(shutdown_signal()).await {
        eprintln!("error: Server stopped with error: {err}");
        return ExitCode::from(1);
    }
    println!("[splat-worker] Shut down cleanly.");
    ExitCode::SUCCESS
}

fn cmd_gc(args: GcArgs) -> ExitCode {
    let data_dir = args.data_dir.unwrap_or_else(default_data_dir);
    let store = match JobStore::open(
        &data_dir,
        JobStoreOptions {
            recover_interrupted: false,
            ..JobStoreOptions::default()
        },
    ) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: Failed to open job store: {err}");
            return ExitCode::from(1);
        }
    };

    let max_bytes = (args.max_gb.max(0.0) * (1024f64).powi(3)) as u64;
    let report = store.garbage_collect(max_bytes, args.max_age_days, args.dry_run, None, 3600.0);

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
        );
        return ExitCode::SUCCESS;
    }

    let mode = if report.dry_run { " (dry-run)" } else { "" };
    println!(
        "gc{mode}: freed {} ({} -> {})",
        format_bytes(report.freed_bytes),
        format_bytes(report.total_bytes_before),
        format_bytes(report.total_bytes_after)
    );
    println!(
        "  removed jobs: {}, cleaned staging: {}, removed cache files: {}, protected jobs: {}",
        report.removed_jobs.len(),
        report.cleaned_staging_jobs.len(),
        report.removed_cache_files.len(),
        report.protected_jobs.len()
    );
    ExitCode::SUCCESS
}

async fn probe_local_health(host: &str, port: u16) -> Value {
    let addr = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let url = format!("http://{addr}/v1/health");
    let connect = tokio::time::timeout(
        Duration::from_millis(1200),
        tokio::net::TcpStream::connect(&addr),
    )
    .await;
    let Ok(Ok(mut stream)) = connect else {
        return json!({
            "url": url,
            "status": "not_running",
            "ok": true,
            "detail": "Worker is not currently listening on this address.",
        });
    };

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let req = format!("GET /v1/health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).await.is_err() {
        return json!({"url": url, "status": "unreachable", "ok": false});
    }
    let mut buf = Vec::new();
    let _ = tokio::time::timeout(Duration::from_millis(1200), stream.read_to_end(&mut buf)).await;
    let text = String::from_utf8_lossy(&buf);
    if let Some((_, body)) = text.split_once("\r\n\r\n") {
        if let Ok(val) = serde_json::from_str::<Value>(body) {
            let ok = val.get("ok").and_then(Value::as_bool).unwrap_or(false);
            return json!({
                "url": url,
                "status": if ok { "running" } else { "unhealthy" },
                "ok": ok,
                "provider": val.get("provider"),
                "workerId": val.get("workerId"),
            });
        }
    }
    json!({"url": url, "status": "unhealthy", "ok": false})
}

fn check_lock_free(data_dir: &Path) -> Value {
    match DataDirLock::acquire(data_dir) {
        Ok(_lock) => json!({
            "ok": true,
            "status": "free",
            "detail": "Data directory lock is available.",
        }),
        Err(err) => json!({
            "ok": true,
            "status": "held",
            "detail": err.to_string(),
        }),
    }
}

async fn cmd_doctor(args: DoctorArgs) -> ExitCode {
    let data_dir = args.data_dir.unwrap_or_else(default_data_dir);
    let gpu = query_nvidia_gpu();
    let kernel_parts = split_command_line(&args.kernel_cmd);
    let kernel_bin = kernel_parts
        .first()
        .and_then(|b| find_binary_in_path(b))
        .map(|p| p.display().to_string());
    let colmap_bin = find_binary_in_path("colmap").map(|p| p.display().to_string());
    let glomap_bin = find_binary_in_path("glomap").map(|p| p.display().to_string());
    let brush_bin = find_binary_in_path("brush").map(|p| p.display().to_string());
    let nvidia_smi_bin = find_binary_in_path("nvidia-smi").map(|p| p.display().to_string());

    let usage = disk_usage_at(&data_dir);
    let free_bytes = available_disk_bytes(&data_dir);
    let lock_info = check_lock_free(&data_dir);
    let endpoint_info = if args.no_endpoint_check {
        json!({"status": "skipped", "ok": true})
    } else {
        probe_local_health(&args.host, args.port).await
    };

    let ready = endpoint_info
        .get("ok")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let report = json!({
        "ready": ready,
        "platform": format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        "checks": {
            "gpu": {
                "ok": gpu.is_some(),
                "status": if gpu.is_some() { "ok" } else { "warn" },
                "nvidiaSmi": nvidia_smi_bin,
                "device": gpu,
            },
            "tools": {
                "kernelCmd": args.kernel_cmd,
                "kernelBinary": kernel_bin,
                "colmap": colmap_bin,
                "glomap": glomap_bin,
                "brush": brush_bin,
            },
            "storage": {
                "ok": true,
                "dataDir": data_dir.display().to_string(),
                "jobsBytes": usage.jobs_bytes,
                "cacheBytes": usage.cache_bytes,
                "logsBytes": usage.logs_bytes,
                "totalBytes": usage.total_bytes,
                "freeBytes": free_bytes,
            },
            "lockfile": lock_info,
            "endpoint": endpoint_info,
        }
    });

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        println!(
            "splat-worker doctor ({}-{}): {}",
            std::env::consts::OS,
            std::env::consts::ARCH,
            if ready { "OK" } else { "UNHEALTHY" }
        );
        if let Some(ref g) = gpu {
            println!(
                "  gpu:        [ok]   {} (driver {}, total {})",
                g.device_name,
                g.driver_version.as_deref().unwrap_or("unknown"),
                g.vram_total_bytes
                    .map(format_bytes)
                    .unwrap_or_else(|| "unknown".to_string())
            );
        } else {
            println!("  gpu:        [warn] No NVIDIA GPU detected (use --runner mock for CPU testing)");
        }
        println!(
            "  kernel:     {}",
            kernel_bin.as_deref().unwrap_or("not found on PATH")
        );
        println!(
            "  native-cli: colmap={} glomap={} brush={}",
            colmap_bin.as_deref().unwrap_or("missing"),
            glomap_bin.as_deref().unwrap_or("missing"),
            brush_bin.as_deref().unwrap_or("missing")
        );
        println!(
            "  storage:    {} (jobs {}, cache {}, free {})",
            format_bytes(usage.total_bytes),
            format_bytes(usage.jobs_bytes),
            format_bytes(usage.cache_bytes),
            free_bytes
                .map(format_bytes)
                .unwrap_or_else(|| "unknown".to_string())
        );
        println!(
            "  endpoint:   [{}]",
            endpoint_info
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
        );
    }

    if ready {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Serve(args) => cmd_serve(args).await,
        Commands::Gc(args) => cmd_gc(args),
        Commands::Doctor(args) => cmd_doctor(args).await,
    }
}
